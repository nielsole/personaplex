# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
# DEALINGS IN THE SOFTWARE.


# Copyright (c) Kyutai, all rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import asyncio
from collections import deque
from dataclasses import dataclass, field
import random
import os
from pathlib import Path
import tarfile
import time
import secrets
import sys
from typing import Literal, Optional

import aiohttp
from aiohttp import web
from huggingface_hub import hf_hub_download
import numpy as np
import sentencepiece
import sphn
import torch
import random

from .client_utils import make_log, colorize
from .models import loaders, MimiModel, LMModel, LMGen
from .summarizer import ConversationSummarizer, WhisperTranscriber, TranscriptSegment
from .utils.connection import create_ssl_context, get_lan_ip
from .utils.logging import setup_logger, ColorizedLog


logger = setup_logger(__name__)
DeviceString = Literal["cuda"] | Literal["cpu"]


def torch_auto_device(requested: Optional[DeviceString] = None) -> torch.device:
    if requested is not None:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def wrap_with_system_tags(text: str) -> str:
    """Add system tags as the model expects if they are missing.
    Example: "<system> You enjoy having a good conversation. Have a deep conversation about technology. Your name is Jane. <system>"
    """
    cleaned = text.strip()
    if cleaned.startswith("<system>") and cleaned.endswith("<system>"):
        return cleaned
    return f"<system> {cleaned} <system>"


# ---------------------------------------------------------------------------
# Per-instance state
# ---------------------------------------------------------------------------

@dataclass
class InstanceState:
    """
    One complete PersonaPlex inference instance.

    Two of these run in a "framebuffer" pattern: *front* is the currently
    active instance whose audio goes to the user; *back* is being primed
    with a fresh context summary while *front* is speaking.
    """
    lm_gen: LMGen
    mimi: MimiModel
    other_mimi: MimiModel  # second codec kept in sync (existing CUDA-state pattern)


@dataclass
class FrameData:
    """
    Saved per-step data for the handoff buffer.

    When switching from front to back we replay the last ``handoff_duration``
    seconds of real tokens into the back instance (with teacher-forcing) so
    its KV-cache matches front's, allowing it to continue mid-word.
    """
    user_codes: torch.Tensor    # [1, 8, 1]  – Mimi codes from user audio
    model_tokens: torch.Tensor  # [1, 9, 1]  – text ([:,0,:]) + 8 audio codebooks


# ---------------------------------------------------------------------------
# Server state
# ---------------------------------------------------------------------------

@dataclass
class ServerState:
    # Two full inference instances sharing a single LMModel weight tensor.
    front: InstanceState
    back: InstanceState
    lm_model: LMModel          # weights shared between front.lm_gen and back.lm_gen

    text_tokenizer: sentencepiece.SentencePieceProcessor
    device: torch.device
    voice_prompt_dir: Optional[str]
    frame_size: int            # samples per audio frame (= sample_rate / frame_rate)

    # ---- framebuffer / coherence ------------------------------------------
    # Circular buffer of the last N lm_gen steps (one step = one codebook
    # time-step; typically 2 steps per 80 ms audio frame).
    handoff_buffer: deque                  # deque[FrameData]
    back_ready: bool                       # True once back instance is primed
    previous_summary: str                  # context from previous segment
    original_text_prompt: str             # raw prompt from client request
    frame_count: int                       # steps since last switch
    segment_steps: int                     # steps between switches
    handoff_steps: int                     # deque maxlen (= handoff_duration * frame_rate * steps_per_frame)

    # ---- transcript -------------------------------------------------------
    transcript_buffer: list               # list[TranscriptSegment] – grows every segment
    user_pcm_buffer: list                 # list[np.ndarray] – user PCM, flushed to Whisper

    # ---- optional components ----------------------------------------------
    summarizer: Optional[ConversationSummarizer]
    whisper: Optional[WhisperTranscriber]

    lock: asyncio.Lock

    def __init__(
        self,
        front_mimi: MimiModel,
        front_other_mimi: MimiModel,
        back_mimi: MimiModel,
        back_other_mimi: MimiModel,
        text_tokenizer: sentencepiece.SentencePieceProcessor,
        lm: LMModel,
        device: str | torch.device,
        voice_prompt_dir: Optional[str] = None,
        save_voice_prompt_embeddings: bool = False,
        segment_duration: float = 27.0,
        handoff_duration: float = 1.5,
        summarizer: Optional[ConversationSummarizer] = None,
        whisper: Optional[WhisperTranscriber] = None,
    ):
        self.device = device if isinstance(device, torch.device) else torch.device(device)
        self.text_tokenizer = text_tokenizer
        self.voice_prompt_dir = voice_prompt_dir
        self.lm_model = lm

        frame_rate = front_mimi.frame_rate  # 12.5 Hz
        self.frame_size = int(front_mimi.sample_rate / frame_rate)

        def _make_lm_gen():
            return LMGen(
                lm,
                audio_silence_frame_cnt=int(0.5 * frame_rate),
                sample_rate=front_mimi.sample_rate,
                device=self.device,
                frame_rate=frame_rate,
                save_voice_prompt_embeddings=save_voice_prompt_embeddings,
            )

        front_lm_gen = _make_lm_gen()
        back_lm_gen = _make_lm_gen()

        self.front = InstanceState(
            lm_gen=front_lm_gen,
            mimi=front_mimi,
            other_mimi=front_other_mimi,
        )
        self.back = InstanceState(
            lm_gen=back_lm_gen,
            mimi=back_mimi,
            other_mimi=back_other_mimi,
        )

        # Start all streaming states.
        for inst in (self.front, self.back):
            inst.mimi.streaming_forever(1)
            inst.other_mimi.streaming_forever(1)
            inst.lm_gen.streaming_forever(1)

        # Handoff buffer: store enough steps to cover handoff_duration seconds.
        # Mimi produces ~2 codebook time-steps per 80 ms audio frame, so
        # steps_per_second ≈ frame_rate * 2.
        steps_per_second = int(frame_rate * 2)
        self.handoff_steps = max(1, int(handoff_duration * steps_per_second))
        self.segment_steps = max(1, int(segment_duration * steps_per_second))
        self.handoff_buffer = deque(maxlen=self.handoff_steps)

        self.back_ready = False
        self.previous_summary = ""
        self.original_text_prompt = ""
        self.frame_count = 0

        self.transcript_buffer = []
        self.user_pcm_buffer = []

        self.summarizer = summarizer
        self.whisper = whisper

        self.lock = asyncio.Lock()

    # -----------------------------------------------------------------------
    # Warmup
    # -----------------------------------------------------------------------

    def warmup(self):
        """Run a few dummy frames through both instances to trigger CUDA graph compilation."""
        for inst in (self.front, self.back):
            for _ in range(4):
                chunk = torch.zeros(
                    1, 1, self.frame_size, dtype=torch.float32, device=self.device
                )
                codes = inst.mimi.encode(chunk)
                _ = inst.other_mimi.encode(chunk)
                for c in range(codes.shape[-1]):
                    tokens = inst.lm_gen.step(codes[:, :, c: c + 1])
                    if tokens is None:
                        continue
                    _ = inst.mimi.decode(tokens[:, 1:9])
                    _ = inst.other_mimi.decode(tokens[:, 1:9])

        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # -----------------------------------------------------------------------
    # Back-instance preparation
    # -----------------------------------------------------------------------

    async def _prepare_back_instance(self, voice_prompt_path: Optional[str]):
        """
        Prime the back instance with a fresh context summary.

        Steps:
        1. Transcribe accumulated user PCM with Whisper (in thread pool).
        2. Ask the summarizer LLM for a compact context string.
        3. Reset the back instance's streaming state.
        4. Inject the new system prompt (voice + text).
        5. Set back_ready = True.

        This runs as an asyncio background task concurrently with the front
        instance serving the user.  Since asyncio is single-threaded, CUDA
        operations from this task and the front's opus_loop interleave at
        ``await`` points without true parallelism, so no CUDA stream
        management is needed.
        """
        logger.info("[back] starting back-instance preparation")

        # -- 1. Whisper transcription ----------------------------------------
        user_text = ""
        if self.whisper and self.user_pcm_buffer:
            pcm_snapshot = np.concatenate(self.user_pcm_buffer)
            self.user_pcm_buffer.clear()
            try:
                user_text = await self.whisper.transcribe(
                    pcm_snapshot, self.front.mimi.sample_rate
                )
            except Exception as exc:
                logger.warning(f"[back] whisper failed: {exc}")

        # Collect model text tokens accumulated since last switch.
        model_text = "".join(
            seg.text for seg in self.transcript_buffer if seg.speaker == "model"
        )
        if user_text:
            self.transcript_buffer.append(TranscriptSegment("user", user_text))

        # -- 2. Summarizer ---------------------------------------------------
        new_prompt = self.original_text_prompt
        if self.summarizer and (self.transcript_buffer or self.previous_summary):
            try:
                summary = await self.summarizer.summarize(
                    list(self.transcript_buffer),
                    self.previous_summary,
                )
                self.previous_summary = summary
                new_prompt = summary
            except Exception as exc:
                logger.warning(f"[back] summarizer failed: {exc}")

        # Reset transcript buffer for next segment.
        self.transcript_buffer.clear()

        # -- 3. Reset back streaming state -----------------------------------
        self.back.lm_gen.reset_streaming()
        self.back.mimi.reset_streaming()
        self.back.other_mimi.reset_streaming()

        # -- 4. Copy voice prompt from front (avoids re-loading audio file) --
        self.back.lm_gen.voice_prompt = self.front.lm_gen.voice_prompt
        self.back.lm_gen.voice_prompt_audio = self.front.lm_gen.voice_prompt_audio
        self.back.lm_gen.voice_prompt_cache = self.front.lm_gen.voice_prompt_cache

        # Set new text prompt.
        self.back.lm_gen.text_prompt_tokens = (
            self.text_tokenizer.encode(wrap_with_system_tags(new_prompt))
            if new_prompt
            else None
        )

        # Run system prompt injection (voice prompt → silence → text → silence).
        # is_alive=None → no WebSocket checks; yields at every step via asyncio
        # task switching when the event loop is free.
        await self.back.lm_gen.step_system_prompts_async(self.back.mimi)
        # Reset mimi after voice-prompt encoding (mirrors handle_chat flow).
        self.back.mimi.reset_streaming()

        logger.info(f"[back] ready, prompt: {new_prompt[:80]!r}{'…' if len(new_prompt) > 80 else ''}")
        self.back_ready = True

    # -----------------------------------------------------------------------
    # Framebuffer switch
    # -----------------------------------------------------------------------

    def _switch_to_back(self):
        """
        Replay the handoff buffer into the back instance, then swap.

        The back instance has already been primed with the new system prompt.
        Replaying the last ``handoff_duration`` seconds of (user, model) tokens
        with full teacher-forcing gives the back instance identical KV-cache
        context to where the front currently is, so it can continue
        mid-word without any audio gap or crossfade.

        Must be called synchronously (no awaits) so that the swap is atomic
        within a single opus_loop iteration.
        """
        dep_q = self.lm_model.dep_q  # 8

        for frame in self.handoff_buffer:
            # Force-replay both user and model tokens.
            back_tokens = self.back.lm_gen.step(
                input_tokens=frame.user_codes,                    # [1, 8, 1] user audio
                moshi_tokens=frame.model_tokens[:, 1:1 + dep_q], # [1, 8, 1] model audio
                text_token=frame.model_tokens[:, 0, 0],          # [1] text token
            )
            if back_tokens is not None:
                # Advance Mimi's streaming state so it's ready to decode the
                # next token immediately after the switch.
                _ = self.back.mimi.decode(back_tokens[:, 1:9])
                _ = self.back.other_mimi.decode(back_tokens[:, 1:9])

        # Swap instances.
        self.front, self.back = self.back, self.front

        # Reset the old front (new back) so it can be re-primed.
        self.back.lm_gen.reset_streaming()
        self.back.mimi.reset_streaming()
        self.back.other_mimi.reset_streaming()

        self.back_ready = False
        self.frame_count = 0
        self.handoff_buffer.clear()
        logger.info("[server] switched to back instance")

    # -----------------------------------------------------------------------
    # WebSocket handler
    # -----------------------------------------------------------------------

    async def handle_chat(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        clog = ColorizedLog.randomize()
        peer = request.remote
        peer_port = request.transport.get_extra_info("peername")[1]
        clog.log("info", f"Incoming connection from {peer}:{peer_port}")

        # Construct full voice prompt path.
        requested_voice_prompt_path = None
        voice_prompt_path = None
        if self.voice_prompt_dir is not None:
            voice_prompt_filename = request.query["voice_prompt"]
            if voice_prompt_filename is not None:
                requested_voice_prompt_path = os.path.join(
                    self.voice_prompt_dir, voice_prompt_filename
                )
            if requested_voice_prompt_path is None or not os.path.exists(
                requested_voice_prompt_path
            ):
                raise FileNotFoundError(
                    f"Requested voice prompt '{voice_prompt_filename}' "
                    f"not found in '{self.voice_prompt_dir}'"
                )
            else:
                voice_prompt_path = requested_voice_prompt_path

        text_prompt = request.query.get("text_prompt", "")
        self.original_text_prompt = text_prompt
        seed = int(request.query["seed"]) if "seed" in request.query else None

        close = False

        async def recv_loop():
            nonlocal close
            try:
                async for message in ws:
                    if message.type == aiohttp.WSMsgType.ERROR:
                        clog.log("error", f"{ws.exception()}")
                        break
                    elif message.type in (
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSE,
                    ):
                        break
                    elif message.type != aiohttp.WSMsgType.BINARY:
                        clog.log("error", f"unexpected message type {message.type}")
                        continue
                    message = message.data
                    if not isinstance(message, bytes):
                        clog.log("error", f"unsupported message type {type(message)}")
                        continue
                    if len(message) == 0:
                        clog.log("warning", "empty message")
                        continue
                    kind = message[0]
                    if kind == 1:  # audio
                        opus_reader.append_bytes(message[1:])
                    else:
                        clog.log("warning", f"unknown message kind {kind}")
            finally:
                close = True
                clog.log("info", "connection closed")

        async def opus_loop():
            all_pcm_data = None

            while True:
                if close:
                    return
                await asyncio.sleep(0.001)
                pcm = opus_reader.read_pcm()
                if pcm.shape[-1] == 0:
                    continue

                # Buffer raw user PCM for Whisper (before any model processing).
                if self.whisper is not None:
                    self.user_pcm_buffer.append(pcm.copy())

                if all_pcm_data is None:
                    all_pcm_data = pcm
                else:
                    all_pcm_data = np.concatenate((all_pcm_data, pcm))

                while all_pcm_data.shape[-1] >= self.frame_size:
                    chunk = all_pcm_data[: self.frame_size]
                    all_pcm_data = all_pcm_data[self.frame_size :]

                    chunk_t = torch.from_numpy(chunk).to(device=self.device)[None, None]

                    # Encode user audio through front instance.
                    codes = self.front.mimi.encode(chunk_t)
                    _ = self.front.other_mimi.encode(chunk_t)

                    for c in range(codes.shape[-1]):
                        step_codes = codes[:, :, c: c + 1]  # [1, 8, 1]
                        tokens = self.front.lm_gen.step(step_codes)
                        if tokens is None:
                            self.frame_count += 1
                            continue

                        assert tokens.shape[1] == self.lm_model.dep_q + 1

                        main_pcm = self.front.mimi.decode(tokens[:, 1:9])
                        _ = self.front.other_mimi.decode(tokens[:, 1:9])

                        # Send audio to user.
                        main_pcm_np = main_pcm.cpu()[0, 0].numpy()
                        opus_writer.append_pcm(main_pcm_np)

                        # Accumulate model text tokens for transcript.
                        text_token = tokens[0, 0, 0].item()
                        if text_token not in (0, 3):
                            _text = self.text_tokenizer.id_to_piece(text_token)
                            _text = _text.replace("▁", " ")
                            self.transcript_buffer.append(
                                TranscriptSegment("model", _text)
                            )
                            msg = b"\x02" + bytes(_text, encoding="utf8")
                            await ws.send_bytes(msg)

                        # Add to handoff buffer (always keep last N steps).
                        self.handoff_buffer.append(
                            FrameData(
                                user_codes=step_codes.clone(),
                                model_tokens=tokens.clone(),
                            )
                        )

                        self.frame_count += 1

                        # ---- framebuffer switch ----------------------------
                        if (
                            self.back_ready
                            and self.frame_count >= self.segment_steps
                        ):
                            clog.log("info", "switching to back instance")
                            self._switch_to_back()
                            # Start preparing the new back instance.
                            asyncio.create_task(
                                self._prepare_back_instance(voice_prompt_path)
                            )

        async def send_loop():
            while True:
                if close:
                    return
                await asyncio.sleep(0.001)
                msg = opus_writer.read_bytes()
                if len(msg) > 0:
                    await ws.send_bytes(b"\x01" + msg)

        clog.log("info", "accepted connection")
        if text_prompt:
            clog.log("info", f"text prompt: {text_prompt}")
        if voice_prompt_path:
            clog.log(
                "info",
                f"voice prompt: {voice_prompt_path} "
                f"(requested: {requested_voice_prompt_path})",
            )

        async with self.lock:
            if seed is not None and seed != -1:
                seed_all(seed)

            opus_writer = sphn.OpusStreamWriter(self.front.mimi.sample_rate)
            opus_reader = sphn.OpusStreamReader(self.front.mimi.sample_rate)

            # Reset front instance for this connection.
            self.front.mimi.reset_streaming()
            self.front.other_mimi.reset_streaming()
            self.front.lm_gen.reset_streaming()

            # Also reset back so it starts clean.
            self.back.lm_gen.reset_streaming()
            self.back.mimi.reset_streaming()
            self.back.other_mimi.reset_streaming()

            # Reset per-connection state.
            self.frame_count = 0
            self.back_ready = False
            self.previous_summary = ""
            self.transcript_buffer.clear()
            self.user_pcm_buffer.clear()
            self.handoff_buffer.clear()

            async def is_alive():
                if close or ws.closed:
                    return False
                try:
                    msg = await asyncio.wait_for(ws.receive(), timeout=0.01)
                    if msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.ERROR,
                    ):
                        return False
                except asyncio.TimeoutError:
                    return True
                except aiohttp.ClientConnectionError:
                    return False
                return True

            # Load voice prompt on front instance.
            if voice_prompt_path is not None:
                if self.front.lm_gen.voice_prompt != voice_prompt_path:
                    if voice_prompt_path.endswith(".pt"):
                        self.front.lm_gen.load_voice_prompt_embeddings(voice_prompt_path)
                    else:
                        self.front.lm_gen.load_voice_prompt(voice_prompt_path)

            self.front.lm_gen.text_prompt_tokens = (
                self.text_tokenizer.encode(wrap_with_system_tags(text_prompt))
                if text_prompt
                else None
            )

            # Inject system prompts into front instance.
            await self.front.lm_gen.step_system_prompts_async(
                self.front.mimi, is_alive=is_alive
            )
            self.front.mimi.reset_streaming()
            clog.log("info", "done with front system prompts")

            # Start preparing the back instance in the background.
            # It will be ready well before the first segment_steps are hit.
            back_prep_task = asyncio.create_task(
                self._prepare_back_instance(voice_prompt_path)
            )

            if await is_alive():
                await ws.send_bytes(b"\x00")
                clog.log("info", "sent handshake bytes")

                tasks = [
                    asyncio.create_task(recv_loop()),
                    asyncio.create_task(opus_loop()),
                    asyncio.create_task(send_loop()),
                ]
                done, pending = await asyncio.wait(
                    tasks, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass

            back_prep_task.cancel()
            try:
                await back_prep_task
            except asyncio.CancelledError:
                pass

            await ws.close()
            clog.log("info", "session closed")

        clog.log("info", "done with connection")
        return ws


# ---------------------------------------------------------------------------
# Helpers for loading / locating assets
# ---------------------------------------------------------------------------

def _get_voice_prompt_dir(voice_prompt_dir: Optional[str], hf_repo: str) -> Optional[str]:
    if voice_prompt_dir is not None:
        return voice_prompt_dir

    logger.info("retrieving voice prompts")
    voices_tgz = hf_hub_download(hf_repo, "voices.tgz")
    voices_tgz = Path(voices_tgz)
    voices_dir = voices_tgz.parent / "voices"

    if not voices_dir.exists():
        logger.info(f"extracting {voices_tgz} to {voices_dir}")
        with tarfile.open(voices_tgz, "r:gz") as tar:
            tar.extractall(path=voices_tgz.parent)

    if not voices_dir.exists():
        raise RuntimeError("voices.tgz did not contain a 'voices/' directory")

    return str(voices_dir)


def _get_static_path(static: Optional[str]) -> Optional[str]:
    if static is None:
        logger.info("retrieving the static content")
        dist_tgz = hf_hub_download("nvidia/personaplex-7b-v1", "dist.tgz")
        dist_tgz = Path(dist_tgz)
        dist = dist_tgz.parent / "dist"
        if not dist.exists():
            with tarfile.open(dist_tgz, "r:gz") as tar:
                tar.extractall(path=dist_tgz.parent)
        return str(dist)
    elif static != "none":
        return static
    return None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="localhost", type=str)
    parser.add_argument("--port", default=8998, type=int)
    parser.add_argument("--static", type=str)
    parser.add_argument("--gradio-tunnel", action="store_true")
    parser.add_argument("--gradio-tunnel-token")

    parser.add_argument("--tokenizer", type=str)
    parser.add_argument("--moshi-weight", type=str)
    parser.add_argument("--mimi-weight", type=str)
    parser.add_argument(
        "--hf-repo", type=str, default=loaders.DEFAULT_REPO,
        help="HF repo to look into, defaults to PersonaPlex."
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--cpu-offload", action="store_true",
        help="Offload LM layers to CPU when GPU memory is tight. Requires 'accelerate'."
    )
    parser.add_argument("--voice-prompt-dir", type=str)
    parser.add_argument(
        "--ssl", type=str,
        help="Path to a directory containing key.pem and cert.pem for HTTPS."
    )

    # ---- coherence / framebuffer ------------------------------------------
    parser.add_argument(
        "--segment-duration", type=float, default=27.0,
        help="Seconds between framebuffer switches (default: 27)."
    )
    parser.add_argument(
        "--handoff-duration", type=float, default=1.5,
        help="Seconds of audio context replayed into the back instance at "
             "switch time so it can continue mid-word (default: 1.5)."
    )

    # ---- summarizer -------------------------------------------------------
    parser.add_argument(
        "--summarizer-api-key", type=str, default=None,
        help="API key for the summarizer LLM (OpenAI-compatible). "
             "If omitted, the summarizer is disabled."
    )
    parser.add_argument(
        "--summarizer-model", type=str, default="gpt-4o-mini",
        help="Model name for the summarizer LLM (default: gpt-4o-mini)."
    )
    parser.add_argument(
        "--summarizer-base-url", type=str, default="https://api.openai.com/v1",
        help="Base URL for an OpenAI-compatible chat completions endpoint."
    )

    # ---- whisper ----------------------------------------------------------
    parser.add_argument(
        "--whisper-model", type=str, default=None,
        help="faster-whisper model size for user transcription "
             "(e.g. 'base.en', 'small.en').  If omitted, Whisper is disabled."
    )
    parser.add_argument(
        "--whisper-device", type=str, default="cpu",
        help="Device for faster-whisper ('cpu' or 'cuda', default: 'cpu')."
    )

    args = parser.parse_args()
    args.voice_prompt_dir = _get_voice_prompt_dir(args.voice_prompt_dir, args.hf_repo)
    if args.voice_prompt_dir is not None:
        assert os.path.exists(args.voice_prompt_dir), \
            f"Directory missing: {args.voice_prompt_dir}"
    logger.info(f"voice_prompt_dir = {args.voice_prompt_dir}")

    static_path = _get_static_path(args.static)
    assert static_path is None or os.path.exists(static_path), \
        f"Static path does not exist: {static_path}."
    logger.info(f"static_path = {static_path}")

    args.device = torch_auto_device(args.device)
    seed_all(42424242)

    setup_tunnel = None
    tunnel_token = ""
    if args.gradio_tunnel:
        try:
            from gradio import networking  # type: ignore
        except ImportError:
            logger.error(
                "Cannot find gradio which is required to activate a tunnel. "
                "Please install with `pip install gradio`."
            )
            sys.exit(1)
        setup_tunnel = networking.setup_tunnel
        tunnel_token = (
            args.gradio_tunnel_token
            if args.gradio_tunnel_token is not None
            else secrets.token_urlsafe(32)
        )

    hf_hub_download(args.hf_repo, "config.json")

    # ---- Load Mimi (4 instances: 2 per InstanceState) --------------------
    logger.info("loading mimi")
    if args.mimi_weight is None:
        args.mimi_weight = hf_hub_download(args.hf_repo, loaders.MIMI_NAME)
    front_mimi = loaders.get_mimi(args.mimi_weight, args.device)
    front_other_mimi = loaders.get_mimi(args.mimi_weight, args.device)
    back_mimi = loaders.get_mimi(args.mimi_weight, args.device)
    back_other_mimi = loaders.get_mimi(args.mimi_weight, args.device)
    logger.info("mimi loaded (4 instances)")

    if args.tokenizer is None:
        args.tokenizer = hf_hub_download(args.hf_repo, loaders.TEXT_TOKENIZER_NAME)
    text_tokenizer = sentencepiece.SentencePieceProcessor(args.tokenizer)

    # ---- Load LM (single copy, shared between both LMGen instances) -------
    logger.info("loading moshi")
    if args.moshi_weight is None:
        args.moshi_weight = hf_hub_download(args.hf_repo, loaders.MOSHI_NAME)
    lm = loaders.get_moshi_lm(
        args.moshi_weight, device=args.device, cpu_offload=args.cpu_offload
    )
    lm.eval()
    logger.info("moshi loaded (weights shared between front and back LMGen)")

    # ---- Optional components ----------------------------------------------
    summarizer = None
    if args.summarizer_api_key:
        logger.info(
            f"summarizer enabled: model={args.summarizer_model} "
            f"base_url={args.summarizer_base_url}"
        )
        summarizer = ConversationSummarizer(
            api_key=args.summarizer_api_key,
            model=args.summarizer_model,
            base_url=args.summarizer_base_url,
            persona_prompt="",  # filled per-connection from text_prompt
        )
    else:
        logger.info("summarizer disabled (no --summarizer-api-key)")

    whisper = None
    if args.whisper_model:
        logger.info(
            f"whisper enabled: model={args.whisper_model} device={args.whisper_device}"
        )
        whisper = WhisperTranscriber(
            model_size=args.whisper_model,
            device=args.whisper_device,
        )
    else:
        logger.info("whisper disabled (no --whisper-model)")

    # ---- Build server state and warm up -----------------------------------
    state = ServerState(
        front_mimi=front_mimi,
        front_other_mimi=front_other_mimi,
        back_mimi=back_mimi,
        back_other_mimi=back_other_mimi,
        text_tokenizer=text_tokenizer,
        lm=lm,
        device=args.device,
        voice_prompt_dir=args.voice_prompt_dir,
        save_voice_prompt_embeddings=False,
        segment_duration=args.segment_duration,
        handoff_duration=args.handoff_duration,
        summarizer=summarizer,
        whisper=whisper,
    )

    # Update the summarizer's persona_prompt per-connection if needed; for now
    # we set it lazily inside _prepare_back_instance via the text_prompt.
    # (ConversationSummarizer.persona_prompt is overwritten on every call.)

    logger.info("warming up the model")
    state.warmup()

    app = web.Application()
    app.router.add_get("/api/chat", state.handle_chat)
    if static_path is not None:
        async def handle_root(_):
            return web.FileResponse(os.path.join(static_path, "index.html"))

        logger.info(f"serving static content from {static_path}")
        app.router.add_get("/", handle_root)
        app.router.add_static("/", path=static_path, follow_symlinks=True, name="static")

    protocol = "http"
    ssl_context = None
    if args.ssl is not None:
        ssl_context, protocol = create_ssl_context(args.ssl)
    host_ip = (
        args.host
        if args.host not in ("0.0.0.0", "::", "localhost")
        else get_lan_ip()
    )
    logger.info(f"Access the Web UI directly at {protocol}://{host_ip}:{args.port}")
    if setup_tunnel is not None:
        tunnel = setup_tunnel("localhost", args.port, tunnel_token, None)
        logger.info(f"Tunnel started: {tunnel}")
    web.run_app(app, port=args.port, ssl_context=ssl_context)


with torch.no_grad():
    main()
