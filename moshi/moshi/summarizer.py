# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""
Background LLM summarizer for conversation coherence.

Every ~27 seconds, PersonaPlex switches to a freshly-primed "back buffer"
instance.  Before the switch this module:
  1. Transcribes the user's side of the conversation with Whisper.
  2. Combines the Whisper output with the model's decoded text tokens.
  3. Calls a (possibly remote) OpenAI-compatible LLM to produce a compact
     2-3 sentence context summary.
  4. Returns the summary so it can be injected as a new system prompt into
     the back-buffer instance before it takes over.
"""

import asyncio
import concurrent.futures
import json
import logging
from dataclasses import dataclass

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    speaker: str   # "model" or "user"
    text: str


class ConversationSummarizer:
    """
    Calls an OpenAI-compatible chat endpoint to summarise the conversation.

    The summary is structured via a tool call so that the model is forced to
    return a clean, parseable JSON object rather than free-form prose.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        persona_prompt: str,
    ) -> None:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for the summarizer. "
                "Install it with:  pip install openai"
            ) from exc
        self.client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model
        self.persona_prompt = persona_prompt

    async def summarize(
        self,
        segments: list[TranscriptSegment],
        previous_summary: str = "",
    ) -> str:
        """
        Generate a compact context string from recent transcript segments.

        Returns a string suitable for direct inclusion in a PersonaPlex
        system prompt (wrapped in <system> tags by the caller).
        Falls back to ``previous_summary`` (or the persona prompt) on error.
        """
        if not segments:
            return previous_summary or self.persona_prompt

        transcript_text = "\n".join(
            f"{s.speaker}: {s.text}" for s in segments
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are summarising a real-time voice conversation so that "
                    "a streaming speech AI can maintain coherence across long exchanges. "
                    "Be extremely concise — the summary is injected into a live system prompt "
                    "and must fit in a handful of sentences."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Persona: {self.persona_prompt}\n\n"
                    f"Previous context: {previous_summary or 'None'}\n\n"
                    f"Recent transcript:\n{transcript_text}\n\n"
                    "Call set_context with a 2-3 sentence summary that captures:\n"
                    "1. The current topic or task.\n"
                    "2. Key facts established in this session.\n"
                    "3. The persona description (keep it intact).\n"
                    "Keep the summary under 80 words."
                ),
            },
        ]

        try:
            response = await self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": "set_context",
                            "description": (
                                "Set the context summary that will be injected "
                                "into the AI assistant's system prompt."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "summary": {
                                        "type": "string",
                                        "description": (
                                            "2-3 sentence context summary, "
                                            "under 80 words."
                                        ),
                                    },
                                },
                                "required": ["summary"],
                            },
                        },
                    }
                ],
                tool_choice={
                    "type": "function",
                    "function": {"name": "set_context"},
                },
                max_tokens=200,
            )
            tool_call = response.choices[0].message.tool_calls[0]
            result = json.loads(tool_call.function.arguments)
            summary = result["summary"]
            logger.info(f"[summarizer] new context: {summary!r}")
            return summary
        except Exception as exc:
            logger.warning(
                f"[summarizer] call failed ({exc}), keeping previous context"
            )
            return previous_summary or self.persona_prompt


class WhisperTranscriber:
    """
    Transcribes the user's audio using faster-whisper, off the hot path.

    Whisper runs in a dedicated thread-pool worker so it never blocks the
    asyncio event loop.  It runs on CPU by default to keep GPU headroom for
    the two PersonaPlex instances; pass ``device="cuda"`` and a supported
    ``compute_type`` to run it on GPU instead.
    """

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ImportError(
                "The 'faster-whisper' package is required for user audio "
                "transcription.  Install it with:  pip install faster-whisper"
            ) from exc
        logger.info(
            f"[whisper] loading model '{model_size}' on {device} ({compute_type})"
        )
        self._model = WhisperModel(
            model_size, device=device, compute_type=compute_type
        )
        # Single worker: Whisper is not thread-safe with one model instance.
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="whisper"
        )

    async def transcribe(self, pcm: np.ndarray, sample_rate: int) -> str:
        """
        Transcribe a mono float32 PCM array asynchronously.

        ``pcm``         – 1-D float32 array at ``sample_rate`` Hz.
        ``sample_rate`` – source sample rate (e.g. 24000 for Mimi audio).

        faster-whisper expects 16 kHz input; we downsample with torch before
        handing off to the thread pool.
        """
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self._executor, self._transcribe_sync, pcm, sample_rate
        )
        return result

    def _transcribe_sync(self, pcm: np.ndarray, sample_rate: int) -> str:
        import torch
        import torchaudio  # already a transitive dep via torch

        tensor = torch.from_numpy(pcm).float().unsqueeze(0)  # [1, T]
        resampled = torchaudio.functional.resample(tensor, sample_rate, 16_000)
        audio_np = resampled.squeeze(0).numpy()

        segments, _ = self._model.transcribe(
            audio_np,
            language="en",
            beam_size=1,   # fast greedy decoding
            vad_filter=True,
        )
        text = " ".join(seg.text.strip() for seg in segments)
        logger.debug(f"[whisper] transcribed {len(audio_np)/16000:.1f}s → {text!r}")
        return text
