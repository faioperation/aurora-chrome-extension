"""
Deepgram Streaming STT Client — nova-3, linear16, 16 kHz, mono.

Tuned for non-native English accents:
  - language="multi"   → Deepgram's multilingual model, much more tolerant of
                          accent-driven phonetic shifts than "en-US"
  - numerals=True       → numbers come back as digits, not spelled-out words
  - keyterm (optional)  → boost recognition of domain terms the model would
                          otherwise miss. Add yours in DOMAIN_KEYTERMS below.

Requires deepgram-sdk==3.7.7
"""

import os
from typing import Callable, Optional

from deepgram import (
    DeepgramClient,
    DeepgramClientOptions,
    LiveOptions,
    LiveTranscriptionEvents,
)

# Domain terms Deepgram should bias toward. Add what you discuss most often.
# Each term gets a modest boost; keep the list focused (10–30 items is ideal).
DOMAIN_KEYTERMS = [
    "Vapi", "LangGraph", "LangChain", "Deepgram", "OpenAI", "Anthropic",
    "Next.js", "React", "FastAPI", "Supabase", "Vercel", "Pinecone",
    "RAG", "LLM", "agent", "webhook", "API",
]


class DeepgramSTTClient:
    def __init__(self) -> None:
        api_key = os.getenv("DEEPGRAM_API_KEY", "")
        if not api_key:
            raise EnvironmentError("DEEPGRAM_API_KEY is not set")

        config = DeepgramClientOptions(verbose=False)
        self._dg         = DeepgramClient(api_key, config)
        self._connection = None
        self._callback:  Optional[Callable] = None

    async def connect(self, on_transcript: Callable) -> None:
        self._callback = on_transcript

        # asyncwebsocket is the correct path in SDK 3.7.7
        self._connection = self._dg.listen.asyncwebsocket.v("1")

        # on() takes the enum member directly (not .value)
        self._connection.on(LiveTranscriptionEvents.Transcript, self._on_transcript)
        self._connection.on(LiveTranscriptionEvents.Error,      self._on_error)
        self._connection.on(LiveTranscriptionEvents.Close,      self._on_close)

        options = LiveOptions(
            model            = "nova-3",
            language         = "multi",          # ← multilingual: tolerates non-native accents
            smart_format     = True,
            numerals         = True,             # ← "five hundred" → "500"
            interim_results  = True,
            utterance_end_ms = "1200",
            vad_events       = True,
            endpointing      = "500",
            encoding         = "linear16",
            sample_rate      = 16000,
            channels         = 1,
            # keyterm needs nova-3 + language="en" (not "multi"). If you switch
            # back to language="en", uncomment the next line to enable boosting:
            # keyterm        = DOMAIN_KEYTERMS,
        )

        # start() IS a coroutine in 3.7.7 — needs await
        started = await self._connection.start(options)
        if not started:
            raise RuntimeError("Failed to open Deepgram WebSocket connection")

        print("[Deepgram] Connected (nova-3, multi, 16 kHz, linear16)")

    async def send_audio(self, chunk: bytes) -> None:
        if self._connection:
            await self._connection.send(chunk)

    async def disconnect(self) -> None:
        if self._connection:
            await self._connection.finish()
            self._connection = None
            print("[Deepgram] Disconnected")

    async def _on_transcript(self, *_args, **kwargs) -> None:
        result = kwargs.get("result")
        if not result:
            return
        try:
            alts = result.channel.alternatives
        except AttributeError:
            return
        if not alts:
            return

        text     = alts[0].transcript.strip()
        is_final = result.is_final

        if text and self._callback:
            await self._callback(text, is_final)

    async def _on_error(self, *_args, **kwargs) -> None:
        print(f"[Deepgram] Error: {kwargs.get('error')}")

    async def _on_close(self, *_args, **kwargs) -> None:
        print("[Deepgram] Connection closed by server")