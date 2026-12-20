"""Native Ollama streaming client for JARVIS's local Gemma model."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from jarvis.brain.memory import ConversationMemory
from jarvis.brain.personality import JARVIS_PROMPT
from jarvis.config import (
    MAX_HISTORY_MESSAGES,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_MODEL,
    OLLAMA_NUM_CTX,
    OLLAMA_NUM_PREDICT,
    OLLAMA_TIMEOUT_SECONDS,
    OLLAMA_BASE_URL,
)


class LocalBrain:
    """Talk to Ollama using its native /api/chat streaming endpoint."""

    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(OLLAMA_TIMEOUT_SECONDS, connect=8.0)
        )
        self.chat_url = f"{OLLAMA_BASE_URL}/api/chat"
        self.memory = ConversationMemory(
            system_prompt=JARVIS_PROMPT,
            max_messages=MAX_HISTORY_MESSAGES,
        )

    async def warm_up(self) -> None:
        """Load the model before the first user turn and disable thinking."""
        payload = {
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": "Reply with OK."}],
            "stream": False,
            "think": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {
                "num_predict": 1,
                "num_ctx": OLLAMA_NUM_CTX,
                "temperature": 0,
            },
        }
        started = time.perf_counter()
        print("[Startup] Loading the local brain into memory...", flush=True)
        response = await self.client.post(self.chat_url, json=payload)
        response.raise_for_status()
        result = response.json()
        load_seconds = result.get("load_duration", 0) / 1_000_000_000
        print(
            f"[Startup] Local brain ready in {time.perf_counter() - started:.2f}s "
            f"(model load reported {load_seconds:.2f}s).",
            flush=True,
        )

    async def stream_answer(self, text: str) -> AsyncIterator[str]:
        """Yield answer fragments as Ollama generates them."""
        self.memory.add_user(text)
        pieces: list[str] = []
        stats: dict[str, Any] = {}
        payload = {
            "model": OLLAMA_MODEL,
            "messages": self.memory.as_messages(),
            "stream": True,
            "think": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {
                "temperature": 0.4,
                "num_predict": OLLAMA_NUM_PREDICT,
                "num_ctx": OLLAMA_NUM_CTX,
            },
        }

        try:
            async with self.client.stream("POST", self.chat_url, json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    message = event.get("message") or {}
                    content = message.get("content")
                    if isinstance(content, str) and content:
                        pieces.append(content)
                        yield content
                    if event.get("done"):
                        stats = event

            answer = "".join(pieces).strip()
            if not answer:
                answer = "I'm here, Sir. What would you like to know?"
                yield answer

            self.memory.add_assistant(answer)
            load_s = stats.get("load_duration", 0) / 1_000_000_000
            prompt_s = stats.get("prompt_eval_duration", 0) / 1_000_000_000
            eval_s = stats.get("eval_duration", 0) / 1_000_000_000
            eval_count = stats.get("eval_count", 0)
            tok_s = eval_count / eval_s if eval_s > 0 else 0.0
            print(
                f"\n[Ollama] load={load_s:.2f}s | prompt={prompt_s:.2f}s | "
                f"generation={eval_s:.2f}s | speed={tok_s:.1f} tokens/s",
                flush=True,
            )
        except BaseException:
            self.memory.remove_pending_user()
            raise

    async def close(self) -> None:
        await self.client.aclose()
