"""Configuration for JARVIS's local Gemma and cloud speech pipeline."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env.local"
load_dotenv(ENV_FILE, override=False)

OLLAMA_BASE_URL = os.getenv("JARVIS_OLLAMA_BASE_URL", "http://localhost:11434").rstrip(
    "/"
)
OLLAMA_BASE_URL = OLLAMA_BASE_URL.removesuffix("/v1")
OLLAMA_OPENAI_BASE_URL = f"{OLLAMA_BASE_URL}/v1"

# JARVIS intentionally uses this local model as its only reasoning model.
OLLAMA_MODEL = os.getenv("JARVIS_OLLAMA_MODEL", "gemma4:e2b").strip()
OLLAMA_KEEP_ALIVE = os.getenv("JARVIS_OLLAMA_KEEP_ALIVE", "30m").strip()
OLLAMA_TIMEOUT_SECONDS = float(os.getenv("JARVIS_OLLAMA_TIMEOUT", "120"))
OLLAMA_NUM_CTX = int(os.getenv("JARVIS_OLLAMA_NUM_CTX", "4096"))
OLLAMA_NUM_PREDICT = int(os.getenv("JARVIS_OLLAMA_NUM_PREDICT", "160"))

# Direct speech-provider plugins. These are speech services, not reasoning LLMs.
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "flux-general-en").strip()
CARTESIA_TTS_MODEL = os.getenv("CARTESIA_TTS_MODEL", "sonic-3.6").strip()
CARTESIA_VOICE_ID = os.getenv(
    "CARTESIA_VOICE_ID",
    os.getenv("JARVIS_VOICE_ID", "95856005-0332-41b0-935f-352e296aa0df"),
).strip()

# Optional device IDs/names are passed through to LiveKit's local console mode.
MIC_DEVICE_ID = os.getenv("JARVIS_MIC_DEVICE_ID", "").strip()
SPEAKER_DEVICE_ID = os.getenv("JARVIS_SPEAKER_DEVICE_ID", "").strip()

MAX_HISTORY_MESSAGES = int(os.getenv("JARVIS_MAX_HISTORY_MESSAGES", "12"))


def missing_speech_credentials() -> list[str]:
    """Return missing provider-key names without revealing secret values."""
    required = ("DEEPGRAM_API_KEY", "CARTESIA_API_KEY")
    return [name for name in required if not os.getenv(name, "").strip()]


def require_speech_credentials() -> None:
    missing = missing_speech_credentials()
    if missing:
        raise RuntimeError(
            "Missing speech-provider API key(s) in .env.local: "
            + ", ".join(missing)
            + ". Add the keys locally; never paste them into chat."
        )


def require_gemma_model() -> None:
    """Stop accidental use of a cloud or alternative reasoning model."""
    if OLLAMA_MODEL != "gemma4:e2b":
        raise RuntimeError(
            "JARVIS is pinned to the local gemma4:e2b model. "
            "Set JARVIS_OLLAMA_MODEL=gemma4:e2b in .env.local."
        )


def check_ollama() -> None:
    """Check the local Ollama service without sending data to a cloud host."""
    url = f"{OLLAMA_BASE_URL}/api/version"
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {response.status}.")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            f"Ollama is not reachable at {OLLAMA_BASE_URL}. "
            "Open Ollama and make sure it is running."
        ) from exc
