from __future__ import annotations

import pytest

import jarvis.config as config
from jarvis.config import missing_speech_credentials
from jarvis.voice import build_turn_handling_options


def test_flux_endpointing_and_native_interruption_are_enabled() -> None:
    options = build_turn_handling_options()

    assert options["turn_detection"] == "stt"
    assert options["endpointing"]["mode"] == "fixed"
    assert options["endpointing"]["min_delay"] < options["endpointing"]["max_delay"]
    assert options["interruption"]["enabled"] is True
    assert options["interruption"]["mode"] == "vad"
    assert options["interruption"]["discard_audio_if_uninterruptible"] is True


def test_barge_in_threshold_is_responsive_but_not_zero() -> None:
    options = build_turn_handling_options()
    duration = options["interruption"]["min_duration"]

    assert 0.15 <= duration <= 0.5
    # VAD-only interruption should not wait for a finalized word transcript.
    assert options["interruption"]["min_words"] == 0


def test_missing_speech_credentials_lists_only_variable_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DEEPGRAM_API_KEY", "")
    monkeypatch.setenv("CARTESIA_API_KEY", "")

    assert missing_speech_credentials() == [
        "DEEPGRAM_API_KEY",
        "CARTESIA_API_KEY",
    ]


def test_gemma_model_is_pinned_to_local_e2b(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "OLLAMA_MODEL", "qwen3.5:4b")

    with pytest.raises(RuntimeError, match="gemma4:e2b"):
        config.require_gemma_model()
