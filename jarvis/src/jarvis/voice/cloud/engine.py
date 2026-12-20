
"""JARVIS orchestration using LiveKit AgentSession."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
)
from livekit.agents.types import APIConnectOptions
from livekit.agents.voice.agent_session import SessionConnectOptions

from jarvis.brain.ollama import LocalBrain
from jarvis.brain.personality import JARVIS_PROMPT
from jarvis.config import (
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    check_ollama,
    require_gemma_model,
)
import os

import httpx
from livekit.plugins import cartesia, deepgram, openai, silero

from jarvis.config import (
    OLLAMA_MODEL,
    OLLAMA_NUM_PREDICT,
    OLLAMA_OPENAI_BASE_URL,
    OLLAMA_TIMEOUT_SECONDS,
)


def _require_api_key(name: str) -> None:
    if not os.getenv(name, "").strip():
        raise RuntimeError(
            f"Missing {name}. Add it to .env.local before starting cloud voice."
        )


def create_stt() -> deepgram.STT:
    """Create cloud Deepgram streaming speech recognition."""
    _require_api_key("DEEPGRAM_API_KEY")
    return deepgram.STT(
        model=os.getenv("JARVIS_DEEPGRAM_MODEL", "nova-3").strip(),
        language=os.getenv("JARVIS_DEEPGRAM_LANGUAGE", "en").strip(),
    )


def create_tts() -> cartesia.TTS:
    """Create cloud Cartesia speech synthesis."""
    _require_api_key("CARTESIA_API_KEY")
    options: dict[str, Any] = {
        "model": os.getenv("JARVIS_CARTESIA_MODEL", "sonic-3").strip(),
        "language": os.getenv("JARVIS_CARTESIA_LANGUAGE", "en").strip(),
    }
    voice_id = (
        os.getenv("CARTESIA_VOICE_ID", "").strip()
        or os.getenv("JARVIS_CARTESIA_VOICE_ID", "").strip()
    )
    if voice_id:
        options["voice"] = voice_id
    return cartesia.TTS(**options)


def create_llm() -> openai.LLM:
    """Use local Gemma through Ollama; cloud voice does not mean cloud LLM."""
    return openai.LLM(
        model=OLLAMA_MODEL,
        api_key="ollama",
        base_url=OLLAMA_OPENAI_BASE_URL,
        temperature=0.4,
        reasoning_effort="none",
        max_completion_tokens=OLLAMA_NUM_PREDICT,
        timeout=httpx.Timeout(
            connect=5.0,
            read=OLLAMA_TIMEOUT_SECONDS,
            write=30.0,
            pool=5.0,
        ),
        max_retries=0,
    )


def create_vad() -> Any:
    """Use local Silero VAD for session turn and interruption detection."""
    return silero.VAD.load()


def build_turn_handling_options() -> dict[str, Any]:
    """Preserve the existing JARVIS endpointing and barge-in policy."""
    return {
        "turn_detection": "stt",
        "endpointing": {
            "mode": "fixed",
            "min_delay": 0.45,
            "max_delay": 1.20,
        },
        "interruption": {
            "enabled": True,
            "mode": "vad",
            "min_duration": 0.40,
            "min_words": 1,
            "discard_audio_if_uninterruptible": True,
            "false_interruption_timeout": 1.5,
            "resume_false_interruption": True,
        },
        "preemptive_generation": {"enabled": False},
    }

logger = logging.getLogger("jarvis.cloud_voice")


class JarvisAgent(Agent):
    """JARVIS with its existing conversational personality."""

    def __init__(self) -> None:
        super().__init__(
            instructions=JARVIS_PROMPT,
        )


server = AgentServer()


@server.rtc_session()
async def jarvis_entrypoint(ctx: JobContext) -> None:
    """Run JARVIS with local Gemma, Deepgram STT and Cartesia TTS."""

    # ---------------------------------------------------------
    # 1. Verify configuration and local Ollama availability
    # ---------------------------------------------------------

    require_gemma_model()

    await asyncio.to_thread(check_ollama)

    logger.info(
        "Starting JARVIS | local LLM=%s | STT=Deepgram | TTS=Cartesia",
        OLLAMA_MODEL,
    )

    # ---------------------------------------------------------
    # 2. Warm up local Gemma before the first conversation
    # ---------------------------------------------------------

    logger.info("[Startup] Loading the local brain into memory...")

    warmup_brain = LocalBrain()
    warmup_started = time.perf_counter()

    try:
        warmup_result = await warmup_brain.warm_up()
    finally:
        await warmup_brain.close()

    warmup_elapsed = time.perf_counter() - warmup_started

    logger.info(
        "[Startup] Local brain warm-up completed in %.2f seconds.",
        warmup_elapsed,
    )

    if isinstance(warmup_result, (int, float)):
        logger.info(
            "[Startup] Model load reported %.2f seconds.",
            warmup_result,
        )

    # ---------------------------------------------------------
    # 3. Create LiveKit session with longer LLM timeout
    # ---------------------------------------------------------

    llm_connection_options = APIConnectOptions(
        timeout=OLLAMA_TIMEOUT_SECONDS,
        max_retry=0,
        retry_interval=0.1,
    )

    logger.info("[Startup] Connecting Deepgram STT and Cartesia TTS...")
    cloud_stt = await asyncio.to_thread(create_stt)
    cloud_tts = await asyncio.to_thread(create_tts)
    local_vad = await asyncio.to_thread(create_vad)
    logger.info(
        "[Startup] Cloud voice ready | Deepgram=%s | Cartesia=%s",
        os.getenv("JARVIS_DEEPGRAM_MODEL", "nova-3"),
        os.getenv("JARVIS_CARTESIA_MODEL", "sonic-3"),
    )

    session = AgentSession(
        stt=cloud_stt,
        llm=create_llm(),
        tts=cloud_tts,
        vad=local_vad,
        conn_options=SessionConnectOptions(
            llm_conn_options=llm_connection_options,
        ),
        turn_handling=build_turn_handling_options(),
    )

    logger.info(
        "[Config] Local Gemma request timeout: %.0f seconds",
        OLLAMA_TIMEOUT_SECONDS,
    )

    # ---------------------------------------------------------
    # 4. Latency and conversation state
    # ---------------------------------------------------------

    state: dict[str, Any] = {
        "agent_state": "initializing",
        "speech_started_at": None,
        "transcript_at": None,
        "response_started_at": None,
    }

    # ---------------------------------------------------------
    # 5. Detect when the user starts speaking
    # ---------------------------------------------------------

    @session.on("user_state_changed")
    def on_user_state_changed(event: Any) -> None:
        if event.new_state != "speaking":
            return

        now = time.perf_counter()
        state["speech_started_at"] = now

        logger.info("[Voice] User speech detected")

        if state["agent_state"] == "speaking":
            logger.info(
                "[Voice] User speech overlaps JARVIS playback"
            )

    # ---------------------------------------------------------
    # 6. Track final speech transcripts
    # ---------------------------------------------------------

    @session.on("user_input_transcribed")
    def on_user_input_transcribed(event: Any) -> None:
        if not event.is_final:
            return

        now = time.perf_counter()
        state["transcript_at"] = now

        speech_started = state.get("speech_started_at")

        if speech_started is not None:
            logger.info(
                "[Latency] Speech-to-final-transcript: %.0f ms",
                (now - speech_started) * 1000,
            )

        transcript = getattr(event, "transcript", "")

        if transcript:
            logger.info("[Transcript] %s", transcript)

    # ---------------------------------------------------------
    # 7. Track JARVIS thinking and speaking states
    # ---------------------------------------------------------

    @session.on("agent_state_changed")
    def on_agent_state_changed(event: Any) -> None:
        now = time.perf_counter()

        previous = state["agent_state"]
        current = event.new_state

        state["agent_state"] = current

        if current == "thinking":
            state["response_started_at"] = now

            transcript_at = state.get("transcript_at")

            if transcript_at is not None:
                logger.info(
                    "[Latency] Gemma request started %.0f ms "
                    "after transcript",
                    (now - transcript_at) * 1000,
                )

        elif current == "speaking":
            response_started = state.get("response_started_at")

            if response_started is not None:
                logger.info(
                    "[Latency] First audio playing %.0f ms "
                    "after generation began",
                    (now - response_started) * 1000,
                )

            logger.info("[Voice] JARVIS is speaking")

        if (
            previous == "speaking"
            and current in {"listening", "idle"}
        ):
            logger.info("[Voice] Response playback completed")

    # ---------------------------------------------------------
    # 8. Track voice interruptions
    # ---------------------------------------------------------

    @session.on("user_interruption_detected")
    def on_user_interruption_detected(event: Any) -> None:
        probability = getattr(event, "probability", None)

        if isinstance(probability, (int, float)):
            logger.info(
                "[Voice] Barge-in detected "
                "(probability %.2f)",
                probability,
            )
        else:
            logger.info(
                "[Voice] Barge-in detected; "
                "current speech is being cancelled"
            )

    @session.on("agent_false_interruption")
    def on_false_interruption(_: Any) -> None:
        logger.info(
            "[Voice] False interruption detected; "
            "JARVIS may resume speaking"
        )

    # ---------------------------------------------------------
    # 9. Track LLM and TTS performance
    # ---------------------------------------------------------

    @session.on("metrics_collected")
    def on_metrics_collected(event: Any) -> None:
        metric = getattr(event, "metrics", None)

        if metric is None:
            return

        metric_name = type(metric).__name__.lower()

        ttft = getattr(metric, "ttft", None)
        ttfb = getattr(metric, "ttfb", None)
        duration = getattr(metric, "duration", None)

        if metric_name.startswith("llm"):
            if isinstance(ttft, (int, float)):
                logger.info(
                    "[Latency] Gemma first token: %.0f ms",
                    ttft * 1000,
                )

            if isinstance(duration, (int, float)):
                logger.info(
                    "[Latency] Gemma generation: %.0f ms",
                    duration * 1000,
                )

        elif metric_name.startswith("tts"):
            if isinstance(ttfb, (int, float)):
                logger.info(
                    "[Latency] First TTS audio received: %.0f ms",
                    ttfb * 1000,
                )

            if isinstance(duration, (int, float)):
                logger.info(
                    "[Latency] TTS synthesis: %.0f ms",
                    duration * 1000,
                )
    # ---------------------------------------------------------
    # 10. Track complete and interrupted conversation messages
    # ---------------------------------------------------------

    @session.on("conversation_item_added")
    def on_conversation_item_added(event: Any) -> None:
        item = getattr(event, "item", None)

        if item is None:
            return

        role = getattr(item, "role", None)

        if role not in {"assistant", "user"}:
            return

        text_content = getattr(item, "text_content", "") or ""
        interrupted = bool(getattr(item, "interrupted", False))

        logger.info(
            "[Conversation] role=%s | interrupted=%s | text=%r",
            role,
            interrupted,
            text_content,
        )
    # ---------------------------------------------------------
    # 10. Track session closure
    # ---------------------------------------------------------

    @session.on("close")
    def on_session_close(event: Any) -> None:
        reason = getattr(event, "reason", None)

        logger.info(
            "[Session] Closed%s",
            f": {reason}" if reason else "",
        )

    # ---------------------------------------------------------
    # 11. Start the actual voice conversation
    # ---------------------------------------------------------

    logger.info("[Startup] Starting the JARVIS conversation session...")

    await session.start(
        agent=JarvisAgent(),
        room=ctx.room,
    )

    logger.info("[Startup] JARVIS is ready.")

    # Short, natural initial greeting.
    await session.generate_reply(
        instructions=(
            "Greet the user briefly and naturally in English. "
            "Do not give a long scripted introduction."
        )
    )


