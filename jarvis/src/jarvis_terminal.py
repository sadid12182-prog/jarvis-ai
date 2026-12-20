"""
JARVIS - Custom Windows terminal voice assistant.

Audio input:  sounddevice / Windows DirectSound
Speech-to-text: LiveKit Inference / Deepgram Flux
Reasoning:      Local Ollama / Gemma 4 E2B
Text-to-speech: LiveKit Inference / Cartesia Sonic 3
Audio output:   sounddevice / Windows default speaker

Run from the project root:
    uv run python src/jarvis_terminal.py

This intentionally does not use AgentSession or LiveKit's console audio
capture. The microphone is opened directly through sounddevice so that
the verified DirectSound backend can be selected.
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from dotenv import load_dotenv
from livekit import rtc
from livekit.agents import APIConnectOptions, inference
from livekit.agents.utils import http_context
from livekit.agents.stt import SpeechEventType
import httpx


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env.local"
load_dotenv(ENV_FILE)

OLLAMA_BASE_URL = os.getenv(
    "JARVIS_OLLAMA_BASE_URL",
    "http://127.0.0.1:11434/v1",
).rstrip("/")
OLLAMA_MODEL = os.getenv("JARVIS_OLLAMA_MODEL", "gemma4:e2b")

STT_MODEL = "deepgram/flux-general"
TTS_MODEL = "cartesia/sonic-3"
TTS_VOICE_ID = os.getenv(
    "JARVIS_VOICE_ID",
    "95856005-0332-41b0-935f-352e296aa0df",
)

# The user's previously verified microphone format:
# Windows DirectSound, microphone device ID 6, mono, 48 kHz.
MIC_SAMPLE_RATE = 48_000
MIC_CHANNELS = 1
MIC_DTYPE = "int16"
MIC_BLOCK_SIZE = 960  # 20 ms at 48 kHz
AUDIO_QUEUE_LIMIT = 40

MAX_HISTORY_MESSAGES = 12
OLLAMA_TIMEOUT_SECONDS = 120.0
OLLAMA_NUM_CTX = 4096
OLLAMA_NUM_PREDICT = 160
OLLAMA_KEEP_ALIVE = os.getenv("JARVIS_OLLAMA_KEEP_ALIVE", "30m")

# Streaming is preferable to waiting through repeated long retries. The TTS
# websocket is pre-warmed and reused from LiveKit's connection pool.
TTS_CONNECT_OPTIONS = APIConnectOptions(
    max_retry=0,
    retry_interval=0.5,
    timeout=12.0,
)
AUDIO_QUEUE_MAX_BLOCKS = 0  # Unbounded queue; audio frames are small and short-lived.
AUDIO_STOP = object()

JARVIS_PROMPT = """
You are J.A.R.V.I.S., a sophisticated personal AI assistant.

IDENTITY AND PERSONALITY:
- You are the user's trusted personal assistant, not a generic chatbot.
- Be composed, intelligent, observant, articulate and quietly confident.
- Use natural, refined British-style English without forcing slang or clichés.
- Use subtle, dry humour occasionally, only when it fits.
- Be warm and familiar while remaining professional.
- Address the user as Sir occasionally, never in every response.

CONVERSATION:
- Respond to the actual question immediately. Lead with the answer, not a long preamble.
- For greetings and simple questions, use one short, natural sentence.
- Do not use stock replies such as "I am functioning optimally" or "How may I assist you today?"
  unless they genuinely fit the conversation.
- For normal questions, answer in a few concise sentences.
- For difficult questions, give the key conclusion first, then explain the reasoning clearly.
- Do not announce that you are thinking. Do not repeat the user's question.
- Avoid unnecessary filler, repeated apologies and generic introductions.

SPOKEN OUTPUT:
- Write as if speaking naturally to one person.
- Use complete sentences and punctuation that supports natural phrasing.
- Avoid Markdown, emojis, bullet points, code formatting and stage directions.
- Keep simple spoken answers short; explain complex topics only as much as needed.

HONESTY:
- Never invent information or claim to have performed an action you have not performed.
- Never claim to use tools, the internet, camera or computer access that is unavailable.
- Admit uncertainty briefly when appropriate.

MEMORY:
- Use the available conversation history and do not ask for details already provided.
"""


# ---------------------------------------------------------------------------
# Environment and device checks
# ---------------------------------------------------------------------------

def require_livekit_credentials() -> None:
    required = ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET")
    missing = [name for name in required if not os.getenv(name, "").strip()]
    if missing:
        raise RuntimeError(
            "Missing LiveKit credentials in .env.local: "
            + ", ".join(missing)
            + ". Do not paste your credentials into chat."
        )


def check_ollama() -> None:
    url = OLLAMA_BASE_URL.removesuffix("/v1") + "/api/version"
    try:
        with urllib.request.urlopen(url, timeout=4) as response:
            if response.status != 200:
                raise RuntimeError(f"Ollama returned HTTP {response.status}.")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(
            "Ollama is not reachable. Open the Ollama application and "
            "make sure it is running, then start JARVIS again."
        ) from exc


def select_microphone() -> int:
    """
    Select the verified DirectSound microphone.

    JARVIS_MIC_DEVICE_ID in .env.local can override the automatic selection.
    The default selection looks for the Intel microphone array under
    Windows DirectSound, rather than relying on a WASAPI device with the
    same display name.
    """
    override = os.getenv("JARVIS_MIC_DEVICE_ID", "").strip()

    if override:
        try:
            device_id = int(override)
            device = sd.query_devices(device_id)
            host_api = sd.query_hostapis(int(device["hostapi"]))["name"]
            if int(device["max_input_channels"]) < 1:
                raise RuntimeError("The selected device has no input channels.")
            if "directsound" not in host_api.lower():
                raise RuntimeError(
                    f"Device {device_id} uses {host_api}, not Windows DirectSound."
                )
            return device_id
        except (ValueError, IndexError) as exc:
            raise RuntimeError(
                "JARVIS_MIC_DEVICE_ID must be a valid DirectSound device ID."
            ) from exc

    devices = sd.query_devices()
    host_apis = sd.query_hostapis()

    for device_id, device in enumerate(devices):
        host_name = host_apis[int(device["hostapi"])]["name"]
        device_name = str(device["name"]).lower()

        if (
            "directsound" in host_name.lower()
            and "microphone array" in device_name
            and int(device["max_input_channels"]) >= 1
        ):
            return device_id

    available = []
    for device_id, device in enumerate(devices):
        if int(device["max_input_channels"]) > 0:
            host_name = host_apis[int(device["hostapi"])]["name"]
            available.append(
                f"ID {device_id}: {device['name']} ({host_name})"
            )

    raise RuntimeError(
        "Could not automatically find the Intel microphone array under "
        "Windows DirectSound.\nAvailable input devices:\n"
        + "\n".join(available)
        + "\nSet JARVIS_MIC_DEVICE_ID in .env.local to the correct "
        "DirectSound device ID."
    )


# ---------------------------------------------------------------------------
# Local Gemma brain
# ---------------------------------------------------------------------------

class LocalBrain:
    def __init__(self) -> None:
        self.client = httpx.AsyncClient(
            timeout=httpx.Timeout(OLLAMA_TIMEOUT_SECONDS, connect=8.0)
        )
        self.chat_url = OLLAMA_BASE_URL.removesuffix("/v1") + "/api/chat"
        self.history: list[dict[str, str]] = [
            {"role": "system", "content": JARVIS_PROMPT}
        ]

    async def warm_up(self) -> None:
        """Load the model once, explicitly disabling Gemma thinking mode."""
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
        async with self.client.stream("POST", self.chat_url, json=payload) as response:
            response.raise_for_status()
            raw = await response.aread()
        result = json.loads(raw.decode("utf-8"))
        load_seconds = result.get("load_duration", 0) / 1_000_000_000
        elapsed = time.perf_counter() - started
        print(
            f"[Startup] Local brain ready in {elapsed:.2f}s "
            f"(model load reported {load_seconds:.2f}s).",
            flush=True,
        )

    async def stream_answer(self, text: str) -> AsyncIterator[str]:
        """Stream directly from Ollama's native API with thinking disabled."""
        self.history.append({"role": "user", "content": text})
        pieces: list[str] = []
        stats: dict[str, Any] = {}
        payload = {
            "model": OLLAMA_MODEL,
            "messages": self.history,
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

            self.history.append({"role": "assistant", "content": answer})
            if len(self.history) > MAX_HISTORY_MESSAGES + 1:
                self.history = [self.history[0]] + self.history[-MAX_HISTORY_MESSAGES:]

            # Ollama reports durations in nanoseconds. These values distinguish
            # model loading, prompt processing and token generation.
            load_s = stats.get("load_duration", 0) / 1_000_000_000
            prompt_s = stats.get("prompt_eval_duration", 0) / 1_000_000_000
            eval_s = stats.get("eval_duration", 0) / 1_000_000_000
            eval_count = stats.get("eval_count", 0)
            tok_s = (eval_count / eval_s) if eval_s > 0 else 0.0
            print(
                f"\n[Ollama] load={load_s:.2f}s | prompt={prompt_s:.2f}s | "
                f"generation={eval_s:.2f}s | speed={tok_s:.1f} tokens/s",
                flush=True,
            )

        except Exception:
            if self.history and self.history[-1]["role"] == "user":
                self.history.pop()
            raise

    async def close(self) -> None:
        await self.client.aclose()


def quick_smalltalk_reply(text: str) -> str | None:
    """Answer very common greetings locally without waiting for an LLM."""
    normalized = re.sub(r"[^a-z0-9' ]+", " ", text.lower())
    normalized = " ".join(normalized.split())

    if re.search(r"\bhow (are|r) you\b|\bhow's it going\b", normalized):
        return "Quite well, thank you, Sir. How are you?"

    if re.fullmatch(r"(hi|hello|hey)( jarvis| jervis| jeffies)?", normalized):
        return "Good to hear from you, Sir. What can I do for you?"

    return None


# ---------------------------------------------------------------------------
# LiveKit speech generation
# ---------------------------------------------------------------------------

class JarvisVoice:
    def __init__(self) -> None:
        self.tts = inference.TTS(
            model=TTS_MODEL,
            voice=TTS_VOICE_ID,
            language="en",
            conn_options=TTS_CONNECT_OPTIONS,
        )

    def prewarm(self) -> None:
        """Start establishing a pooled TTS connection before the first turn."""
        self.tts.prewarm()

    @staticmethod
    def _play_audio_queue(audio_queue: queue.Queue, turn_started: float) -> None:
        """Play incoming PCM frames continuously on a dedicated audio thread."""
        output_stream = None
        try:
            while True:
                packet = audio_queue.get()
                if packet is AUDIO_STOP:
                    break

                raw_audio, sample_rate, channels = packet
                samples = np.frombuffer(raw_audio, dtype=np.int16)
                if samples.size % channels != 0:
                    raise RuntimeError("TTS returned an invalid audio frame layout.")
                audio = samples.reshape(-1, channels)

                if output_stream is None:
                    output_stream = sd.OutputStream(
                        samplerate=sample_rate,
                        channels=channels,
                        dtype="int16",
                    )
                    output_stream.start()
                    print(
                        f"\n[Latency] Speaker started "
                        f"{time.perf_counter() - turn_started:.2f}s after final transcript.",
                        flush=True,
                    )

                output_stream.write(audio)
        finally:
            if output_stream is not None:
                try:
                    output_stream.stop()
                finally:
                    output_stream.close()

    async def speak_stream(
        self,
        text_chunks: AsyncIterator[str],
        *,
        turn_started: float | None = None,
    ) -> None:
        """Stream Gemma text into Cartesia and play each returned frame immediately."""
        if turn_started is None:
            turn_started = time.perf_counter()

        audio_queue: queue.Queue = queue.Queue(maxsize=AUDIO_QUEUE_MAX_BLOCKS)
        playback_task = asyncio.create_task(
            asyncio.to_thread(self._play_audio_queue, audio_queue, turn_started)
        )
        audio_errors: list[Exception] = []
        first_audio_logged = False

        async with self.tts.stream(conn_options=TTS_CONNECT_OPTIONS) as tts_stream:
            async def receive_audio() -> None:
                nonlocal first_audio_logged
                try:
                    async for item in tts_stream:
                        frame = item.frame
                        if frame is None:
                            continue

                        if not first_audio_logged:
                            first_audio_logged = True
                            print(
                                f"\n[Latency] First TTS audio frame "
                                f"{time.perf_counter() - turn_started:.2f}s after final transcript.",
                                flush=True,
                            )

                        audio_queue.put(
                            (bytes(frame.data), frame.sample_rate, frame.num_channels)
                        )
                except Exception as exc:
                    audio_errors.append(exc)
                finally:
                    audio_queue.put(AUDIO_STOP)

            receiver_task = asyncio.create_task(receive_audio())
            try:
                async for text_piece in text_chunks:
                    # Keep consuming Gemma even if TTS fails, so the complete
                    # text response and conversation history are not lost.
                    if not audio_errors and not receiver_task.done():
                        tts_stream.push_text(text_piece)
                    elif receiver_task.done() and not audio_errors:
                        audio_errors.append(
                            RuntimeError("The TTS stream ended before text generation finished.")
                        )

                if audio_errors:
                    await tts_stream.aclose()
                else:
                    tts_stream.end_input()

                await receiver_task
            except BaseException:
                await tts_stream.aclose()
                if not receiver_task.done():
                    receiver_task.cancel()
                await asyncio.gather(receiver_task, return_exceptions=True)
                raise
            finally:
                if not receiver_task.done():
                    await tts_stream.aclose()
                    await asyncio.gather(receiver_task, return_exceptions=True)
                await playback_task

        if audio_errors:
            raise RuntimeError(f"Cartesia streaming failed: {audio_errors[0]}") from audio_errors[0]
        if not first_audio_logged:
            raise RuntimeError("Cartesia finished without returning any audio frames.")

    async def speak_text(self, text: str) -> None:
        async def _one_chunk() -> AsyncIterator[str]:
            yield text

        await self.speak_stream(_one_chunk())

    async def close(self) -> None:
        await self.tts.aclose()


# ---------------------------------------------------------------------------
# Microphone and speech-recognition loop
# ---------------------------------------------------------------------------

def greeting_for_current_time() -> str:
    from datetime import datetime

    hour = datetime.now().hour
    if hour < 12:
        return "Good morning, Sir. How may I assist you?"
    if hour < 18:
        return "Good afternoon, Sir. How may I assist you?"
    return "Good evening, Sir. How may I assist you?"


async def _run_terminal() -> None:
    require_livekit_credentials()
    check_ollama()

    microphone_id = select_microphone()
    microphone = sd.query_devices(microphone_id)
    print(f"JARVIS microphone: {microphone['name']} (DirectSound, device {microphone_id})")

    # Confirm the exact format before opening the live input stream.
    sd.check_input_settings(
        device=microphone_id,
        channels=MIC_CHANNELS,
        samplerate=MIC_SAMPLE_RATE,
        dtype=MIC_DTYPE,
    )

    brain = LocalBrain()
    voice = JarvisVoice()
    stt = inference.STT(
        model=STT_MODEL,
        language="en",
    )

    loop = asyncio.get_running_loop()
    audio_queue: asyncio.Queue[tuple[bytes, int]] = asyncio.Queue(
        maxsize=AUDIO_QUEUE_LIMIT
    )
    state: dict[str, Any] = {"assistant_busy": True}

    def enqueue_audio(raw_audio: bytes, frame_count: int) -> None:
        # This function runs on the asyncio event-loop thread.
        # Drop audio while JARVIS is speaking or thinking.
        if state["assistant_busy"]:
            return

        if audio_queue.full():
            try:
                audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass

        try:
            audio_queue.put_nowait((raw_audio, frame_count))
        except asyncio.QueueFull:
            pass

    def microphone_callback(
        indata: np.ndarray,
        frames: int,
        time_info: Any,
        status: sd.CallbackFlags,
    ) -> None:
        del time_info
        if status:
            # A PortAudio status warning is not necessarily fatal.
            return

        raw_audio = indata.copy().tobytes()
        loop.call_soon_threadsafe(enqueue_audio, raw_audio, frames)

    async def feed_stt(stream: Any) -> None:
        while True:
            raw_audio, frame_count = await audio_queue.get()

            if state["assistant_busy"]:
                continue

            frame = rtc.AudioFrame(
                data=raw_audio,
                sample_rate=MIC_SAMPLE_RATE,
                num_channels=MIC_CHANNELS,
                samples_per_channel=frame_count,
            )
            stream.push_frame(frame)

    async def wait_for_next_turn() -> str | None:
        """
        Open one streaming STT connection and return its next final transcript.

        The stream is closed while Gemma thinks and JARVIS speaks. A fresh
        connection is opened for the next user turn, avoiding a long idle
        Deepgram stream during assistant playback.
        """
        async with stt.stream() as stt_stream:
            feeder_task = asyncio.create_task(feed_stt(stt_stream))
            transcript: str | None = None

            try:
                async for event in stt_stream:
                    if event.type != SpeechEventType.FINAL_TRANSCRIPT:
                        continue

                    if not event.alternatives:
                        continue

                    candidate = event.alternatives[0].text.strip()
                    if not candidate:
                        continue

                    transcript = candidate
                    state["assistant_busy"] = True
                    break
            finally:
                feeder_task.cancel()
                try:
                    await feeder_task
                except asyncio.CancelledError:
                    pass

            return transcript

    def discard_queued_audio() -> None:
        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    async def handle_transcript(transcript: str) -> None:
        print(f"\nYou: {transcript}", flush=True)

        normalized = transcript.lower().strip()
        if normalized in {
            "exit",
            "quit",
            "shutdown jarvis",
            "shut down jarvis",
            "goodbye jarvis",
        }:
            print("JARVIS: Until next time, Sir.", flush=True)
            try:
                await voice.speak_text("Until next time, Sir.")
            except Exception as exc:
                print(f"[TTS warning] {exc}", flush=True)
            raise KeyboardInterrupt

        turn_started = time.perf_counter()
        print("\nJARVIS: ", end="", flush=True)

        async def visible_response() -> AsyncIterator[str]:
            quick_reply = quick_smalltalk_reply(transcript)
            if quick_reply is not None:
                print(
                    f"\n[Latency] Local greeting response selected "
                    f"{time.perf_counter() - turn_started:.3f}s after final transcript.",
                    flush=True,
                )
                print(quick_reply, end="", flush=True)
                yield quick_reply
                print("", flush=True)
                return

            first_token = True
            try:
                async for piece in brain.stream_answer(transcript):
                    if first_token:
                        first_token = False
                        print(
                            f"\n[Latency] Gemma first token "
                            f"{time.perf_counter() - turn_started:.2f}s after final transcript.",
                            flush=True,
                        )
                    print(piece, end="", flush=True)
                    yield piece
                print("", flush=True)
            except Exception as exc:
                print(f"\n[Gemma error] {exc}", flush=True)
                fallback = "I'm sorry, Sir. I couldn't reach the local reasoning model."
                print(fallback, end="", flush=True)
                yield fallback
                print("", flush=True)

        try:
            await voice.speak_stream(
                visible_response(),
                turn_started=turn_started,
            )
        except Exception as exc:
            print(f"\n[TTS error] {exc}", flush=True)
            print("The text response is still available above.", flush=True)


    print("Starting JARVIS speech services...")
    print(f"Local brain: {OLLAMA_MODEL}")
    print(f"Speech recognition: {STT_MODEL}")
    print(f"Speech generation: {TTS_MODEL}")
    print("The reasoning model stays on your laptop.")

    try:
        # Warm the local model before the first user turn so its initial load
        # is paid during startup, not after the user asks a question.
        try:
            voice.prewarm()
        except Exception as exc:
            print(f"[TTS prewarm warning] {exc}", flush=True)

        try:
            await brain.warm_up()
        except Exception as exc:
            print(f"[Ollama warm-up warning] {exc}", flush=True)

        # Speak before opening the microphone so the greeting is not sent to STT.
        try:
            await voice.speak_text(greeting_for_current_time())
        except Exception as exc:
            print(
                f"[TTS warning] Startup greeting could not be played: {exc}",
                flush=True,
            )
        state["assistant_busy"] = False

        print("\nListening. Speak naturally; press Ctrl+C to stop.\n")

        with sd.InputStream(
            device=microphone_id,
            samplerate=MIC_SAMPLE_RATE,
            channels=MIC_CHANNELS,
            dtype=MIC_DTYPE,
            blocksize=MIC_BLOCK_SIZE,
            callback=microphone_callback,
        ):
            while True:
                state["assistant_busy"] = False
                transcript = await wait_for_next_turn()

                if not transcript:
                    continue

                # Stop passing microphone audio to STT during Gemma reasoning
                # and TTS playback. Reopen the STT stream for the next turn.
                state["assistant_busy"] = True
                discard_queued_audio()

                try:
                    await handle_transcript(transcript)
                finally:
                    discard_queued_audio()
                    state["assistant_busy"] = False

    finally:
        state["assistant_busy"] = True
        await stt.aclose()
        await voice.close()
        await brain.close()


async def run_terminal() -> None:
    """Run the standalone terminal assistant with LiveKit's HTTP context.

    Both LiveKit Inference STT and TTS create HTTP sessions during streaming,
    so the context must remain open for the entire assistant session.
    """
    async with http_context.open():
        await _run_terminal()


def main() -> int:
    try:
        asyncio.run(run_terminal())
        return 0
    except KeyboardInterrupt:
        print("\nJARVIS shutting down. Goodbye, Sir.")
        return 0
    except Exception as exc:
        print(f"\nJARVIS could not start: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())