from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import re
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from pocket_tts import TTSModel

ROOT = Path(__file__).resolve().parents[3]
LAB = Path(__file__).resolve().parents[1]
AUDIO_DIR = LAB / "audio"
RESULTS_DIR = LAB / "results"
LOG_DIR = LAB / "logs"

SAMPLE_RATE_STT = 16_000
DEFAULT_OLLAMA_URL = os.getenv("JARVIS_LAB_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_LLM = os.getenv("JARVIS_LAB_MODEL", "gemma4:e2b")
DEFAULT_STT = os.getenv("JARVIS_LAB_STT_MODEL", "base.en")
DEFAULT_VOICE = os.getenv(
    "JARVIS_LAB_VOICE",
    str(ROOT / "models" / "local_tts" / "pocket_tts" / "michael.wav"),
)
SYSTEM_PROMPT = (
    "You are JARVIS, a natural, concise, helpful British male voice assistant. "
    "Speak in plain conversational English. Usually answer in one or two short sentences. "
    "Do not use Markdown, headings, bullet points, emojis, or stage directions. "
    "Do not announce that you are thinking. Answer directly."
)


def save_wav(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Save mono float audio as 16-bit PCM WAV without extra dependencies."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767.0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def load_stt(model_name: str) -> WhisperModel:
    print(f"[STT] Loading local Whisper model: {model_name} (CPU / int8)")
    return WhisperModel(
        model_name,
        device="cpu",
        compute_type="int8",
        cpu_threads=max(2, min(4, os.cpu_count() or 2)),
        num_workers=1,
    )


def load_tts(voice_path: Path):
    import torch

    torch.set_num_threads(2)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    if not voice_path.is_file():
        raise FileNotFoundError(
            f"Pocket TTS voice prompt not found: {voice_path}\n"
            "Set JARVIS_LAB_VOICE to michael.wav or michael_18m.wav."
        )

    print("[TTS] Loading Pocket TTS model. First run may download model weights once.")
    model = TTSModel.load_model(language="english_7m_refl_2026-10")
    print(f"[TTS] Model loaded on {getattr(model, 'device', 'CPU')}; {model.sample_rate} Hz")
    print(f"[TTS] Preparing voice from: {voice_path.name}")
    voice_state = model.get_state_for_audio_prompt(r"C:\Users\User\OneDrive\Desktop\Jarvis ai\jarvis\charon_jarvis.safetensors")
    return model, voice_state


def ollama_post(base_url: str, payload: dict, timeout: int = 180):
    payload.setdefault("think", False)
    body = json.dumps(payload).encode("utf-8")
    request = Request(
        base_url.rstrip("/") + "/api/chat",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return urlopen(request, timeout=timeout)


def warm_ollama(base_url: str, model: str) -> None:
    print(f"[LLM] Warming local Ollama model: {model}")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Reply with READY only."},
            {"role": "user", "content": "Ready?"},
        ],
        "stream": False,
        "keep_alive": "30m",
        "options": {"num_predict": 4, "temperature": 0.0},
    }
    try:
        with ollama_post(base_url, payload, timeout=240) as response:
            data = json.loads(response.read().decode("utf-8"))
        if data.get("error"):
            raise RuntimeError(data["error"])
        print("[LLM] Ollama is ready.")
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP error {exc.code}: {detail}") from exc
    except URLError as exc:
        raise RuntimeError(
            f"Cannot reach Ollama at {base_url}. Make sure Ollama is running. Details: {exc}"
        ) from exc


def split_speech_buffer(buffer: str, final: bool = False) -> tuple[list[str], str]:
    """Release complete sentences quickly, retaining unfinished text."""
    phrases: list[str] = []
    while True:
        match = re.search(r"[.!?](?:[\"'â€â€™])?\s+", buffer)
        if not match:
            break
        end = match.end()
        phrase = buffer[:end].strip()
        buffer = buffer[end:].lstrip()
        if phrase:
            phrases.append(phrase)

    # Avoid waiting indefinitely if the model produces a long sentence without punctuation.
    words = buffer.split()
    if len(words) >= 24:
        cut = 20
        phrase = " ".join(words[:cut]).strip()
        buffer = " ".join(words[cut:]).strip()
        if phrase:
            phrases.append(phrase)

    if final and buffer.strip():
        phrases.append(buffer.strip())
        buffer = ""
    return phrases, buffer


def llm_producer(
    base_url: str,
    model: str,
    messages: list[dict[str, str]],
    sentence_queue: queue.Queue,
    result: dict,
    timings: dict,
) -> None:
    chunks: list[str] = []
    buffer = ""
    start = time.perf_counter()
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "keep_alive": "30m",
        "options": {
            "temperature": 0.35,
            "num_ctx": 2048,
            "num_predict": 120,
        },
    }
    try:
        with ollama_post(base_url, payload, timeout=240) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                item = json.loads(line)
                if item.get("error"):
                    raise RuntimeError(item["error"])
                piece = item.get("message", {}).get("content", "")
                if piece:
                    if timings.get("llm_first_token") is None:
                        timings["llm_first_token"] = time.perf_counter() - start
                    chunks.append(piece)
                    buffer += piece
                    phrases, buffer = split_speech_buffer(buffer)
                    for phrase in phrases:
                        if timings.get("llm_first_sentence") is None:
                            timings["llm_first_sentence"] = time.perf_counter() - start
                        sentence_queue.put(phrase)
                if item.get("done"):
                    break
        result["text"] = "".join(chunks).strip()
    except Exception as exc:
        result["error"] = str(exc)
    finally:
        phrases, buffer = split_speech_buffer(buffer, final=True)
        for phrase in phrases:
            if timings.get("llm_first_sentence") is None:
                timings["llm_first_sentence"] = time.perf_counter() - start
            sentence_queue.put(phrase)
        timings["llm_finished"] = time.perf_counter()
        sentence_queue.put(None)


def record_once() -> tuple[np.ndarray, float]:
    input("\nPress Enter when you're ready to speak...")
    blocks: list[np.ndarray] = []

    def callback(indata, frames, time_info, status):
        if status:
            # Keep callback lightweight; audio still gets captured.
            pass
        blocks.append(indata.copy())

    try:
        with sd.InputStream(
            samplerate=SAMPLE_RATE_STT,
            channels=1,
            dtype="float32",
            callback=callback,
        ):
            print("[MIC] Listening. Speak now, then press Enter to stop.")
            input()
    except Exception as exc:
        raise RuntimeError(
            f"Microphone could not start: {exc}\nUse --list-devices to inspect audio devices."
        ) from exc

    stopped_at = time.perf_counter()
    if not blocks:
        return np.zeros(0, dtype=np.float32), stopped_at
    audio = np.concatenate(blocks, axis=0).reshape(-1).astype(np.float32)
    return audio, stopped_at


def transcribe(stt: WhisperModel, audio: np.ndarray) -> tuple[str, float]:
    started = time.perf_counter()
    segments, _info = stt.transcribe(
        audio,
        language="en",
        beam_size=1,
        vad_filter=True,
        condition_on_previous_text=False,
        temperature=0.0,
    )
    text = " ".join(segment.text.strip() for segment in segments).strip()
    return text, time.perf_counter() - started


def play_streamed_reply(
    user_text: str,
    history: list[dict[str, str]],
    model_name: str,
    ollama_url: str,
    tts_model,
    voice_state,
    output_stream,
    turn_started_at: float,
    turn_number: int,
) -> tuple[str, list[float], dict]:
    messages = history + [{"role": "user", "content": user_text}]
    sentence_queue: queue.Queue = queue.Queue()
    result: dict = {}
    timings: dict = {"llm_first_token": None, "llm_first_sentence": None}
    llm_started_at = time.perf_counter()
    worker = threading.Thread(
        target=llm_producer,
        args=(ollama_url, model_name, messages, sentence_queue, result, timings),
        daemon=True,
    )
    worker.start()

    response_audio: list[np.ndarray] = []
    first_tts_chunk_at = None
    first_audio_write_at = None
    spoken_phrases: list[str] = []

    while True:
        phrase = sentence_queue.get()
        if phrase is None:
            break
        print(f"\n[JARVIS] {phrase}")
        spoken_phrases.append(phrase)
        try:
            chunks = tts_model.generate_audio_stream(
                voice_state,
                phrase,
                max_tokens=50,
                copy_state=True,
            )
            for chunk in chunks:
                audio = chunk.detach().cpu().numpy().astype(np.float32).reshape(-1)
                if audio.size == 0:
                    continue
                if first_tts_chunk_at is None:
                    first_tts_chunk_at = time.perf_counter()
                if first_audio_write_at is None:
                    first_audio_write_at = time.perf_counter()
                output_stream.write(audio.reshape(-1, 1))
                response_audio.append(audio.copy())
        except Exception as exc:
            result["tts_error"] = str(exc)
            print(f"[TTS ERROR] {exc}")
            break

    worker.join(timeout=10)
    playback_finished_at = time.perf_counter()
    full_reply = result.get("text") or " ".join(spoken_phrases)

    metrics = {
        "llm_ttft_ms": round((timings["llm_first_token"] or 0) * 1000, 1)
        if timings["llm_first_token"] is not None else None,
        "llm_first_sentence_ms": round((timings["llm_first_sentence"] or 0) * 1000, 1)
        if timings["llm_first_sentence"] is not None else None,
        "tts_first_chunk_after_llm_ms": round((first_tts_chunk_at - llm_started_at) * 1000, 1)
        if first_tts_chunk_at is not None else None,
        "first_audio_after_speech_end_ms": round((first_audio_write_at - turn_started_at) * 1000, 1)
        if first_audio_write_at is not None else None,
        "llm_total_ms": round((timings.get("llm_finished", playback_finished_at) - llm_started_at) * 1000, 1),
        "playback_finished_after_llm_start_ms": round((playback_finished_at - llm_started_at) * 1000, 1),
        "ollama_error": result.get("error"),
        "tts_error": result.get("tts_error"),
    }

    if result.get("error"):
        print(f"\n[LLM ERROR] {result['error']}")
    if response_audio:
        combined = np.concatenate(response_audio)
        save_wav(AUDIO_DIR / f"turn_{turn_number:04d}_jarvis.wav", combined, int(tts_model.sample_rate))

    return full_reply, response_audio, metrics


def append_result(row: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "local_sessions.csv"
    exists = path.exists()
    fields = [
        "timestamp", "turn", "llm_model", "stt_model", "tts_model", "voice_prompt",
        "transcript", "reply", "stt_ms", "llm_ttft_ms", "llm_first_sentence_ms",
        "tts_first_chunk_after_llm_ms", "first_audio_after_speech_end_ms",
        "llm_total_ms", "playback_finished_after_llm_start_ms", "ollama_error", "tts_error",
    ]
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key) for key in fields})


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive offline JARVIS voice experiment")
    parser.add_argument("--list-devices", action="store_true", help="List available microphones and speakers")
    parser.add_argument("--model", default=DEFAULT_LLM, help="Ollama model name")
    parser.add_argument("--stt-model", default=DEFAULT_STT, help="Faster-Whisper model, default base.en")
    parser.add_argument("--voice", default=DEFAULT_VOICE, help="Local Pocket TTS voice prompt WAV")
    parser.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0

    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    voice_path = Path(args.voice)
    if not voice_path.is_absolute():
        voice_path = ROOT / voice_path

    print("=" * 64)
    print("JARVIS LOCAL VOICE LAB â€” EXPERIMENTAL, PRODUCTION FILES UNCHANGED")
    print(f"LLM: {args.model} | STT: {args.stt_model} | TTS: Pocket TTS")
    print(f"Voice prompt: {voice_path}")
    print("Push-to-talk: press Enter to start recording, Enter again to stop.")
    print("Voice commands: say 'quit' to exit, or 'clear history' to reset the conversation.")
    print("=" * 64)

    warm_ollama(args.ollama_url, args.model)
    stt = load_stt(args.stt_model)
    tts_model, voice_state = load_tts(voice_path)

    # Keep the output device open between turns to reduce first-audio overhead.
    output_stream = sd.OutputStream(
        samplerate=int(tts_model.sample_rate),
        channels=1,
        dtype="float32",
    )
    output_stream.start()

    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    turn = 0
    try:
        while True:
            audio, speech_end_at = record_once()
            if audio.size < int(SAMPLE_RATE_STT * 0.35):
                print("[MIC] Recording too short. Try again.")
                continue

            turn += 1
            input_path = AUDIO_DIR / f"turn_{turn:04d}_user.wav"
            save_wav(input_path, audio, SAMPLE_RATE_STT)
            transcript, stt_seconds = transcribe(stt, audio)
            if not transcript:
                print("[STT] I couldn't recognise that. Try speaking a little closer to the microphone.")
                continue

            print(f"\n[YOU] {transcript}")
            if transcript.lower().strip() in {"quit", "exit", "stop jarvis"}:
                print("[JARVIS] Voice Lab stopped.")
                break

            if transcript.lower().strip() in {"clear history", "reset conversation"}:
                history = [{"role": "system", "content": SYSTEM_PROMPT}]
                print("[LAB] Conversation history cleared.")
                continue

            reply, _audio, metrics = play_streamed_reply(
                transcript,
                history,
                args.model,
                args.ollama_url,
                tts_model,
                voice_state,
                output_stream,
                speech_end_at,
                turn,
            )
            if reply:
                history.append({"role": "user", "content": transcript})
                history.append({"role": "assistant", "content": reply})
                history = [history[0]] + history[1:][-10:]

            metrics["stt_ms"] = round(stt_seconds * 1000, 1)
            print("\n===== TURN LATENCY =====")
            print(f"STT processing:                 {metrics['stt_ms']} ms")
            print(f"LLM time to first token:         {metrics['llm_ttft_ms']} ms")
            print(f"LLM time to first sentence:      {metrics['llm_first_sentence_ms']} ms")
            print(f"TTS first audio chunk:            {metrics['tts_first_chunk_after_llm_ms']} ms after LLM started")
            print(f"Speech end to first playback:     {metrics['first_audio_after_speech_end_ms']} ms")
            print(f"LLM total generation:             {metrics['llm_total_ms']} ms")
            print(f"Reply playback completed:         {metrics['playback_finished_after_llm_start_ms']} ms after LLM started")
            print("========================")

            append_result({
                "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                "turn": turn,
                "llm_model": args.model,
                "stt_model": args.stt_model,
                "tts_model": "Pocket TTS 4.0.1",
                "voice_prompt": voice_path.name,
                "transcript": transcript,
                "reply": reply,
                **metrics,
            })
    except KeyboardInterrupt:
        print("\n[LAB] Stopping...")
    finally:
        output_stream.stop()
        output_stream.close()

    print(f"\nAudio samples: {AUDIO_DIR}")
    print(f"Latency results: {RESULTS_DIR / 'local_sessions.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


