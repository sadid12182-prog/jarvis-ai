"""Standalone, fully-local duplex voice lab for JARVIS.

No LiveKit, cloud STT/TTS, or remote model API is used.  Audio is captured and
played with sounddevice; Moonshine or Sherpa performs streaming STT; Ollama streams the
local LLM; Pocket TTS generates local speech.

Run from the project root:
    python -m jarvis.local_voice
"""
from __future__ import annotations

import builtins
import csv
import json
import os
import queue
import re
import shutil
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import sounddevice as sd

from jarvis.brain.personality import JARVIS_PROMPT
from jarvis.config import PROJECT_ROOT

SAMPLE_RATE = 16_000
TTS_SAMPLE_RATE = 24_000
FRAME_MS = 100
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000

# All worker threads share the terminal. Serialise log writes so the live meter
# cannot be corrupted by transcripts, TTS chunks, or latency reports.
_CONSOLE_LOCK = threading.RLock()
_BUILTIN_PRINT = builtins.print


_RUNTIME_QUIET = False

def _console_print(*args: Any, **kwargs: Any) -> None:
    message = " ".join(str(arg) for arg in args)

    if _RUNTIME_QUIET:
        allowed = (
            "[SHUTDOWN] Stopping audio",
            "[SESSION FILES SAVED]",
            "Turn-by-turn CSV",
            "Full session JSON",
            "Readable report",
            "[GEMMA ERROR]",
            "[TTS ERROR]",
            "[METRICS CSV ERROR]",
            "[STARTUP ERROR]",
            "[STT partial]",
            "[STT FINAL",
            "[STT FILTER]",
            "[STT ERROR]",
            "[AUDIO DIAGNOSTICS]",
            "[TURN QUEUED]",
            "[TURN QUEUE RELEASED]",
            "[BARGE-IN]",
            "[BARGE-IN FILTER]",
        )
        if not any(item in message for item in allowed):
            return

    with _CONSOLE_LOCK:
        _BUILTIN_PRINT(*args, **kwargs)

def _enable_windows_vt_output() -> bool:
    """Enable ANSI cursor control in Windows consoles when possible."""
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                return bool(kernel32.SetConsoleMode(handle, mode.value | 0x0004))
        except Exception:
            return False
    return bool(getattr(sys.stdout, "isatty", lambda: False)())


@dataclass
class Turn:
    number: int
    text: str
    speech_start: float | None
    first_partial: float | None
    final_at: float
    cancel: threading.Event = field(default_factory=threading.Event)
    finished: threading.Event = field(default_factory=threading.Event)
    metrics: dict[str, Any] = field(default_factory=dict)


class DuplexLab:
    def __init__(self) -> None:
        self.model_name = os.getenv("JARVIS_LAB_MODEL", "gemma4:e2b").strip()
        self.ollama_url = os.getenv("JARVIS_LAB_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        self.num_ctx = int(os.getenv("JARVIS_LAB_NUM_CTX", "4096"))
        self.num_predict = int(os.getenv("JARVIS_LAB_NUM_PREDICT", "160"))
        self.keep_alive = os.getenv("JARVIS_LAB_KEEP_ALIVE", "30m")
        self.ollama_timeout = float(os.getenv("JARVIS_LAB_TIMEOUT", "180"))

        self.input_device = int(os.getenv("JARVIS_LAB_INPUT_DEVICE", "1"))
        self.input_channel = int(os.getenv("JARVIS_LAB_INPUT_CHANNEL", "1"))
        self.output_device = int(os.getenv("JARVIS_LAB_OUTPUT_DEVICE", "3"))
        self.vad_rms = float(os.getenv("JARVIS_LAB_VAD_RMS", "0.008"))
        self.stt_threads = max(1, int(os.getenv("JARVIS_STT_THREADS", "1")))
        self.tts_threads = max(1, int(os.getenv("JARVIS_TTS_THREADS", "2")))
        self.stt_endpoint_silence = float(os.getenv("JARVIS_LAB_ENDPOINT_SILENCE", "1.10"))
        self.stt_model_dir = Path(os.getenv(
            "JARVIS_STT_MODEL_DIR",
            str(PROJECT_ROOT / "experiments" / "voice_lab" / "models" /
                "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"),
        ))
        self.tts_language = os.getenv("JARVIS_TTS_LANGUAGE", "english_18m_2026-10")
        self.tts_voice = os.getenv("JARVIS_TTS_VOICE", "michael")

        self.input_queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=80)
        self.tts_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.play_queue: queue.Queue[tuple[int, np.ndarray | None]] = queue.Queue()
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.history_lock = threading.Lock()
        self.active_turn: Turn | None = None
        self.pending_user_turn: dict[str, Any] | None = None
        self.turn_number = 0
        self.brain_threads: list[threading.Thread] = []
        self.tts_thread: threading.Thread | None = None
        self.history: list[dict[str, str]] = []
        self.callback_overflows = 0
        self.callback_status_count = 0
        self.audio_output_current: tuple[str, np.ndarray] | None = None
        self.audio_output_offset = 0
        self.metrics_dir = PROJECT_ROOT / "experiments" / "voice_lab" / "metrics"
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.session_started_at = datetime.now().astimezone()
        self.session_started_perf = time.perf_counter()
        stamp = self.session_started_at.strftime("%Y%m%d_%H%M%S")
        self.session_id = f"duplex_lab_{stamp}"
        self.csv_path = self.metrics_dir / f"{self.session_id}.csv"
        self.json_path = self.metrics_dir / f"{self.session_id}.json"
        self.report_path = self.metrics_dir / f"{self.session_id}_report.txt"
        self.session_rows: list[dict[str, Any]] = []
        self.report_threads: list[threading.Thread] = []
        self.report_lock = threading.Lock()
        self.latest_mic_rms = 0.0
        self.latest_mic_peak = 0.0
        self.noise_suppressor = None
        self.audio_processor = None
        self.assistant_audio_active = False

        # Speaker reference FIFO for acoustic echo cancellation.
        self.aec_reference_lock = threading.Lock()
        self.aec_reference_chunks = deque()
        self.aec_reference_offset = 0
        self.aec_reference_samples = 0
        self.aec_reference_underrun_samples = 0
        self.aec_errors = 0

        # Playback reliability diagnostics.
        self.output_underflow_count = 0
        self.output_callback_status_count = 0
        self.output_queue_gap_callbacks = 0
        self.output_silence_frames = 0

        self.total_input_frames = 0
        self.device_snapshot: dict[str, Any] = {}
        self.startup_metrics: dict[str, Any] = {}
        self._init_csv()

        self.recognizer: Any = None
        self.tts_model: Any = None
        self.voice_state: Any = None
        self.ollama_client: httpx.Client | None = None
        self.input_stream: sd.InputStream | None = None
        self.output_stream: sd.OutputStream | None = None

    def _init_csv(self) -> None:
        self.csv_fields = [
            "turn", "user_text", "user_voiced_seconds", "queued_before_brain_ms", "barge_in",
            "speech_to_first_partial_ms", "speech_to_final_ms",
            "llm_time_to_first_token_ms", "llm_total_ms", "llm_prompt_eval_ms",
            "llm_generation_ms", "llm_tokens_per_second", "tts_first_chunk_ms",
            "tts_compute_ms", "tts_audio_seconds", "tts_real_time_factor",
            "final_to_first_playback_ms", "speech_to_first_playback_ms",
            "speech_to_playback_end_ms", "playback_duration_ms", "interrupted",
            "audio_callback_overflows", "assistant_answer", "brain_error", "tts_error",
        ]
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=self.csv_fields).writeheader()

    @staticmethod
    def _ms(later: float | None, earlier: float | None) -> float | None:
        if later is None or earlier is None:
            return None
        return round(max(0.0, later - earlier) * 1000.0, 1)

    def load_models(self) -> None:
        self.stt_engine = os.getenv(
            "JARVIS_STT_ENGINE", "moonshine"
        ).strip().lower()

        self.assistant_audio_active = False
        self.moonshine_transcriber = None

        if self.stt_engine == "moonshine":
            from moonshine_voice import (
                Transcriber,
                ModelArch,
                get_model_for_language,
            )

            _console_print(
                "\\n[1/4] Loading Moonshine Small Streaming STT...",
                flush=True,
            )
            started = time.perf_counter()

            model_path, model_arch = get_model_for_language(
                "en", ModelArch.SMALL_STREAMING
            )

            self.moonshine_transcriber = Transcriber(
                model_path,
                model_arch,
                update_interval=0.35,
            )

            load_s = time.perf_counter() - started
            self.startup_metrics["moonshine_load_seconds"] = round(load_s, 3)
            _console_print(
                f"  Moonshine Small ready in {load_s:.2f}s",
                flush=True,
            )

        elif self.stt_engine == "sherpa":
            _console_print("\n[1/4] Loading local Sherpa-ONNX streaming STT...", flush=True)
            started = time.perf_counter()
            if not self.stt_model_dir.is_dir():
                raise FileNotFoundError(f"Sherpa model directory not found: {self.stt_model_dir}")
            import sherpa_onnx

            def choose(pattern: str, exclude_int8: bool = False) -> str:
                files = sorted(self.stt_model_dir.glob(pattern))
                if exclude_int8:
                    fp = [p for p in files if "int8" not in p.name]
                    files = fp or files
                else:
                    int8 = [p for p in files if "int8" in p.name]
                    files = int8 or files
                if not files:
                    raise FileNotFoundError(f"No {pattern} found under {self.stt_model_dir}")
                return str(files[0])

            self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(self.stt_model_dir / "tokens.txt"),
                encoder=choose("encoder*.onnx"),
                decoder=choose("decoder*.onnx", exclude_int8=True),
                joiner=choose("joiner*.onnx"),
                num_threads=self.stt_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=2.0,
                rule2_min_trailing_silence=self.stt_endpoint_silence,
                rule3_min_utterance_length=20.0,
            )
            sherpa_load_s = time.perf_counter() - started
            self.startup_metrics["sherpa_load_seconds"] = round(sherpa_load_s, 3)
            _console_print(f"  Sherpa ready in {sherpa_load_s:.2f}s", flush=True)

        else:
            raise ValueError(
                f"Unsupported JARVIS_STT_ENGINE: {self.stt_engine}"
            )

        _console_print("\n[2/4] Loading local Pocket TTS...", flush=True)
        import torch
        from pocket_tts import TTSModel

        torch.set_num_threads(self.tts_threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        started = time.perf_counter()
        self.tts_model = TTSModel.load_model(language=self.tts_language)
        self.voice_state = self.tts_model.get_state_for_audio_prompt(self.tts_voice)
        tts_load_s = time.perf_counter() - started
        self.startup_metrics["tts_load_seconds"] = round(tts_load_s, 3)
        _console_print(f"  Pocket TTS weights + voice loaded in {tts_load_s:.2f}s", flush=True)
        _console_print("  Warming up TTS (first synthesis can be slower)...", flush=True)
        started = time.perf_counter()
        warm_audio = 0
        for part in self.tts_model.generate_audio_stream(
            self.voice_state, "Ready.", max_tokens=80, copy_state=True
        ):
            arr = self._to_numpy(part)
            warm_audio += arr.size
        tts_warmup_s = time.perf_counter() - started
        self.startup_metrics["tts_warmup_seconds"] = round(tts_warmup_s, 3)
        self.startup_metrics["tts_warmup_audio_seconds"] = round(warm_audio / TTS_SAMPLE_RATE, 3)
        _console_print(f"  TTS warm-up: {tts_warmup_s:.2f}s; generated {warm_audio / TTS_SAMPLE_RATE:.2f}s audio", flush=True)

        _console_print("\n[3/4] Connecting to local Ollama / warming Gemma...", flush=True)
        self.ollama_client = httpx.Client(
            timeout=httpx.Timeout(self.ollama_timeout, connect=5.0),
        )
        started = time.perf_counter()
        response = self.ollama_client.post(
            f"{self.ollama_url}/api/chat",
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "stream": False,
                "think": False,
                "keep_alive": self.keep_alive,
                "options": {"num_predict": 1, "num_ctx": self.num_ctx, "temperature": 0},
            },
        )
        response.raise_for_status()
        data = response.json()
        load_s = data.get("load_duration", 0) / 1e9
        ollama_warm_s = time.perf_counter() - started
        self.startup_metrics["ollama_warmup_seconds"] = round(ollama_warm_s, 3)
        self.startup_metrics["ollama_reported_model_load_seconds"] = round(load_s, 3)
        _console_print(f"  {self.model_name} ready in {ollama_warm_s:.2f}s (Ollama model load {load_s:.2f}s)", flush=True)

    @staticmethod
    def _to_numpy(chunk: Any) -> np.ndarray:
        if hasattr(chunk, "detach"):
            chunk = chunk.detach().cpu().numpy()
        return np.asarray(chunk, dtype=np.float32).reshape(-1)


    def _push_aec_reference(self, playback: np.ndarray) -> None:
        audio = np.asarray(playback, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return

        # 24 kHz -> 16 kHz. The 960-sample output block
        # produces exactly 640 reference samples.
        output_count = (audio.size * 2) // 3
        positions = np.arange(output_count, dtype=np.float32) * 1.5
        reference = np.interp(
            positions,
            np.arange(audio.size, dtype=np.float32),
            audio,
        ).astype(np.float32, copy=False)

        with self.aec_reference_lock:
            self.aec_reference_chunks.append(reference)
            self.aec_reference_samples += reference.size

            # Bound memory if the microphone temporarily stops consuming.
            while (
                self.aec_reference_samples > SAMPLE_RATE * 2
                and self.aec_reference_chunks
            ):
                dropped = self.aec_reference_chunks.popleft()
                self.aec_reference_samples -= dropped.size
                self.aec_reference_offset = 0

    def _take_aec_reference(self, count: int) -> np.ndarray:
        reference = np.zeros(count, dtype=np.float32)
        written = 0

        with self.aec_reference_lock:
            while written < count and self.aec_reference_chunks:
                chunk = self.aec_reference_chunks[0]
                available = chunk.size - self.aec_reference_offset
                take = min(count - written, available)

                reference[written:written + take] = chunk[
                    self.aec_reference_offset:
                    self.aec_reference_offset + take
                ]

                written += take
                self.aec_reference_offset += take

                if self.aec_reference_offset >= chunk.size:
                    self.aec_reference_chunks.popleft()
                    self.aec_reference_samples -= chunk.size
                    self.aec_reference_offset = 0

            if written < count:
                self.aec_reference_underrun_samples += count - written

        return reference

    def _audio_input_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        captured_at = time.perf_counter()
        if status:
            self.callback_status_count += 1
        # Always keep the microphone live.
        if self.input_channel < indata.shape[1]:
            mono = indata[:, self.input_channel].astype(
                np.float32, copy=True
            )
        else:
            mono = indata.mean(axis=1, dtype=np.float32)

        if self.audio_processor is not None and mono.size:
            far_reference = self._take_aec_reference(mono.size)
            try:
                mono = self.audio_processor.process(
                    mono.astype(np.float32, copy=False),
                    far_reference,
                )
            except Exception:
                # Never crash the PortAudio callback because of AEC.
                self.aec_errors += 1
        elif self.noise_suppressor is not None and mono.size:
            mono = self.noise_suppressor.process(
                mono.astype(np.float32, copy=False)
            )

        if mono.size:
            # Keep a lightweight live input meter; never print from PortAudio's callback.
            self.latest_mic_rms = float(np.sqrt(np.mean(mono * mono)))
            self.latest_mic_peak = float(np.max(np.abs(mono)))
            self.total_input_frames += int(frames)
        try:
            self.input_queue.put_nowait((mono, captured_at))
        except queue.Full:
            self.callback_overflows += 1

    def _audio_output_callback(self, outdata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        outdata.fill(0)

        if status:
            self.output_callback_status_count += 1
            if getattr(status, "output_underflow", False):
                self.output_underflow_count += 1
        written = 0
        while written < frames:
            if self.audio_output_current is None:
                try:
                    turn_id, item = self.play_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:  # end-of-playback marker
                    self.assistant_audio_active = False
                    with self.state_lock:
                        turn = self.active_turn
                        if turn is not None and turn.number == int(turn_id):
                            turn.metrics.setdefault("playback_end", time.perf_counter())
                            turn.finished.set()
                    continue
                with self.state_lock:
                    turn = self.active_turn
                    valid = turn is not None and turn.number == int(turn_id) and not turn.cancel.is_set()
                    if valid and "first_playback" not in turn.metrics:
                        turn.metrics["first_playback"] = time.perf_counter()
                if not valid:
                    continue
                self.assistant_audio_active = True
                self.audio_output_current = (turn_id, item)
                self.audio_output_offset = 0

            turn_id, samples = self.audio_output_current
            with self.state_lock:
                turn = self.active_turn
                valid = turn is not None and turn.number == int(turn_id) and not turn.cancel.is_set()
            if not valid:
                self.assistant_audio_active = False
                self.audio_output_current = None
                self.audio_output_offset = 0
                continue
            remaining = samples.size - self.audio_output_offset
            count = min(frames - written, remaining)
            if count <= 0:
                self.audio_output_current = None
                self.audio_output_offset = 0
                continue
            outdata[written:written + count, 0] = samples[self.audio_output_offset:self.audio_output_offset + count]
            written += count
            self.audio_output_offset += count
            if self.audio_output_offset >= samples.size:
                self.audio_output_current = None
                self.audio_output_offset = 0

        # Track gaps between Pocket TTS audio chunks.
        if written < frames and self.assistant_audio_active:
            self.output_queue_gap_callbacks += 1
            self.output_silence_frames += frames - written

        # Reference the actual rendered speaker signal for AEC.
        self._push_aec_reference(outdata[:, 0])


    def start_audio(self) -> None:
        _console_print("\n[4/4] Opening full-duplex microphone + speaker streams...", flush=True)
        from pywebrtc_audio import AudioProcessor

        ns_level = int(os.getenv("JARVIS_LAB_NS_LEVEL", "2"))
        aec_delay_ms = int(os.getenv("JARVIS_LAB_AEC_DELAY_MS", "40"))

        self.audio_processor = AudioProcessor(
            sample_rate=SAMPLE_RATE,
            num_channels=1,
            echo_cancellation=True,
            noise_suppression=True,
            high_pass_filter=True,
            ns_level=ns_level,
            stream_delay_ms=aec_delay_ms,
        )
        self.noise_suppressor = None

        _console_print(
            f"  WebRTC echo cancellation + noise suppression enabled "
            f"(NS level {ns_level}/3, AEC delay {aec_delay_ms} ms)",
            flush=True,
        )
        in_info = sd.query_devices(self.input_device)
        out_info = sd.query_devices(self.output_device)
        in_channels = int(in_info["max_input_channels"])
        if in_channels <= 0:
            raise RuntimeError(f"Input device {self.input_device} has no input channels")
        channels_to_open = min(max(self.input_channel + 1, 2), in_channels)
        # Open all available channels on the array when possible so channel 1 is usable.
        if in_channels >= 4 and self.input_channel < 4:
            channels_to_open = 4
        _console_print(f"  Input : [{self.input_device}] {in_info['name']} â€” {channels_to_open} channel(s), using channel {self.input_channel}", flush=True)
        _console_print(f"  Output: [{self.output_device}] {out_info['name']} â€” mono at {TTS_SAMPLE_RATE} Hz", flush=True)
        self.device_snapshot = {
            "input_device_index": self.input_device,
            "input_device_name": str(in_info["name"]),
            "input_channels_opened": channels_to_open,
            "input_channel_used": self.input_channel,
            "input_sample_rate": SAMPLE_RATE,
            "output_device_index": self.output_device,
            "output_device_name": str(out_info["name"]),
            "output_sample_rate": TTS_SAMPLE_RATE,
            "output_channels": 1,
        }
        sd.check_input_settings(device=self.input_device, channels=channels_to_open, samplerate=SAMPLE_RATE, dtype="float32")
        sd.check_output_settings(device=self.output_device, channels=1, samplerate=TTS_SAMPLE_RATE, dtype="float32")
        self.input_stream = sd.InputStream(
            device=self.input_device,
            samplerate=SAMPLE_RATE,
            channels=channels_to_open,
            dtype="float32",
            blocksize=FRAME_SAMPLES,
            callback=self._audio_input_callback,
        )
        self.output_stream = sd.OutputStream(
            device=self.output_device,
            samplerate=TTS_SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=960,
            callback=self._audio_output_callback,
        )
        self.output_stream.start()
        self.input_stream.start()
        _console_print("  Microphone and continuous speaker streams are running.", flush=True)


    def _log_partial(self, text: str, when: float, speech_start: float | None) -> None:
        with self.state_lock:
            turn = self.active_turn
        delta = self._ms(when, speech_start)
        suffix = f" | {delta:.0f} ms from detected speech" if delta is not None else ""
        _console_print(f"\n[STT partial]{suffix}: {text}", flush=True)

    @staticmethod
    def _is_valid_barge_in(text: str, voiced_seconds: float) -> bool:
        """Require meaningful recognized speech before interrupting."""
        normalized = re.sub(r"\\s+", " ", text.lower()).strip(" .,!?")
        words = re.findall(r"[a-z0-9']+", normalized)

        if voiced_seconds < 0.30:
            return False

        direct_commands = {"stop", "wait", "cancel", "pause", "enough"}
        if normalized in direct_commands:
            return True

        # Ordinary interruptions need at least two recognized words.
        return len(words) >= 2 and sum(map(len, words)) >= 6

    def _launch_turn(self, turn: Turn) -> None:
        _console_print(f"\n\n[STT FINAL | turn {turn.number}] {turn.text}", flush=True)
        reporter = threading.Thread(
            target=self._report_when_done, args=(turn,), daemon=True,
            name=f"jarvis-report-{turn.number}",
        )
        self.report_threads.append(reporter)
        reporter.start()
        brain = threading.Thread(
            target=self._run_brain, args=(turn,), daemon=True,
            name=f"jarvis-brain-{turn.number}",
        )
        self.brain_threads.append(brain)
        brain.start()

    def _queue_user_turn(
        self, text: str, speech_start: float | None, first_partial: float | None,
        final_at: float, voiced_seconds: float,
    ) -> None:
        """Merge speech fragments received while Jarvis is still preparing a reply."""
        pending = self.pending_user_turn
        if pending is None:
            self.pending_user_turn = {
                "text": text,
                "speech_start": speech_start,
                "first_partial": first_partial,
                "final_at": final_at,
                "queued_at": time.perf_counter(),
                "voiced_seconds": voiced_seconds,
            }
        else:
            old_text = pending["text"].strip()
            if text.casefold() not in old_text.casefold():
                pending["text"] = f"{old_text}. {text}".strip(" .")
            if pending.get("speech_start") is None or (speech_start is not None and speech_start < pending["speech_start"]):
                pending["speech_start"] = speech_start
            if pending.get("first_partial") is None or (first_partial is not None and first_partial < pending["first_partial"]):
                pending["first_partial"] = first_partial
            pending["final_at"] = final_at
            pending["voiced_seconds"] += voiced_seconds
        _console_print(f"[TURN QUEUED] {text} â€” waiting for the current answer to finish.", flush=True)

    def _handle_final(
        self, text: str, speech_start: float | None, first_partial: float | None,
        voiced_seconds: float,
    ) -> None:
        clean = re.sub(r"\s+", " ", text).strip()
        if not clean:
            return
        normalized = clean.lower().strip(" .,!?")
        allowed_short = {"ok", "okay", "no", "yes", "go", "stop", "wait", "cancel", "pause", "jarvis"}
        if voiced_seconds < 0.18 or (len(normalized) < 3 and normalized not in allowed_short):
            _console_print(f"[STT FILTER] Ignored very short/noisy fragment: {clean!r}", flush=True)
            return

        now = time.perf_counter()
        barge_in = False
        queued_delay_ms = 0.0
        with self.state_lock:
            previous = self.active_turn
            if previous is not None and not previous.finished.is_set():
                assistant_is_audible = (
                    "first_playback" in previous.metrics
                    and "playback_end" not in previous.metrics
                )
                if assistant_is_audible:
                    if not self._is_valid_barge_in(clean, voiced_seconds):
                        _console_print(f"[BARGE-IN FILTER] Ignored short/uncertain speech during playback: {clean!r}", flush=True)
                        return
                    previous.cancel.set()
                    active_playback = getattr(self, "playback_stream", None)
                    if active_playback is not None:
                        try:
                            active_playback.abort()
                        except Exception:
                            pass
                    previous.metrics["interrupted"] = True
                    previous.metrics["barge_in_text"] = clean
                    previous.metrics.setdefault("playback_end", now)
                    previous.finished.set()
                    barge_in = True
                    queued_delay_ms = 0.0
                    if self.pending_user_turn is not None:
                        pending = self.pending_user_turn
                        if clean.casefold() not in pending["text"].casefold():
                            clean = f"{pending['text']}. {clean}".strip(" .")
                        if pending.get("speech_start") is not None and (speech_start is None or pending["speech_start"] < speech_start):
                            speech_start = pending["speech_start"]
                        if pending.get("first_partial") is not None and (first_partial is None or pending["first_partial"] < first_partial):
                            first_partial = pending["first_partial"]
                        voiced_seconds += pending.get("voiced_seconds", 0.0)
                        queued_delay_ms = max(0.0, now - pending["queued_at"]) * 1000.0
                        self.pending_user_turn = None
                    else:
                        queued_delay_ms = 0.0
                    self._clear_playback_queue()
                    _console_print(f"[BARGE-IN] Deliberate interruption detected: {clean}", flush=True)
                else:
                    # Do not cancel Gemma just because Sherpa endpointed a pause.
                    # Buffer/merge the user's next phrase until the current reply ends.
                    self._queue_user_turn(clean, speech_start, first_partial, now, voiced_seconds)
                    return
            elif previous is not None and self.pending_user_turn is not None:
                # The previous answer just finished; let its reporter activate the queue.
                self._queue_user_turn(clean, speech_start, first_partial, now, voiced_seconds)
                return

            self._clear_playback_queue()
            self.turn_number += 1
            turn = Turn(
                number=self.turn_number,
                text=clean,
                speech_start=speech_start,
                first_partial=first_partial,
                final_at=now,
                metrics={
                    "interrupted": False,
                    "barge_in": barge_in,
                    "user_voiced_seconds": round(voiced_seconds, 3),
                    "queued_before_brain_ms": round(queued_delay_ms, 1),
                    "audio_callback_overflows_at_start": self.callback_overflows,
                },
            )
            self.active_turn = turn
        self._launch_turn(turn)

    def _activate_pending_turn(self, completed_turn: Turn) -> None:
        """Start merged follow-up speech only after the current reply has finished."""
        with self.state_lock:
            if self.active_turn is not completed_turn or self.stop_event.is_set():
                return
            pending = self.pending_user_turn
            if pending is None:
                return
            self.pending_user_turn = None
            self.turn_number += 1
            queued_delay = max(0.0, time.perf_counter() - pending["queued_at"]) * 1000.0
            next_turn = Turn(
                number=self.turn_number,
                text=pending["text"],
                speech_start=pending["speech_start"],
                first_partial=pending["first_partial"],
                final_at=pending["final_at"],
                metrics={
                    "interrupted": False,
                    "barge_in": False,
                    "user_voiced_seconds": round(pending["voiced_seconds"], 3),
                    "queued_before_brain_ms": round(queued_delay, 1),
                    "audio_callback_overflows_at_start": self.callback_overflows,
                },
            )
            self.active_turn = next_turn
        _console_print(f"[TURN QUEUE RELEASED] Starting merged follow-up: {next_turn.text}", flush=True)
        self._launch_turn(next_turn)

    def _clear_playback_queue(self) -> None:
        self.assistant_audio_active = False
        while True:
            try:
                self.play_queue.get_nowait()
            except queue.Empty:
                break
        self.audio_output_current = None
        self.audio_output_offset = 0

    @staticmethod
    def _sentence_chunks(buffer: str, final: bool = False) -> tuple[list[str], str]:
        ready: list[str] = []
        rest = buffer
        while True:
            match = re.search(r"(?<=[.!?])\s+", rest)
            if match:
                piece = rest[:match.start()].strip()
                if piece:
                    ready.append(piece)
                rest = rest[match.end():].lstrip()
                continue
            if len(rest) > 125:
                cut = rest.rfind(" ", 55, 125)
                if cut > 0:
                    ready.append(rest[:cut].strip())
                    rest = rest[cut + 1:].lstrip()
                    continue
            break
        if final and rest.strip():
            ready.append(rest.strip())
            rest = ""
        return ready, rest

    def _run_brain(self, turn: Turn) -> None:
        """Stream completed response phrases to local TTS while Gemma generates."""
        assert self.ollama_client is not None

        brain_start = time.perf_counter()
        turn.metrics["brain_start"] = brain_start

        with self.history_lock:
            messages = [{"role": "system", "content": str(JARVIS_PROMPT)}]
            messages.extend(self.history[-16:])
            messages.append({"role": "user", "content": turn.text})

        payload = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0.4,
                "num_predict": self.num_predict,
                "num_ctx": self.num_ctx,
            },
        }

        answer_parts: list[str] = []
        speech_buffer = ""
        stats: dict[str, Any] = {}
        first_token_at = None

        try:
            with self.ollama_client.stream(
                "POST",
                f"{self.ollama_url}/api/chat",
                json=payload,
            ) as response:
                response.raise_for_status()

                for line in response.iter_lines():
                    if turn.cancel.is_set() or self.stop_event.is_set():
                        break
                    if not line:
                        continue

                    event = json.loads(line)
                    content = (event.get("message") or {}).get("content")

                    if isinstance(content, str) and content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                            turn.metrics["llm_first_token"] = first_token_at

                        answer_parts.append(content)
                        speech_buffer += content

                        # Release complete phrases without waiting for
                        # Gemma to finish generating the entire answer.
                        ready, speech_buffer = self._sentence_chunks(speech_buffer)

                        for phrase in ready:
                            if phrase and not turn.cancel.is_set():
                                self.tts_queue.put(("text", (turn, phrase)))

                    if event.get("done"):
                        stats = event
                        break

            answer = "".join(answer_parts).strip()

            if not turn.cancel.is_set() and not self.stop_event.is_set():
                if not answer:
                    answer = "I'm here, Sir. Please say that again."
                    self.tts_queue.put(("text", (turn, answer)))
                else:
                    # Flush the final phrase, even when it has no punctuation.
                    ready, speech_buffer = self._sentence_chunks(
                        speech_buffer, final=True
                    )
                    for phrase in ready:
                        if phrase:
                            self.tts_queue.put(("text", (turn, phrase)))

                # Commit the exchange only if this is still the active turn.
                # Interrupted questions must not pollute future context.
                with self.state_lock:
                    if (
                        self.active_turn is turn
                        and not turn.cancel.is_set()
                        and not self.stop_event.is_set()
                    ):
                        with self.history_lock:
                            self.history.extend([
                                {"role": "user", "content": turn.text},
                                {"role": "assistant", "content": answer},
                            ])
                            self.history = self.history[-18:]

                turn.metrics["answer"] = answer
                turn.metrics["brain_end"] = time.perf_counter()
                turn.metrics["ollama_stats"] = stats

        except Exception as exc:
            turn.metrics["brain_error"] = repr(exc)

            if not turn.cancel.is_set() and not self.stop_event.is_set():
                fallback = "Sorry, Sir. I couldn't complete that response."
                turn.metrics["answer"] = fallback
                turn.metrics["brain_end"] = time.perf_counter()
                self.tts_queue.put(("text", (turn, fallback)))

        finally:
            turn.metrics.setdefault(
                "answer",
                "".join(answer_parts).strip(),
            )
            # FIFO ordering ensures the end marker follows every TTS job.
            self.tts_queue.put(("end", turn))

    def _tts_worker(self) -> None:
        """Synthesize text and feed audio chunks directly to the speaker queue."""
        while not self.stop_event.is_set():
            try:
                kind, payload = self.tts_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if kind == "text":
                turn, text = payload
                if turn.cancel.is_set():
                    continue

                started = time.perf_counter()
                turn.metrics.setdefault("tts_start", started)

                try:
                    for chunk in self.tts_model.generate_audio_stream(
                        self.voice_state,
                        text,
                        max_tokens=250,
                        copy_state=True,
                        stop=turn.cancel,
                    ):
                        if turn.cancel.is_set() or self.stop_event.is_set():
                            break

                        samples = self._to_numpy(chunk).reshape(-1)
                        if samples.size == 0:
                            continue

                        turn.metrics.setdefault(
                            "tts_first_chunk", time.perf_counter()
                        )
                        turn.metrics["tts_audio_seconds"] = (
                            turn.metrics.get("tts_audio_seconds", 0.0)
                            + samples.size / TTS_SAMPLE_RATE
                        )

                        self.play_queue.put((turn.number, samples.copy()))

                except Exception as exc:
                    turn.metrics["tts_error"] = repr(exc)

                finally:
                    turn.metrics["tts_compute_seconds"] = (
                        turn.metrics.get("tts_compute_seconds", 0.0)
                        + time.perf_counter() - started
                    )

            elif kind == "end":
                turn = payload

                if turn.cancel.is_set() or self.stop_event.is_set():
                    continue

                self.play_queue.put((turn.number, None))

    def _report_when_done(self, turn: Turn) -> None:
        turn.finished.wait(timeout=240)
        m = turn.metrics
        start = turn.speech_start if turn.speech_start is not None else turn.first_partial
        first_partial_ms = self._ms(turn.first_partial, start)
        stt_final_ms = self._ms(turn.final_at, start)
        brain_start = m.get("brain_start")
        brain_end = m.get("brain_end")
        llm_first = m.get("llm_first_token")
        llm_total = self._ms(brain_end, brain_start)
        llm_first_ms = self._ms(llm_first, brain_start)
        stats = m.get("ollama_stats", {})
        prompt_ms = stats.get("prompt_eval_duration", 0) / 1e6 if stats else None
        generation_ms = stats.get("eval_duration", 0) / 1e6 if stats else None
        token_count = stats.get("eval_count", 0) if stats else 0
        tok_s = token_count / (stats.get("eval_duration", 0) / 1e9) if stats and stats.get("eval_duration", 0) else None
        tts_audio_s = m.get("tts_audio_seconds", 0.0)
        tts_compute_ms = m.get("tts_compute_seconds", 0.0) * 1000.0
        tts_rtf = (m.get("tts_compute_seconds", 0.0) / tts_audio_s) if tts_audio_s else None
        first_play = m.get("first_playback")
        playback_end = m.get("playback_end")
        row = {
            "turn": turn.number,
            "user_text": f"Turn {turn.number}",
            "user_voiced_seconds": m.get("user_voiced_seconds", 0.0),
            "queued_before_brain_ms": m.get("queued_before_brain_ms", 0.0),
            "barge_in": bool(m.get("barge_in", False)),
            "speech_to_first_partial_ms": first_partial_ms,
            "speech_to_final_ms": stt_final_ms,
            "llm_time_to_first_token_ms": llm_first_ms,
            "llm_total_ms": llm_total,
            "llm_prompt_eval_ms": round(prompt_ms, 1) if prompt_ms is not None else None,
            "llm_generation_ms": round(generation_ms, 1) if generation_ms is not None else None,
            "llm_tokens_per_second": round(tok_s, 2) if tok_s is not None else None,
            "tts_first_chunk_ms": self._ms(m.get("tts_first_chunk"), m.get("tts_start")),
            "tts_compute_ms": round(tts_compute_ms, 1),
            "tts_audio_seconds": round(tts_audio_s, 3),
            "tts_real_time_factor": round(tts_rtf, 3) if tts_rtf is not None else None,
            "final_to_first_playback_ms": self._ms(first_play, turn.final_at),
            "speech_to_first_playback_ms": self._ms(first_play, start),
            "speech_to_playback_end_ms": self._ms(playback_end, start),
            "playback_duration_ms": self._ms(playback_end, first_play),
            "interrupted": bool(m.get("interrupted", False)),
            "audio_callback_overflows": self.callback_overflows,
            "assistant_answer": "[hidden in voice-only mode]",
            "brain_error": m.get("brain_error", ""),
            "tts_error": m.get("tts_error", ""),
        }
        _console_print("\n" + "=" * 72, flush=True)
        _console_print(f"TURN {turn.number} MEASUREMENTS â€” {turn.text}", flush=True)
        _console_print(f"STT       first partial {self._fmt(first_partial_ms)} | final transcript {self._fmt(stt_final_ms)}", flush=True)
        _console_print(f"GEMMA     first token {self._fmt(llm_first_ms)} | total generation {self._fmt(llm_total)} | {self._fmt(tok_s, ' tok/s')}", flush=True)
        rtf_text = f"{tts_rtf:.2f}x realtime" if tts_rtf is not None else "n/a"
        _console_print(f"TTS       first chunk {self._fmt(row['tts_first_chunk_ms'])} after TTS start | compute {tts_compute_ms:.0f} ms | produced {tts_audio_s:.2f}s | RTF {rtf_text}", flush=True)
        _console_print(f"PLAYBACK  first sound after final transcript {self._fmt(row['final_to_first_playback_ms'])} | speech-to-first-sound {self._fmt(row['speech_to_first_playback_ms'])}", flush=True)
        _console_print(f"TOTAL     speech-to-playback-end {self._fmt(row['speech_to_playback_end_ms'])} | interrupted={row['interrupted']} | input overflows={self.callback_overflows}", flush=True)
        if m.get("brain_error"):
            _console_print(f"GEMMA ERROR: {m['brain_error']}", flush=True)
        if m.get("tts_error"):
            _console_print(f"TTS ERROR: {m['tts_error']}", flush=True)
        _console_print(f"CSV       {self.csv_path}", flush=True)
        _console_print("=" * 72 + "\n", flush=True)
        try:
            with self.report_lock:
                self.session_rows.append(dict(row))
                with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=self.csv_fields).writerow(row)
        except Exception as exc:
            _console_print(f"[METRICS CSV ERROR] {exc}", flush=True)
        self._activate_pending_turn(turn)

    @staticmethod
    def _fmt(value: Any, suffix: str = " ms") -> str:
        if value is None:
            return "n/a"
        if isinstance(value, float):
            return f"{value:.1f}{suffix}"
        return f"{value}{suffix}"

    def _status_worker(self) -> None:
        """Draw a microphone-reactive waveform on one fixed terminal line."""
        if not getattr(sys.stdout, "isatty", lambda: False)():
            _console_print("MIC LISTENING", flush=True)
            return

        columns = shutil.get_terminal_size(fallback=(100, 30)).columns
        width = max(12, min(32, columns - 20))
        glyphs = " â–â–‚â–ƒâ–„â–…â–†â–‡â–ˆ"
        smooth = 0.0
        phase = 0.0
        last_width = len("MIC LISTENING []") + width

        try:
            while not self.stop_event.is_set():
                rms = max(0.0, float(self.latest_mic_rms))
                peak = max(0.0, float(self.latest_mic_peak))

                level = min(1.0, max(rms / 0.008, peak / 0.060))
                if rms < 0.0007 and peak < 0.006:
                    level = 0.0

                smooth = 0.55 * smooth + 0.45 * level
                if level == 0.0:
                    smooth *= 0.75

                bars = []
                for i in range(width):
                    wave = abs(np.sin(phase + i * 0.58))
                    detail = 0.65 + 0.35 * abs(np.sin(phase * 0.7 - i * 0.21))
                    amplitude = smooth * wave * detail
                    height = max(1, min(8, 1 + int(amplitude * 7)))
                    bars.append(glyphs[height])

                line = "MIC LISTENING [" + "".join(bars) + "]"
                padding = max(0, last_width - len(line))

                # Carriage return rewrites the same row; no cursor jumps,
                # no scrolling region, and no animated horizontal arrow.
                sys.stdout.write("\r" + line + (" " * padding))
                sys.stdout.flush()

                phase += 0.38
                time.sleep(0.06)

        finally:
            sys.stdout.write("\r" + (" " * last_width) + "\r")
            sys.stdout.flush()
    @staticmethod
    def _numeric_summary(rows: list[dict[str, Any]], field_name: str) -> dict[str, Any] | None:
        values: list[float] = []
        for row in rows:
            value = row.get(field_name)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                values.append(float(value))
        if not values:
            return None
        return {
            "count": len(values),
            "mean": round(statistics.mean(values), 2),
            "median": round(statistics.median(values), 2),
            "min": round(min(values), 2),
            "max": round(max(values), 2),
        }

    def _save_session_reports(self) -> None:
        """Save machine-readable JSON and a human-readable report for the full run."""
        ended_at = datetime.now().astimezone()
        duration_s = max(0.0, time.perf_counter() - self.session_started_perf)
        with self.report_lock:
            rows = sorted((dict(row) for row in self.session_rows), key=lambda row: row["turn"])

        summary_fields = {
            "STT first partial (ms)": "speech_to_first_partial_ms",
            "STT final transcript (ms)": "speech_to_final_ms",
            "Gemma first token (ms)": "llm_time_to_first_token_ms",
            "Gemma total generation (ms)": "llm_total_ms",
            "Gemma generation speed (tokens/sec)": "llm_tokens_per_second",
            "TTS first audio chunk (ms from TTS start)": "tts_first_chunk_ms",
            "TTS real-time factor (x)": "tts_real_time_factor",
            "Speech to first playback (ms)": "speech_to_first_playback_ms",
            "Speech to playback end (ms)": "speech_to_playback_end_ms",
        }
        metric_summary = {
            label: self._numeric_summary(rows, field)
            for label, field in summary_fields.items()
        }
        metric_summary = {key: value for key, value in metric_summary.items() if value is not None}
        interrupted_count = sum(bool(row.get("interrupted")) for row in rows)
        brain_errors = [
            {"turn": row["turn"], "error": row["brain_error"]}
            for row in rows if row.get("brain_error")
        ]
        tts_errors = [
            {"turn": row["turn"], "error": row["tts_error"]}
            for row in rows if row.get("tts_error")
        ]
        session_data = {
            "session_id": self.session_id,
            "started_at": self.session_started_at.isoformat(timespec="seconds"),
            "ended_at": ended_at.isoformat(timespec="seconds"),
            "duration_seconds": round(duration_s, 2),
            "model_configuration": {
                "brain": self.model_name,
                "brain_backend": "local Ollama HTTP API",
                "stt": "Sherpa-ONNX streaming Zipformer EN 20M",
                "stt_model_directory": str(self.stt_model_dir),
                "stt_threads": self.stt_threads,
                "tts": "Pocket TTS",
                "tts_language": self.tts_language,
                "tts_voice": self.tts_voice,
                "tts_threads": self.tts_threads,
                "endpoint_silence_seconds": self.stt_endpoint_silence,
                "vad_rms_threshold": self.vad_rms,
                "barge_in_policy": "Only sustained 2+ word phrases or explicit stop/wait/cancel/pause commands interrupt active playback; speech during model preparation is queued and merged.",
                "sample_rate_input": SAMPLE_RATE,
                "sample_rate_output": TTS_SAMPLE_RATE,
            },
            "audio_devices": self.device_snapshot,
            "startup_measurements": self.startup_metrics,
            "session_totals": {
                "turns_transcribed": len(rows),
                "interrupted_turns": interrupted_count,
                "brain_errors": len(brain_errors),
                "tts_errors": len(tts_errors),
                "input_callback_overflows": self.callback_overflows,
                "input_callback_status_events": self.callback_status_count,
                "input_audio_seconds": round(self.total_input_frames / SAMPLE_RATE, 2),
            },
            "latency_summary": metric_summary,
            "errors": {"brain": brain_errors, "tts": tts_errors},
            "turns": rows,
            "files": {
                "turn_csv": str(self.csv_path),
                "session_json": str(self.json_path),
                "readable_report": str(self.report_path),
            },
        }
        self.json_path.write_text(json.dumps(session_data, indent=2, ensure_ascii=False), encoding="utf-8")

        lines = [
            "JARVIS LOCAL DUPLEX LAB â€” SESSION REPORT",
            "=" * 58,
            f"Session: {self.session_id}",
            f"Started: {session_data['started_at']}",
            f"Ended:   {session_data['ended_at']}",
            f"Duration: {duration_s:.1f} seconds ({duration_s / 60.0:.1f} minutes)",
            "",
            "LOCAL MODEL CONFIGURATION",
            f"Brain: {self.model_name} (Ollama, local)",
            "STT: Sherpa-ONNX streaming Zipformer EN 20M (local CPU)",
            f"TTS: Pocket TTS / {self.tts_voice} (local)",
            f"Endpoint silence: {self.stt_endpoint_silence:.2f} seconds",
            f"VAD RMS threshold: {self.vad_rms}",
            "Barge-in: deliberate phrases only; incoming speech during model preparation is queued/merged",
            "",
            "STARTUP TIMINGS",
        ]
        for key, value in self.startup_metrics.items():
            lines.append(f"{key.replace('_', ' ')}: {value}")
        lines.extend([
            "",
            "SESSION TOTALS",
            f"Recognised turns: {len(rows)}",
            f"Interrupted turns: {interrupted_count}",
            f"Gemma errors: {len(brain_errors)}",
            f"TTS errors: {len(tts_errors)}",
            f"Input overflows: {self.callback_overflows}",
            f"Input audio captured: {self.total_input_frames / SAMPLE_RATE:.1f} seconds",
            "",
            "LATENCY SUMMARY (milliseconds unless stated)",
        ])
        if metric_summary:
            for label, stats in metric_summary.items():
                lines.append(
                    f"{label}: mean {stats['mean']}, median {stats['median']}, "
                    f"min {stats['min']}, max {stats['max']} (n={stats['count']})"
                )
        else:
            lines.append("No completed turn metrics were recorded.")
        lines.extend(["", "TURN-BY-TURN RESULTS", "=" * 58])
        for row in rows:
            lines.extend([
                f"\nTURN {row['turn']} â€” {row.get('user_text', '')}",
                f"Interrupted: {row.get('interrupted', False)} | deliberate barge-in: {row.get('barge_in', False)}",
                f"User voiced: {row.get('user_voiced_seconds')} s | queued before brain: {row.get('queued_before_brain_ms')} ms",
                f"STT first partial: {row.get('speech_to_first_partial_ms')} ms | final: {row.get('speech_to_final_ms')} ms",
                f"Gemma first token: {row.get('llm_time_to_first_token_ms')} ms | total: {row.get('llm_total_ms')} ms | speed: {row.get('llm_tokens_per_second')} tok/s",
                f"TTS first chunk: {row.get('tts_first_chunk_ms')} ms | compute: {row.get('tts_compute_ms')} ms | audio: {row.get('tts_audio_seconds')} s | RTF: {row.get('tts_real_time_factor')}x",
                f"Speech to first playback: {row.get('speech_to_first_playback_ms')} ms",
                f"Speech to playback end: {row.get('speech_to_playback_end_ms')} ms",
                f"Jarvis response: {row.get('assistant_answer') or '[no complete response recorded]'}",
            ])
            if row.get("brain_error"):
                lines.append(f"Gemma error: {row['brain_error']}")
            if row.get("tts_error"):
                lines.append(f"TTS error: {row['tts_error']}")
        lines.extend([
            "",
            "A note on interpretation: RTF below 1.0x means TTS generated faster than playback; "
            "RTF above 1.0x means generation was slower than real time.",
            "Interrupted turns may have incomplete generation/playback measurements.",
        ])
        self.report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        _console_print("\n[SESSION FILES SAVED]", flush=True)
        _console_print(f"  Turn-by-turn CSV : {self.csv_path}", flush=True)
        _console_print(f"  Full session JSON: {self.json_path}", flush=True)
        _console_print(f"  Readable report  : {self.report_path}", flush=True)

    def _stt_worker_sherpa(self) -> None:
        recognizer = self.recognizer
        stream = recognizer.create_stream()
        last_text = ""
        speech_start: float | None = None
        first_partial: float | None = None
        voice_frames = 0
        voiced_frames_total = 0
        while not self.stop_event.is_set():
            try:
                samples, captured_at = self.input_queue.get(timeout=0.15)
            except queue.Empty:
                continue
            rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64)))) if samples.size else 0.0
            if rms >= self.vad_rms:
                voice_frames += 1
                voiced_frames_total += 1
                if speech_start is None and voice_frames >= 1:
                    speech_start = captured_at
            else:
                voice_frames = 0
            stream.accept_waveform(SAMPLE_RATE, samples)
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
            result = recognizer.get_result(stream)
            text = result if isinstance(result, str) else getattr(result, "text", "")
            text = str(text).strip()
            if text and text != last_text:
                when = time.perf_counter()
                if first_partial is None:
                    first_partial = when
                self._log_partial(text, when, speech_start)
                last_text = text
            if recognizer.is_endpoint(stream):
                final_text = str(text).strip()
                if final_text:
                    voiced_seconds = voiced_frames_total * (FRAME_MS / 1000.0)
                    self._handle_final(final_text, speech_start, first_partial, voiced_seconds)
                recognizer.reset(stream)
                last_text = ""
                speech_start = None
                first_partial = None
                voice_frames = 0
                voiced_frames_total = 0



    def _interrupt_active_turn_for_speech(self) -> bool:
        now = time.perf_counter()

        with self.state_lock:
            turn = self.active_turn

            if (
                turn is None
                or turn.finished.is_set()
                or turn.cancel.is_set()
            ):
                return False

            # Never interrupt while Gemma is merely preparing an answer.
            if (
                not self.assistant_audio_active
                or "first_playback" not in turn.metrics
                or "playback_end" in turn.metrics
            ):
                return False

            turn.cancel.set()
            turn.metrics["interrupted"] = True
            turn.metrics["barge_in"] = True
            turn.metrics["barge_in_reason"] = "voice_activity"
            turn.metrics["barge_in_at"] = now

            if "first_playback" in turn.metrics:
                turn.metrics.setdefault("playback_end", now)

            # A new interruption supersedes queued speech fragments.
            self.pending_user_turn = None
            turn.finished.set()

        self._clear_playback_queue()

        _console_print(
            f"[BARGE-IN] Voice detected. Cancelling turn {turn.number}.",
            flush=True,
        )
        return True

    def _stt_worker_moonshine(self) -> None:
        transcriber = self.moonshine_transcriber
        from moonshine_voice import TranscriptEventListener
        if transcriber is None:
            raise RuntimeError("Moonshine was not initialized.")

        state_lock = threading.RLock()
        state = {
            "speech_start": None,
            "first_partial": None,
            "voiced_samples": 0,
        }

        class Listener(TranscriptEventListener):
            def on_line_started(listener_self, event):
                pass

            def on_line_text_changed(listener_self, event):
                text = str(getattr(event, "text", "") or "").strip()
                line = getattr(event, "line", None)
                if not text and line is not None:
                    text = str(getattr(line, "text", "") or "").strip()
                if not text:
                    return

                now = time.perf_counter()

                with state_lock:
                    if state["speech_start"] is None:
                        state["speech_start"] = now
                    if state["first_partial"] is None:
                        state["first_partial"] = now

                    speech_start = state["speech_start"]

                self._log_partial(text, now, speech_start)

                with state_lock:
                    voiced_seconds = (
                        state["voiced_samples"] / SAMPLE_RATE
                    )

                if self._is_valid_barge_in(text, voiced_seconds):
                    self._interrupt_active_turn_for_speech()

            def on_line_completed(listener_self, event):
                line = getattr(event, "line", None)
                text = str(
                    getattr(event, "text", "")
                    or (
                        getattr(line, "text", "")
                        if line is not None else ""
                    )
                    or ""
                ).strip()

                with state_lock:
                    speech_start = state["speech_start"]
                    first_partial = state["first_partial"]
                    voiced_seconds = (
                        state["voiced_samples"] / SAMPLE_RATE
                    )

                    state["speech_start"] = None
                    state["first_partial"] = None
                    state["voiced_samples"] = 0

                if text:
                    self._handle_final(
                        text,
                        speech_start,
                        first_partial,
                        voiced_seconds,
                    )

            def on_error(listener_self, event):
                _console_print(
                    f"[STT ERROR] Moonshine: {event}",
                    flush=True,
                )

        listener = Listener()
        transcriber.add_listener(listener)
        transcriber.start()

        _console_print(
            "[MOONSHINE] Small Streaming listener started.",
            flush=True,
        )

        try:
            while not self.stop_event.is_set():
                try:
                    samples, captured_at = self.input_queue.get(
                        timeout=0.15
                    )
                except queue.Empty:
                    continue

                if not samples.size:
                    continue

                samples = np.asarray(samples, dtype=np.float32)
                rms = float(
                    np.sqrt(np.mean(np.square(samples, dtype=np.float64)))
                )

                if rms >= self.vad_rms:
                    with state_lock:
                        if state["speech_start"] is None:
                            state["speech_start"] = captured_at
                        state["voiced_samples"] += int(samples.size)

                # RMS only tracks voiced duration. It cannot cancel a turn.
                transcriber.add_audio(
                    samples.tolist(),
                    sample_rate=SAMPLE_RATE,
                )

        finally:
            try:
                transcriber.stop()
            finally:
                transcriber.close()

    def _stt_worker(self) -> None:
        if self.stt_engine == "moonshine":
            self._stt_worker_moonshine()
        else:
            self._stt_worker_sherpa()

    def run(self) -> None:
        _console_print("\n" + "=" * 72)
        _console_print("JARVIS LOCAL DUPLEX LAB â€” NO LIVEKIT / NO CLOUD SPEECH SERVICES")
        self.stt_engine = os.getenv(
            "JARVIS_STT_ENGINE", "moonshine"
        ).strip().lower()
        stt_label = (
            "Moonshine Small Streaming"
            if self.stt_engine == "moonshine"
            else "Sherpa Zipformer 20M"
        )
        _console_print(
            f"Brain: {self.model_name} | STT: {stt_label} | "
            f"TTS: Pocket TTS / {self.tts_voice}"
        )
        _console_print("Ctrl+C to stop. AEC enabled; speak naturally to interrupt JARVIS.")
        _console_print(f"Endpoint silence: {self.stt_endpoint_silence:.2f}s | barge-in: voice activity detection")
        _console_print("=" * 72, flush=True)
        self.load_models()
        self.start_audio()
        self.tts_thread = threading.Thread(target=self._tts_worker, daemon=True, name="jarvis-local-tts")
        self.tts_thread.start()
        threading.Thread(target=self._stt_worker, daemon=True, name="jarvis-local-stt").start()
        _console_print("\n[READY] Listening continuously. Speak naturally; press Ctrl+C to save the session.", flush=True)
        global _RUNTIME_QUIET
        _RUNTIME_QUIET = True
        status_thread = threading.Thread(target=self._status_worker, daemon=True, name="jarvis-fixed-status")
        status_thread.start()
        try:
            while True:
                time.sleep(0.25)
        except KeyboardInterrupt:
            _console_print("\n\n[SHUTDOWN] Stopping audio and local workers; saving all completed measurements...", flush=True)
        finally:
            # Mark the current turn as interrupted so its partial measurements are preserved.
            with self.state_lock:
                active = self.active_turn
                if active is not None and not active.finished.is_set():
                    active.cancel.set()
                    active.metrics["interrupted"] = True
                    active.metrics.setdefault("playback_end", time.perf_counter())
                    active.finished.set()
            sd.stop()
            self.stop_event.set()
            if self.input_stream is not None:
                self.input_stream.stop()
                self.input_stream.close()
            if self.output_stream is not None:
                self.output_stream.stop()
                self.output_stream.close()
            status_thread.join(timeout=1.0)
            # Give cancelled local Ollama streams time to exit before closing their sockets.
            for worker in self.brain_threads:
                worker.join(timeout=8.0)
            if self.tts_thread is not None:
                self.tts_thread.join(timeout=5.0)
            if self.ollama_client is not None:
                self.ollama_client.close()
            for worker in self.brain_threads:
                if worker.is_alive():
                    worker.join(timeout=2.0)
            # Report threads write the CSV asynchronously; wait so Ctrl+C cannot lose the last turn.
            for reporter in self.report_threads:
                reporter.join(timeout=6.0)
            if self.pending_user_turn is not None:
                _console_print(f"[SHUTDOWN] Unsent queued speech: {self.pending_user_turn['text']}", flush=True)
            _console_print(
                "[AUDIO DIAGNOSTICS] "
                f"output_underflows={self.output_underflow_count}, "
                f"output_status_events={self.output_callback_status_count}, "
                f"queue_gap_callbacks={self.output_queue_gap_callbacks}, "
                f"silence_frames_during_playback={self.output_silence_frames}, "
                f"AEC_errors={self.aec_errors}, "
                f"AEC_reference_missing_samples={self.aec_reference_underrun_samples}",
                flush=True,
            )
            self._save_session_reports()


def main() -> None:
    try:
        DuplexLab().run()
    except Exception as exc:
        _console_print(f"\n[STARTUP ERROR] {type(exc).__name__}: {exc}", flush=True)
        _console_print("Check that Ollama is running and the selected audio devices/model files exist.", flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
