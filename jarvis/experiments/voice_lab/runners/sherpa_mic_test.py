from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import sherpa_onnx

MODEL_NAME = "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
LAB_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = LAB_ROOT / "models" / MODEL_NAME
TARGET_RATE = 16_000


def downsample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Small dependency-free resampler for the diagnostic microphone test."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0 or source_rate == target_rate:
        return audio
    out_size = max(1, int(round(audio.size * target_rate / source_rate)))
    old_x = np.arange(audio.size, dtype=np.float32)
    new_x = np.linspace(0, audio.size - 1, out_size, dtype=np.float32)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def build_recognizer(num_threads: int):
    required = {
        "tokens": MODEL_DIR / "tokens.txt",
        "encoder": MODEL_DIR / "encoder-epoch-99-avg-1.int8.onnx",
        "decoder": MODEL_DIR / "decoder-epoch-99-avg-1.onnx",
        "joiner": MODEL_DIR / "joiner-epoch-99-avg-1.int8.onnx",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Sherpa model files are missing. Run prepare_local_stt.ps1 first.\n"
            + "\n".join(missing)
        )

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(required["tokens"]),
        encoder=str(required["encoder"]),
        decoder=str(required["decoder"]),
        joiner=str(required["joiner"]),
        num_threads=num_threads,
        sample_rate=TARGET_RATE,
        feature_dim=80,
        decoding_method="greedy_search",
        enable_endpoint_detection=True,
        # Conversational settings: quicker endpoint than the conservative defaults.
        rule1_min_trailing_silence=1.2,
        rule2_min_trailing_silence=0.45,
        rule3_min_utterance_length=20.0,
        provider="cpu",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Sherpa-ONNX streaming microphone test")
    parser.add_argument("--input-device", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--capture-rate", type=int, choices=(16000, 48000), default=16000)
    parser.add_argument("--list-devices", action="store_true")
    args = parser.parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return 0

    if args.threads < 1 or args.threads > 4:
        parser.error("--threads must be between 1 and 4 on this laptop")

    if not 0 <= args.input_device < len(sd.query_devices()):
        parser.error(f"Invalid input device index: {args.input_device}")

    device_info = sd.query_devices(args.input_device)
    if int(device_info["max_input_channels"]) < 1:
        parser.error(f"Device {args.input_device} has no input channels")

    print("[STT] Loading Sherpa-ONNX Streaming Zipformer 20M INT8...", flush=True)
    recognizer = build_recognizer(args.threads)
    stream = recognizer.create_stream()

    capture_rate = args.capture_rate
    try:
        sd.check_input_settings(
            device=args.input_device,
            channels=1,
            samplerate=capture_rate,
            dtype="float32",
        )
    except Exception as exc:
        if capture_rate != 16000:
            raise
        print(f"[AUDIO] Device does not accept 16 kHz directly ({exc}). Using 48 kHz capture and resampling.")
        capture_rate = 48000
        sd.check_input_settings(
            device=args.input_device,
            channels=1,
            samplerate=capture_rate,
            dtype="float32",
        )

    audio_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=100)
    stop_event = threading.Event()
    stats = {"callback_overflows": 0, "queue_drops": 0, "blocks": 0}
    stats_lock = threading.Lock()

    def audio_callback(indata, frames, time_info, status) -> None:
        if status:
            with stats_lock:
                if getattr(status, "input_overflow", False):
                    stats["callback_overflows"] += 1
        block = np.asarray(indata[:, 0], dtype=np.float32).copy()
        try:
            audio_queue.put_nowait(block)
        except queue.Full:
            with stats_lock:
                stats["queue_drops"] += 1
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                audio_queue.put_nowait(block)
            except queue.Full:
                pass

    print(f"[AUDIO] Input device {args.input_device}: {device_info['name']}", flush=True)
    print(f"[AUDIO] Capturing at {capture_rate} Hz; recogniser receives 16 kHz mono.", flush=True)
    print("[READY] Speak naturally. Press Ctrl+C to stop. Try: 'Hey Jarvis, explain what an LLM is.'\n", flush=True)

    last_partial = ""
    final_count = 0
    start_time = time.perf_counter()

    try:
        with sd.InputStream(
            device=args.input_device,
            channels=1,
            samplerate=capture_rate,
            blocksize=int(capture_rate * 0.06),
            dtype="float32",
            latency="low",
            callback=audio_callback,
        ):
            while not stop_event.is_set():
                try:
                    block = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                audio_16k = downsample_linear(block, capture_rate, TARGET_RATE)
                if audio_16k.size == 0:
                    continue

                stream.accept_waveform(TARGET_RATE, audio_16k)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)

                result = recognizer.get_result(stream)
                text = (result or "").strip()
                if text and text != last_partial:
                    print(f"\r[PARTIAL] {text[:110]:<110}", end="", flush=True)
                    last_partial = text

                if recognizer.is_endpoint(stream):
                    result = recognizer.get_result(stream)
                    final_text = (result or "").strip()
                    if final_text:
                        final_count += 1
                        elapsed = time.perf_counter() - start_time
                        print(f"\n[FINAL {final_count}] {final_text}  [{elapsed:.1f}s session]", flush=True)
                    else:
                        print("\n[ENDPOINT] (no text)", flush=True)
                    recognizer.reset(stream)
                    last_partial = ""

                with stats_lock:
                    stats["blocks"] += 1

    except KeyboardInterrupt:
        print("\n[STT] Stopping microphone test...", flush=True)
    finally:
        stop_event.set()
        with stats_lock:
            snapshot = dict(stats)
        print("\n========== SHERPA TEST SUMMARY ==========")
        print(f"Final utterances     : {final_count}")
        print(f"Audio blocks handled : {snapshot['blocks']}")
        print(f"Callback overflows   : {snapshot['callback_overflows']}")
        print(f"Queue drops          : {snapshot['queue_drops']}")
        print(f"Capture rate         : {capture_rate} Hz")
        print(f"ONNX threads         : {args.threads}")
        print("=========================================")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr, flush=True)
        raise
