#!/usr/bin/env python
"""
local_conversation.py - local voice loop for JARVIS, tuned for a 4-core CPU-only laptop

Mic -> Sherpa-ONNX streaming Zipformer 20M int8 -> Ollama (/api/chat, persistent httpx)
    -> clause chunker (first 2-3 words / first punctuation) -> Kyutai Pocket TTS
    -> 24k->48k upsample -> always-open sounddevice output

CPU policy
  * Default: the transcriber is STOPPED the moment an utterance is queued for the LLM and
    only restarted after playback has fully drained, so Ollama gets the cores.
  * --enable-barge-in keeps the transcriber running (you can interrupt / say "stop"),
    and Ollama drops from 4 to 3 threads to leave room for it.
  * PyTorch (Pocket TTS): 2 intra-op threads, 1 inter-op thread.
  * Every request uses IDENTICAL Ollama options, so Ollama never reloads the model mid-session.

Each turn prints a [METRICS] line and appends a row to
jarvis/experiments/voice_lab/results/continuous_local_sessions.csv
"""
import argparse
import csv
import json
import queue
import random
import re
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import sounddevice as sd

now = time.perf_counter

HERE = Path(__file__).resolve().parent                     # ...\voice_lab\runners
VOICE_LAB = HERE.parent                                    # ...\voice_lab
DEFAULT_STT_DIR = VOICE_LAB / "models" / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
DEFAULT_CSV = VOICE_LAB / "results" / "continuous_local_sessions.csv"

SYSTEM_PROMPT = (
    "You are Jarvis, a voice assistant. Answer in one or two short spoken "
    "sentences. Plain words only: no lists, no markdown, no emojis."
)
ACK_PHRASES = ["Okay.", "Right.", "Sure.", "Hmm."]

CSV_FIELDS = [
    "timestamp", "model", "turn", "user_text", "ollama_threads", "tts_threads", "num_ctx",
    "enable_barge_in", "endpoint_silence_ms", "merge_pause_ms",
    "first_token_ms", "prompt_eval_ms", "load_ms", "eval_tokens", "tokens_per_s",
    "first_clause_ms", "tts_first_chunk_ms", "tts_rtf",
    "first_playback_ms", "total_from_end_of_speech_ms", "underruns", "reply",
]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Local JARVIS voice loop (benchmark-friendly)")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--in-device", type=int, default=6)
    p.add_argument("--out-device", type=int, default=9)
    p.add_argument("--out-rate", type=int, default=48000)

    # STT
    p.add_argument("--stt-dir", default=str(DEFAULT_STT_DIR))
    p.add_argument("--stt-threads", type=int, default=2)
    p.add_argument("--endpoint-silence", type=float, default=0.30,
                   help="recognizer endpoint: trailing silence in seconds")
    p.add_argument("--merge-pause-ms", type=int, default=120,
                   help="extra hold after the endpoint; if you resume speaking inside it, the pieces merge into one turn")
    p.add_argument("--enable-barge-in", action="store_true",
                   help="keep STT running during replies (interrupt / 'stop'); costs CPU")

    # LLM
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    p.add_argument("--model", "--ollama-model", dest="model", default="gemma4:e2b")
    p.add_argument("--ollama-threads", type=int, default=None,
                   help="default: 4 when STT is paused during inference, 3 with --enable-barge-in")
    p.add_argument("--num-ctx", type=int, default=384)
    p.add_argument("--max-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--history-turns", type=int, default=2)
    p.add_argument("--system", default=SYSTEM_PROMPT, help='system prompt; "" sends none (use the Modelfile\'s)')
    p.add_argument("--keep-others", action="store_true", help="do NOT unload other Ollama models at start")

    # TTS
    p.add_argument("--voice", default="michael")
    p.add_argument("--tts-threads", type=int, default=2)
    p.add_argument("--first-prebuffer", type=float, default=0.20)
    p.add_argument("--rebuffer", type=float, default=0.15)
    p.add_argument("--first-min-words", type=int, default=2)
    p.add_argument("--first-max-words", type=int, default=3)
    p.add_argument("--next-min-words", type=int, default=6)
    p.add_argument("--next-max-words", type=int, default=14)
    p.add_argument("--ack", action="store_true", help="play a pre-rendered 'Okay.' at end of speech")

    # Barge-in tuning (only used with --enable-barge-in)
    p.add_argument("--barge-words", type=int, default=2)
    p.add_argument("--echo-ratio", type=float, default=0.7)

    p.add_argument("--csv", default=str(DEFAULT_CSV))
    a = p.parse_args()
    if a.ollama_threads is None:
        a.ollama_threads = 3 if a.enable_barge_in else 4
    return a


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def set_high_priority():
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.SetPriorityClass(k.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL
    except Exception:
        pass


def clean_for_tts(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"[*_#`~>|\[\]{}<>\\^]", "", text)
    text = re.sub(r"[^\w\s.,;:!?'\"%$&()+\-/@]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text) else ""


def words_of(text: str):
    return re.findall(r"[a-z0-9']+", text.lower())


class ThinkFilter:
    """Drops <think>...</think> if a model emits it in content despite think=false."""
    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self):
        self.inside = False
        self.buf = ""

    def feed(self, s: str) -> str:
        self.buf += s
        out = ""
        while True:
            if self.inside:
                i = self.buf.find(self.CLOSE)
                if i < 0:
                    self.buf = self.buf[-(len(self.CLOSE) - 1):]
                    return out
                self.buf = self.buf[i + len(self.CLOSE):]
                self.inside = False
            else:
                i = self.buf.find(self.OPEN)
                if i >= 0:
                    out += self.buf[:i]
                    self.buf = self.buf[i + len(self.OPEN):]
                    self.inside = True
                    continue
                hold = 0
                for k in range(min(len(self.OPEN) - 1, len(self.buf)), 0, -1):
                    if self.OPEN.startswith(self.buf[-k:]):
                        hold = k
                        break
                out += self.buf[:len(self.buf) - hold]
                self.buf = self.buf[len(self.buf) - hold:]
                return out

    def flush(self) -> str:
        out = "" if self.inside else self.buf
        self.buf = ""
        return out


class Upsample2x:
    """Stateful 24k->48k linear interpolation (carries one sample => no clicks between chunks)."""

    def __init__(self):
        self.prev = 0.0

    def reset(self):
        self.prev = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if x.size == 0:
            return x
        shifted = np.empty_like(x)
        shifted[0] = self.prev
        shifted[1:] = x[:-1]
        out = np.empty(x.size * 2, dtype=np.float32)
        out[0::2] = (shifted + x) * 0.5
        out[1::2] = x
        self.prev = float(x[-1])
        return out


class Turn:
    _ids = 0

    def __init__(self, text: str, t_endpoint: float):
        Turn._ids += 1
        self.id = Turn._ids
        self.text = text
        self.cancel = threading.Event()
        self.tts_done = threading.Event()
        self.resp = None
        self.done = False
        self.t_endpoint = t_endpoint      # moment the utterance was queued for the LLM
        self.t_request = None
        self.t_token = None
        self.t_clause = None
        self.t_tts_start = None
        self.t_tts_chunk = None
        self.t_play = None
        self.first_clause_text = ""
        self.ack_used = False
        self.reply = ""
        self.llm_stats = {}
        self.tts_synth_s = 0.0
        self.tts_audio_s = 0.0
        self.underruns0 = 0


# --------------------------------------------------------------------------- #
# Clause chunker
# --------------------------------------------------------------------------- #
class ClauseChunker:
    ENDERS = ".!?"

    def __init__(self, first_min, first_max, next_min, next_max):
        self.fm, self.fx, self.nm, self.nx = first_min, first_max, next_min, next_max
        self.buf = ""
        self.count = 0

    def feed(self, tok: str):
        self.buf += tok
        out = []
        while True:
            cut = self._cut()
            if cut is None:
                break
            out.append(self.buf[:cut])
            self.buf = self.buf[cut:]
            self.count += 1
        return out

    def flush(self):
        rest, self.buf = self.buf, ""
        return rest if rest.strip() else ""

    def _cut(self):
        first = self.count == 0
        min_w = self.fm if first else self.nm
        max_w = self.fx if first else self.nx
        buf = self.buf
        for m in re.finditer(r"[,;:!?.\u2014\u2013](?=\s)", buf):
            end = m.end()
            wc = len(buf[:end].split())
            need = (1 if first else 3) if m.group() in self.ENDERS else min_w
            if wc >= need:
                return end
        for i, m in enumerate(re.finditer(r"\S+\s", buf), 1):
            if i >= max_w:
                return m.end()
        return None


# --------------------------------------------------------------------------- #
# Playback: always-open stream, ring buffer, fades, generation guard
# --------------------------------------------------------------------------- #
class Playback:
    FADE = 96

    def __init__(self, device, rate, first_prebuffer_s, rebuffer_s):
        self.rate = rate
        self.q = deque()
        self.buffered = 0
        self.lock = threading.Lock()
        self.first_need = int(first_prebuffer_s * rate)
        self.need = self.first_need
        self.rebuffer_need = int(rebuffer_s * rate)
        self.armed = True
        self.expecting = False
        self.turn_id = 0
        self.turn = None
        self.fade_in = False
        self.underruns = 0

        err = None
        for ch in (1, 2):
            try:
                self.stream = sd.OutputStream(
                    device=device, samplerate=rate, channels=ch, dtype="float32",
                    blocksize=960, latency="low", callback=self._callback)
                break
            except sd.PortAudioError as e:
                err = e
        else:
            raise err
        self.stream.start()

    def begin_turn(self, turn: Turn):
        with self.lock:
            self._clear_locked(fade=True)
            self.turn_id = turn.id
            self.turn = turn
            self.expecting = True
            self.armed = True
            self.need = self.first_need

    def push(self, turn_id: int, audio: np.ndarray) -> bool:
        with self.lock:
            if turn_id != self.turn_id:
                return False
            self.q.append(audio.astype(np.float32, copy=False))
            self.buffered += audio.size
            return True

    def finish_turn(self, turn_id: int):
        with self.lock:
            if turn_id == self.turn_id:
                self.expecting = False

    def cancel(self):
        with self.lock:
            self.turn_id = -1
            self.expecting = False
            self._clear_locked(fade=True)

    def is_active(self) -> bool:
        return self.expecting or self.buffered > 0

    def wait_until_drained(self, turn_id: int, timeout: float = 30.0):
        """Block until every queued sample of this turn has been handed to the sound card."""
        end = now() + timeout
        while now() < end:
            with self.lock:
                if turn_id != self.turn_id or (not self.expecting and self.buffered == 0):
                    break
            time.sleep(0.01)
        time.sleep(0.08)  # output device latency tail

    def _clear_locked(self, fade: bool):
        keep = None
        if fade and self.q and not self.armed:
            head = self.q[0][:480].copy()
            head *= np.linspace(1.0, 0.0, head.size, dtype=np.float32)
            keep = head
        self.q.clear()
        self.buffered = 0
        if keep is not None:
            self.q.append(keep)
            self.buffered = keep.size
        self.armed = True

    def _callback(self, outdata, frames, time_info, status):
        out = np.zeros(frames, dtype=np.float32)
        t_audible = None
        with self.lock:
            if self.armed:
                ready = self.buffered >= self.need or (not self.expecting and self.buffered > 0)
                if ready:
                    self.armed = False
                    self.fade_in = True
                    t_audible = now() + max(0.0, time_info.outputBufferDacTime - time_info.currentTime)
            if not self.armed:
                filled = 0
                while filled < frames and self.q:
                    chunk = self.q[0]
                    take = min(frames - filled, chunk.size)
                    out[filled:filled + take] = chunk[:take]
                    if take == chunk.size:
                        self.q.popleft()
                    else:
                        self.q[0] = chunk[take:]
                    filled += take
                    self.buffered -= take
                if filled < frames:
                    n = min(self.FADE, filled)
                    if n:
                        out[filled - n:filled] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
                    self.armed = True
                    self.need = self.rebuffer_need
                    if self.expecting:
                        self.underruns += 1
                if self.fade_in and filled:
                    n = min(self.FADE, filled)
                    out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
                    self.fade_in = False
        if t_audible is not None and self.turn is not None and self.turn.t_play is None:
            self.turn.t_play = t_audible
        outdata[:] = out[:, None]


# --------------------------------------------------------------------------- #
# TTS: Kyutai Pocket TTS adapter (the only code that touches the pocket_tts API)
# --------------------------------------------------------------------------- #
class PocketTTS:
    def __init__(self, voice: str, threads: int):
        import torch
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)      # must run before any parallel work
        except RuntimeError:
            pass
        from pocket_tts import TTSModel

        self.model = TTSModel.load_model(language="english_18m_2026-10")
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        self.state = self.model.get_state_for_audio_prompt(voice)

    def stream(self, text: str):
        if hasattr(self.model, "generate_audio_stream"):
            it = self.model.generate_audio_stream(self.state, text)
        else:
            it = [self.model.generate_audio(self.state, text)]
        for chunk in it:
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().cpu().numpy()
            yield np.asarray(chunk, dtype=np.float32).reshape(-1)


# --------------------------------------------------------------------------- #
# Transcriber: mic + Sherpa-ONNX recognizer with start()/stop()
# stop()  = audio is discarded and NOTHING is decoded  -> zero STT CPU while Ollama runs
# start() = recognizer state is reset on the next block, then decoding resumes
# --------------------------------------------------------------------------- #
class Transcriber:
    def __init__(self, a):
        import sherpa_onnx

        d = Path(a.stt_dir)
        if not d.is_dir():
            sys.exit(f"STT model folder not found: {d}")

        def pick(pattern, prefer_int8=True, exclude_int8=False):
            files = sorted(d.glob(pattern))
            if exclude_int8:
                files = [f for f in files if "int8" not in f.name] or files
            elif prefer_int8:
                files = [f for f in files if "int8" in f.name] or files
            if not files:
                sys.exit(f"Missing {pattern} in {d}")
            return str(files[0])

        self.rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=pick("encoder*.onnx"),
            decoder=pick("decoder*.onnx", exclude_int8=True),
            joiner=pick("joiner*.onnx"),
            num_threads=a.stt_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="greedy_search",
            provider="cpu",
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=a.endpoint_silence,
            rule3_min_utterance_length=20.0,
        )
        self.a = a
        self.mic_q: queue.Queue = queue.Queue(maxsize=200)
        self.paused = False
        self.need_reset = False
        self.mic = None
        self.mic_rate = 16000

    def open_mic(self):
        info = sd.query_devices(self.a.in_device, "input")
        max_channels = int(info["max_input_channels"])

        if max_channels < 1:
            raise RuntimeError("Selected device has no input channels.")

        # Prefer channel 1, which tested stronger on this microphone.
        # Fall back to mono/channel 0 if stereo capture cannot be opened.
        channel_options = [2, 1] if max_channels >= 2 else [1]
        err = None

        def cb(indata, frames, t, status):
            try:
                channel = 1 if indata.shape[1] > 1 else 0
                self.mic_q.put_nowait(indata[:, channel].copy())
            except queue.Full:
                pass

        for channels in channel_options:
            for rate in (16000, None):
                try:
                    sr = rate or int(info["default_samplerate"])

                    self.mic = sd.InputStream(
                        device=self.a.in_device,
                        channels=channels,
                        samplerate=sr,
                        dtype="float32",
                        blocksize=int(sr * 0.04),
                        callback=cb,
                    )

                    self.mic_rate = sr
                    self.mic.start()

                    selected_channel = 1 if channels >= 2 else 0
                    print(
                        f"[mic] {info['name']} | "
                        f"channels={channels} | "
                        f"using channel {selected_channel} | "
                        f"sample rate={sr}"
                    )
                    return

                except sd.PortAudioError as e:
                    err = e

        raise err if err is not None else RuntimeError(
            "Could not open the selected microphone."
        )
    def stop(self):
        self.paused = True
        self.need_reset = True

    def start(self):
        self.drain()
        self.paused = False

    def drain(self):
        try:
            while True:
                self.mic_q.get_nowait()
        except queue.Empty:
            pass

    def close(self):
        try:
            if self.mic is not None:
                self.mic.stop()
        except Exception:
            pass


def result_text(rec, stream) -> str:
    r = rec.get_result(stream)
    text = r if isinstance(r, str) else getattr(r, "text", "")
    return text.strip().lower()


def write_csv(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    target = path
    if path.exists() and path.stat().st_size > 0:
        with open(path, newline="", encoding="utf-8") as f:
            first = f.readline().strip()
        if first != ",".join(CSV_FIELDS):
            target = path.with_name(path.stem + "_v2" + path.suffix)
            if not getattr(write_csv, "warned", False):
                print(f"[csv] existing header differs; writing to {target.name} instead (your original is untouched)")
                write_csv.warned = True
    new = not target.exists() or target.stat().st_size == 0
    with open(target, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


# --------------------------------------------------------------------------- #
# The assistant
# --------------------------------------------------------------------------- #
class Jarvis:
    END = object()

    def __init__(self, a):
        self.a = a
        self.running = True
        self.history = deque(maxlen=a.history_turns)
        self.turn: Turn | None = None
        self.spoken_words: set[str] = set()
        self.swallow = False
        self.was_interrupted = False
        self.turn_lock = threading.Lock()
        self.tts_q: queue.Queue = queue.Queue()
        self.acks = []

        print(f"[init] loading Pocket TTS (torch threads={a.tts_threads}, interop=1) ...")
        self.tts = PocketTTS(a.voice, a.tts_threads)
        self.up = Upsample2x()
        print("[init] loading Sherpa-ONNX ...")
        self.transcriber = Transcriber(a)
        self.http = httpx.Client(
            base_url=a.ollama_url,
            timeout=httpx.Timeout(connect=2.0, read=180.0, write=5.0, pool=2.0),
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=1, keepalive_expiry=3600),
            trust_env=False,
        )
        self.play = Playback(a.out_device, a.out_rate, a.first_prebuffer, a.rebuffer)

    # ---- warm-up ---------------------------------------------------------------
    def warmup(self):
        a = self.a
        print("[init] warming TTS ...")
        for _ in self.tts.stream("Hello there, I am ready."):
            pass
        if a.ack:
            up = Upsample2x()
            for ph in ACK_PHRASES:
                audio = [up(c) for c in self.tts.stream(ph)]
                up.reset()
                self.acks.append(np.concatenate(audio))
        if not a.keep_others:
            self._unload_others()
        print(f"[init] loading + warming Ollama model {a.model} (first load can take a while) ...")
        try:
            t0 = now()
            r = self.http.post("/api/chat", json=self._payload("Hi.", stream=False, num_predict=2))
            r.raise_for_status()
            print(f"[init] model ready in {now() - t0:.1f} s")
        except Exception as e:
            print(f"[warn] Ollama warm-up failed ({e}). Is `ollama serve` running and the model pulled?")

    def _unload_others(self):
        """Two models resident at once can push a 16 GB laptop into swap. Keep only the target."""
        try:
            tgt = self.a.model if ":" in self.a.model else self.a.model + ":latest"
            for m in self.http.get("/api/ps").json().get("models", []):
                name = m.get("name") or m.get("model")
                if name and name != tgt:
                    self.http.post("/api/generate", json={"model": name, "keep_alive": 0})
                    print(f"[init] unloaded {name}")
        except Exception as e:
            print(f"[warn] could not check loaded models: {e}")

    def _payload(self, user_text, stream=True, num_predict=None):
        msgs = []
        if self.a.system:
            msgs.append({"role": "system", "content": self.a.system})
        for u, asst in self.history:                      # last N turns only
            msgs.append({"role": "user", "content": u[:240]})
            msgs.append({"role": "assistant", "content": asst[:300]})
        msgs.append({"role": "user", "content": user_text})
        return {
            "model": self.a.model,
            "messages": msgs,
            "stream": stream,
            "think": False,
            "keep_alive": -1,
            "options": {                                  # identical every call => no model reload
                "num_ctx": self.a.num_ctx,
                "num_predict": num_predict or self.a.max_tokens,
                "num_thread": self.a.ollama_threads,
                "temperature": self.a.temperature,
                "top_k": 40,
            },
        }

    # ---- STT / endpointing / merge-pause / barge-in ------------------------------
    def stt_loop(self):
        a = self.a
        tr = self.transcriber
        rec = tr.rec
        stream = rec.create_stream()
        last_text = ""
        pending = ""
        deadline = 0.0
        was_active = False
        merge_s = a.merge_pause_ms / 1000.0

        while self.running:
            try:
                block = tr.mic_q.get(timeout=0.05)
            except queue.Empty:
                block = None
            t_now = now()

            if tr.paused:
                continue                                   # STT stopped: no decoding, no CPU
            if tr.need_reset:
                rec.reset(stream)
                last_text, pending = "", ""
                tr.need_reset = False

            if pending and t_now >= deadline:
                text, pending = pending, ""
                self._submit(text, t_now)
                continue
            if block is None:
                continue

            if a.enable_barge_in:
                active = self._busy()
                if was_active and not active:
                    was_active = False
                    if self.was_interrupted:
                        self.was_interrupted = False
                    else:
                        rec.reset(stream)
                        last_text = ""
                        self.swallow = False
                        tr.drain()
                        continue
                was_active = active
            else:
                active = False

            stream.accept_waveform(tr.mic_rate, block)
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = result_text(rec, stream)
            endpoint = rec.is_endpoint(stream)

            if text and pending:
                deadline = float("inf")                   # you are still talking: hold the merge

            if active and text and text != last_text:
                ws = words_of(text)
                if text.startswith("stop"):
                    self._interrupt("stop")
                    self.swallow = True
                elif len(ws) >= a.barge_words and not self._is_echo(ws):
                    self._interrupt("barge-in")
            last_text = text

            if endpoint:
                final = text
                rec.reset(stream)
                last_text = ""
                if self.swallow:
                    self.swallow = False
                    continue
                if not final:
                    continue
                if a.enable_barge_in:
                    if self._busy() and self._is_echo(words_of(final)):
                        continue
                    final = self._strip_echo_prefix(final)
                    if not final:
                        continue
                pending = (pending + " " + final).strip()
                deadline = t_now + merge_s
                if merge_s <= 0:
                    text, pending = pending, ""
                    self._submit(text, t_now)

    def _submit(self, text: str, t: float):
        if text.startswith("stop"):
            if self.a.enable_barge_in:
                self._interrupt("stop")
            return
        self.start_turn(text, t)

    def _busy(self) -> bool:
        t = self.turn
        return self.play.is_active() or (t is not None and not t.done)

    def _is_echo(self, ws) -> bool:
        if not ws or not self.spoken_words:
            return False
        return sum(1 for w in ws if w in self.spoken_words) / len(ws) >= self.a.echo_ratio

    def _strip_echo_prefix(self, text: str) -> str:
        ws = text.split()
        i = 0
        cancelled = self.turn is not None and self.turn.cancel.is_set()
        while cancelled and i < len(ws) - 1 and words_of(ws[i]) and words_of(ws[i])[0] in self.spoken_words:
            i += 1
        return " ".join(ws[i:])

    # ---- interrupt (barge-in mode / shutdown) -------------------------------------
    def _interrupt(self, why: str):
        with self.turn_lock:
            self.was_interrupted = why != "shutdown"
            t = self.turn
            if t is not None and not t.cancel.is_set():
                t.cancel.set()
                if t.resp is not None:
                    try:
                        t.resp.close()
                    except Exception:
                        pass
            self._clear_tts_queue()
            self.play.cancel()
            if t is not None and not t.done:
                print(f"[interrupt] {why}")

    def _clear_tts_queue(self):
        try:
            while True:
                self.tts_q.get_nowait()
        except queue.Empty:
            pass

    # ---- one conversational turn --------------------------------------------------
    def start_turn(self, text: str, t_endpoint: float):
        if not self.a.enable_barge_in:
            self.transcriber.stop()                        # give Ollama the cores, right now
        with self.turn_lock:
            old = self.turn
            if old is not None and not old.cancel.is_set() and not old.done:
                old.cancel.set()
                if old.resp is not None:
                    try:
                        old.resp.close()
                    except Exception:
                        pass
            self._clear_tts_queue()
            turn = Turn(text, t_endpoint)
            turn.underruns0 = self.play.underruns
            self.turn = turn
            self.spoken_words = set()
            self.play.begin_turn(turn)
        print(f'\n[turn {turn.id}] heard: "{text}"')
        if self.a.ack and self.acks:
            if self.play.push(turn.id, random.choice(self.acks)):
                turn.ack_used = True
        threading.Thread(target=self._run_turn, args=(turn,), daemon=True).start()

    def _emit(self, turn: Turn, clause: str):
        clause = clean_for_tts(clause)
        if not clause:
            return
        if turn.t_clause is None:
            turn.t_clause = now()
            turn.first_clause_text = clause
        self.spoken_words.update(words_of(clause))
        self.tts_q.put((turn, clause))

    def _run_turn(self, turn: Turn):
        a = self.a
        try:
            chunker = ClauseChunker(a.first_min_words, a.first_max_words, a.next_min_words, a.next_max_words)
            think = ThinkFilter()
            reply = []
            try:
                turn.t_request = now()
                with self.http.stream("POST", "/api/chat", json=self._payload(turn.text)) as resp:
                    turn.resp = resp
                    if turn.cancel.is_set():
                        return
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if turn.cancel.is_set():
                            break
                        if not line:
                            continue
                        obj = json.loads(line)
                        tok = think.feed(obj.get("message", {}).get("content", ""))
                        if tok:
                            if turn.t_token is None:
                                turn.t_token = now()
                            reply.append(tok)
                            for clause in chunker.feed(tok):
                                self._emit(turn, clause)
                        if obj.get("done"):
                            turn.llm_stats = obj
                            break
                if not turn.cancel.is_set():
                    tail = think.flush()
                    if tail:
                        reply.append(tail)
                        for clause in chunker.feed(tail):
                            self._emit(turn, clause)
                    rest = chunker.flush()
                    if rest:
                        self._emit(turn, rest)
            except Exception as e:
                if not turn.cancel.is_set():
                    print(f"[llm error] {type(e).__name__}: {e}")
            finally:
                turn.reply = "".join(reply).strip()
                if turn.reply and not turn.cancel.is_set():
                    self.history.append((turn.text, turn.reply))
                if not turn.cancel.is_set():
                    self.tts_q.put((turn, Jarvis.END))
                else:
                    self.play.finish_turn(turn.id)
                turn.done = True

            if not turn.cancel.is_set():
                turn.tts_done.wait(timeout=90)
                self.play.wait_until_drained(turn.id, timeout=60)
                self._report(turn)
        finally:
            if not a.enable_barge_in and self.running:
                time.sleep(0.25)                           # let the speaker tail die out
                self.transcriber.start()                   # STT resumes only after playback drained

    # ---- TTS worker -----------------------------------------------------------------
    def tts_loop(self):
        import torch
        torch.set_num_threads(self.a.tts_threads)          # OpenMP setting is per-thread
        last_turn_id = None
        while self.running:
            try:
                turn, item = self.tts_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if turn.cancel.is_set():
                continue
            if turn.id != last_turn_id:
                self.up.reset()
                last_turn_id = turn.id
            if item is Jarvis.END:
                self.play.finish_turn(turn.id)
                turn.tts_done.set()
                continue
            try:
                t0 = now()
                first = True
                for chunk in self.tts.stream(item):
                    if turn.cancel.is_set():
                        break
                    if first:
                        first = False
                        if turn.t_tts_chunk is None:
                            turn.t_tts_start = t0
                            turn.t_tts_chunk = now()
                    turn.tts_audio_s += chunk.size / self.tts.sample_rate
                    self.play.push(turn.id, self.up(chunk))
                turn.tts_synth_s += now() - t0
            except Exception as e:
                print(f"[tts error] {type(e).__name__}: {e}")

    # ---- metrics ----------------------------------------------------------------------
    def _report(self, turn: Turn):
        a = self.a

        def ms(x, y):
            return None if x is None or y is None else round((x - y) * 1000)

        st = turn.llm_stats or {}
        first_token = ms(turn.t_token, turn.t_request)
        first_clause = ms(turn.t_clause, turn.t_endpoint)
        tts_first = ms(turn.t_tts_chunk, turn.t_tts_start)
        rtf = round(turn.tts_synth_s / turn.tts_audio_s, 2) if turn.tts_audio_s > 0 else None
        first_play = ms(turn.t_play, turn.t_endpoint)
        total = None if first_play is None else first_play + round(a.endpoint_silence * 1000) + a.merge_pause_ms
        prompt_ms = round(st.get("prompt_eval_duration", 0) / 1e6) if st else None
        load_ms = round(st.get("load_duration", 0) / 1e6) if st else None
        n_tok = st.get("eval_count") if st else None
        tps = round(st["eval_count"] / (st["eval_duration"] / 1e9), 1) if st.get("eval_duration") else None
        underruns = self.play.underruns - turn.underruns0

        print(
            f"[METRICS] model={a.model} first token={first_token} ms | first playback={first_play} ms "
            f"(~{total} ms after you stopped talking{', ack' if turn.ack_used else ''}) | "
            f"TTS first chunk={tts_first} ms | TTS RTF={rtf} | prompt eval={prompt_ms} ms | "
            f"{n_tok} tok @ {tps} tok/s | underruns={underruns}"
        )
        if load_ms and load_ms > 500:
            print(f"[warn] Ollama reloaded the model this turn (load {load_ms} ms) - something changed its options or RAM is tight")
        print(f"  first clause @ {first_clause} ms: \"{turn.first_clause_text}\"")
        print(f"  reply: {turn.reply}")

        try:
            write_csv(Path(a.csv), {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "model": a.model, "turn": turn.id, "user_text": turn.text,
                "ollama_threads": a.ollama_threads, "tts_threads": a.tts_threads, "num_ctx": a.num_ctx,
                "enable_barge_in": a.enable_barge_in,
                "endpoint_silence_ms": round(a.endpoint_silence * 1000), "merge_pause_ms": a.merge_pause_ms,
                "first_token_ms": first_token, "prompt_eval_ms": prompt_ms, "load_ms": load_ms,
                "eval_tokens": n_tok, "tokens_per_s": tps,
                "first_clause_ms": first_clause, "tts_first_chunk_ms": tts_first, "tts_rtf": rtf,
                "first_playback_ms": first_play, "total_from_end_of_speech_ms": total,
                "underruns": underruns, "reply": turn.reply,
            })
        except Exception as e:
            print(f"[csv error] {e}")

    # ---- run ---------------------------------------------------------------------------
    def run(self):
        a = self.a
        threading.Thread(target=self.tts_loop, daemon=True).start()
        self.warmup()
        self.transcriber.open_mic()
        threading.Thread(target=self.stt_loop, daemon=True).start()
        print(f"\n[config] model={a.model} ollama_threads={a.ollama_threads} tts_threads={a.tts_threads} "
              f"stt_threads={a.stt_threads} num_ctx={a.num_ctx} max_tokens={a.max_tokens} "
              f"barge_in={a.enable_barge_in} endpoint={a.endpoint_silence}s merge={a.merge_pause_ms}ms")
        mode = "say 'stop' or talk over me to interrupt" if a.enable_barge_in else \
            "STT pauses while I answer (use --enable-barge-in to interrupt)"
        print(f"[ready] Speak now - {mode}. Ctrl+C to quit.\n")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self._interrupt("shutdown")
            self.transcriber.close()
            try:
                self.play.stream.stop()
                self.http.close()
            except Exception:
                pass


def main():
    a = parse_args()
    if a.list_devices:
        print(sd.query_devices())
        return
    set_high_priority()
    Jarvis(a).run()


if __name__ == "__main__":
    main()