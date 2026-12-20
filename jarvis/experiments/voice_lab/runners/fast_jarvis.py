#!/usr/bin/env python
"""
local_conversation.py - low-latency, full-duplex local voice loop for JARVIS

  Mic -> Sherpa-ONNX streaming Zipformer 20M int8 (2 threads, greedy, fast endpoint)
      -> Ollama /api/chat over ONE persistent httpx connection (think=false, tiny ctx)
      -> clause chunker (first clause at 3-5 words / first comma)
      -> Kyutai Pocket TTS (1 torch thread), streamed chunk by chunk
      -> 24k -> 48k upsample (stateful, click-free) -> always-open sounddevice stream

Barge-in: any real user speech (or "stop...") cancels the Ollama stream, the TTS
generator and the playback buffer, and clears pending clauses.

Every turn prints a per-stage latency breakdown so you can see where time goes.
"""
import os

# Must be set BEFORE torch / numpy BLAS load. Keeps Pocket TTS from fighting Ollama.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import queue
import random
import re
import sys
import threading
import time
from collections import deque
from pathlib import Path

import httpx
import numpy as np
import sounddevice as sd

now = time.perf_counter

HERE = Path(__file__).resolve().parent
DEFAULT_STT_DIR = HERE.parent / "models" / "sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"

SYSTEM_PROMPT = (
    "You are Jarvis, a voice assistant. Answer in one or two short spoken "
    "sentences. Plain words only: no lists, no markdown, no emojis."
)

ACK_PHRASES = ["Okay.", "Right.", "Sure.", "Hmm."]


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Low-latency local JARVIS voice loop")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--in-device", type=int, default=6)
    p.add_argument("--out-device", type=int, default=9)
    p.add_argument("--out-rate", type=int, default=48000)

    # STT
    p.add_argument("--stt-dir", default=str(DEFAULT_STT_DIR))
    p.add_argument("--stt-threads", type=int, default=2)
    p.add_argument("--endpoint-silence", type=float, default=0.35,
                   help="trailing silence (s) that ends your turn; lower = faster but cuts you off")

    # LLM
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434")  # not 'localhost': avoids IPv6 retry delay
    p.add_argument("--model", default="gemma3:1b")
    p.add_argument("--ollama-threads", type=int, default=3)
    p.add_argument("--num-ctx", type=int, default=512)
    p.add_argument("--max-tokens", type=int, default=60)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--history-turns", type=int, default=2)

    # TTS
    p.add_argument("--voice", default="michael")
    p.add_argument("--first-prebuffer", type=float, default=0.20, help="seconds buffered before FIRST playback")
    p.add_argument("--rebuffer", type=float, default=0.15, help="seconds re-buffered after a mid-turn underrun")
    p.add_argument("--first-min-words", type=int, default=3)
    p.add_argument("--first-max-words", type=int, default=5)
    p.add_argument("--next-min-words", type=int, default=6)
    p.add_argument("--next-max-words", type=int, default=14)
    p.add_argument("--ack", action="store_true",
                   help="play a pre-rendered 'Okay.' instantly at end of speech (hides TTS start-up)")

    # Barge-in
    p.add_argument("--barge-words", type=int, default=2, help="words of new speech needed to interrupt")
    p.add_argument("--echo-ratio", type=float, default=0.7,
                   help="if >= this share of heard words were just spoken by Jarvis, treat as echo")
    return p.parse_args()


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def set_high_priority():
    try:
        import ctypes
        ABOVE_NORMAL = 0x00008000
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), ABOVE_NORMAL)
    except Exception:
        pass


def clean_for_tts(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"[*_#`~>|\[\]{}<>\\^]", "", text)
    text = re.sub(r"[^\w\s.,;:!?'\"%$&()+\-/@]", "", text)  # drops emojis / odd symbols
    text = re.sub(r"\s+", " ", text).strip()
    return text if re.search(r"\w", text) else ""


def words_of(text: str):
    return re.findall(r"[a-z0-9']+", text.lower())


class Upsample2x:
    """Stateful 24k->48k linear interpolation. Carries one sample across chunks => no clicks."""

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
        self.resp = None
        self.done = False
        self.t_endpoint = t_endpoint
        self.t_request = None
        self.t_token = None
        self.t_clause = None
        self.t_tts_start = None
        self.t_tts_chunk = None
        self.t_play = None
        self.first_clause_text = ""
        self.ack_used = False
        self.reply = ""


# --------------------------------------------------------------------------- #
# Clause chunker: flush early, don't wait for a full sentence
# --------------------------------------------------------------------------- #
class ClauseChunker:
    PUNCT = ",;:!?.\u2014\u2013"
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
        # 1) punctuation followed by whitespace (so "3.5" / "e.g." mid-token don't split)
        for m in re.finditer(r"[,;:!?.\u2014\u2013](?=\s)", buf):
            end = m.end()
            wc = len(buf[:end].split())
            need = (1 if first else 3) if m.group() in self.ENDERS else min_w
            if wc >= need:
                return end
        # 2) too many words without punctuation: cut at a completed word boundary
        for i, m in enumerate(re.finditer(r"\S+\s", buf), 1):
            if i >= max_w:
                return m.end()
        return None


# --------------------------------------------------------------------------- #
# Playback: always-open output stream, ring buffer, anti-crack fades, generation guard
# --------------------------------------------------------------------------- #
class Playback:
    FADE = 96

    def __init__(self, device, rate, first_prebuffer_s, rebuffer_s):
        self.rate = rate
        self.q = deque()
        self.buffered = 0
        self.lock = threading.Lock()
        self.need = int(first_prebuffer_s * rate)
        self.first_need = self.need
        self.rebuffer_need = int(rebuffer_s * rate)
        self.armed = True            # waiting for enough audio before (re)starting
        self.expecting = False       # more audio may still arrive for the current turn
        self.turn_id = 0
        self.turn = None
        self.fade_in = False
        self.last_active = False
        self.underruns = 0

        last_err = None
        for ch in (1, 2):
            try:
                self.stream = sd.OutputStream(
                    device=device, samplerate=rate, channels=ch, dtype="float32",
                    blocksize=960, latency="low", callback=self._callback)
                self.channels = ch
                break
            except sd.PortAudioError as e:
                last_err = e
        else:
            raise last_err
        self.stream.start()

    # ---- called from other threads ------------------------------------------------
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
                return False  # stale audio from a cancelled turn: dropped, never leaks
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

    # ---- internals ---------------------------------------------------------------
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
                    # ran dry: fade the tail so there is no click, then re-arm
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
# TTS: Kyutai Pocket TTS adapter  (only these two methods touch the pocket_tts API)
# --------------------------------------------------------------------------- #
class PocketTTS:
    def __init__(self, voice: str):
        import torch
        torch.set_num_threads(1)
        from pocket_tts import TTSModel

        self.torch = torch
        self.model = TTSModel.load_model()
        self.sample_rate = int(getattr(self.model, "sample_rate", 24000))
        self.state = self.model.get_state_for_audio_prompt(voice)

    def stream(self, text: str):
        """Yield float32 mono numpy chunks at self.sample_rate."""
        if hasattr(self.model, "generate_audio_stream"):
            it = self.model.generate_audio_stream(self.state, text)
        else:
            it = [self.model.generate_audio(self.state, text)]
        for chunk in it:
            if hasattr(chunk, "detach"):
                chunk = chunk.detach().cpu().numpy()
            yield np.asarray(chunk, dtype=np.float32).reshape(-1)


# --------------------------------------------------------------------------- #
# STT: Sherpa-ONNX streaming zipformer
# --------------------------------------------------------------------------- #
def build_recognizer(model_dir: str, threads: int, endpoint_silence: float):
    import sherpa_onnx

    d = Path(model_dir)
    if not d.is_dir():
        sys.exit(f"STT model folder not found: {d}")

    def pick(pattern, prefer_int8=True, exclude_int8=False):
        files = sorted(d.glob(pattern))
        if exclude_int8:
            non = [f for f in files if "int8" not in f.name]
            files = non or files
        elif prefer_int8:
            i8 = [f for f in files if "int8" in f.name]
            files = i8 or files
        if not files:
            sys.exit(f"Missing {pattern} in {d}")
        return str(files[0])

    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(d / "tokens.txt"),
        encoder=pick("encoder*.onnx", prefer_int8=True),
        decoder=pick("decoder*.onnx", exclude_int8=True),
        joiner=pick("joiner*.onnx", prefer_int8=True),
        num_threads=threads,
        sample_rate=16000,
        feature_dim=80,
        decoding_method="greedy_search",
        provider="cpu",
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=2.4,
        rule2_min_trailing_silence=endpoint_silence,
        rule3_min_utterance_length=20.0,
    )


def result_text(rec, stream) -> str:
    r = rec.get_result(stream)
    text = r if isinstance(r, str) else getattr(r, "text", "")
    return text.strip().lower()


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
        self.mic_q: queue.Queue = queue.Queue(maxsize=200)
        self.tts_q: queue.Queue = queue.Queue()
        self.acks = []

        print("[init] loading Pocket TTS ...")
        self.tts = PocketTTS(a.voice)
        self.up = Upsample2x()
        print("[init] loading Sherpa-ONNX ...")
        self.rec = build_recognizer(a.stt_dir, a.stt_threads, a.endpoint_silence)
        self.http = httpx.Client(
            base_url=a.ollama_url,
            timeout=httpx.Timeout(connect=2.0, read=60.0, write=5.0, pool=2.0),
            limits=httpx.Limits(max_connections=2, max_keepalive_connections=1, keepalive_expiry=3600),
            trust_env=False,
        )
        self.play = Playback(a.out_device, a.out_rate, a.first_prebuffer, a.rebuffer)

    # ---- warm-up ----------------------------------------------------------------
    def warmup(self):
        print("[init] warming TTS ...")
        for _ in self.tts.stream("Hello there, I am ready."):
            pass
        if self.a.ack:
            up = Upsample2x()
            for ph in ACK_PHRASES:
                audio = [up(c) for c in self.tts.stream(ph)]
                up.reset()
                self.acks.append(np.concatenate(audio))
        print(f"[init] warming Ollama model {self.a.model} ...")
        try:
            self._chat_payload_warm()
        except Exception as e:
            print(f"[warn] Ollama warm-up failed ({e}). Is `ollama serve` running and the model pulled?")

    def _payload(self, user_text, stream=True, num_predict=None):
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
        for u, asst in self.history:
            msgs.append({"role": "user", "content": u})
            msgs.append({"role": "assistant", "content": asst})
        msgs.append({"role": "user", "content": user_text})
        return {
            "model": self.a.model,
            "messages": msgs,
            "stream": stream,
            "think": False,          # gemma4 / qwen3 think by default: that alone costs seconds
            "keep_alive": "60m",
            "options": {
                "num_ctx": self.a.num_ctx,
                "num_predict": num_predict or self.a.max_tokens,
                "num_thread": self.a.ollama_threads,
                "temperature": self.a.temperature,
                "top_k": 40,
            },
        }

    def _chat_payload_warm(self):
        r = self.http.post("/api/chat", json=self._payload("Hi.", stream=False, num_predict=2))
        r.raise_for_status()

    # ---- audio in -----------------------------------------------------------------
    def open_mic(self):
        def cb(indata, frames, t, status):
            try:
                self.mic_q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        for rate in (16000, None):
            try:
                dev = sd.query_devices(self.a.in_device)
                sr = rate or int(dev["default_samplerate"])
                self.mic = sd.InputStream(device=self.a.in_device, channels=1, samplerate=sr,
                                          dtype="float32", blocksize=int(sr * 0.04), callback=cb)
                self.mic_rate = sr
                self.mic.start()
                return
            except sd.PortAudioError as e:
                err = e
        raise err

    # ---- STT / endpointing / barge-in loop -----------------------------------------
    def stt_loop(self):
        rec = self.rec
        stream = rec.create_stream()
        last_text = ""
        was_active = False
        while self.running:
            try:
                block = self.mic_q.get(timeout=0.2)
            except queue.Empty:
                continue

            active = self._busy()
            if was_active and not active:
                was_active = False
                if self.was_interrupted:
                    # you cut in: keep the words already decoded, they are your next turn
                    self.was_interrupted = False
                else:
                    # Jarvis finished on his own: drop his echo tail from the recognizer
                    rec.reset(stream)
                    last_text = ""
                    self.swallow = False
                    self._drain_mic()
                    continue
            was_active = active

            if self.mic_rate != 16000:
                n_out = max(1, int(round(block.size * 16000 / self.mic_rate)))
                block = np.interp(np.linspace(0, block.size - 1, n_out), np.arange(block.size), block).astype(np.float32)
            peak = float(np.max(np.abs(block))) if block.size else 0.0
            if peak > 1e-4:
                block = np.clip(block * min(12.0, 0.25 / peak), -1.0, 1.0)
            stream.accept_waveform(16000, np.clip(block * 0.25, -1.0, 1.0))
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            text = result_text(rec, stream)
            endpoint = rec.is_endpoint(stream)
            t_now = now()

            if active and text and text != last_text:
                ws = words_of(text)
                if text.startswith("stop"):
                    self._interrupt("stop")
                    self.swallow = True
                elif len(ws) >= self.a.barge_words and not self._is_echo(ws):
                    self._interrupt("barge-in")
            if text and text != last_text:
                print(f"\r[hearing] {text[:70]:<70}", end="", flush=True)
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
                if self._busy() and self._is_echo(words_of(final)):
                    continue
                final = self._strip_echo_prefix(final)
                if not final:
                    continue
                if final.startswith("stop"):
                    self._interrupt("stop")
                    continue
                self.start_turn(final, t_now)

    def _drain_mic(self):
        try:
            while True:
                self.mic_q.get_nowait()
        except queue.Empty:
            pass

    def _busy(self) -> bool:
        t = self.turn
        return self.play.is_active() or (t is not None and not t.done)

    def _is_echo(self, ws) -> bool:
        if not ws or not self.spoken_words:
            return False
        hit = sum(1 for w in ws if w in self.spoken_words)
        return hit / len(ws) >= self.a.echo_ratio

    def _strip_echo_prefix(self, text: str) -> str:
        ws = text.split()
        i = 0
        while i < len(ws) - 1 and words_of(ws[i]) and words_of(ws[i])[0] in self.spoken_words and self._busy_recent():
            i += 1
        return " ".join(ws[i:])

    def _busy_recent(self) -> bool:
        return self.turn is not None and self.turn.cancel.is_set()

    # ---- interrupt: cancel LLM stream + TTS + playback + pending clauses ---------------
    def _interrupt(self, why: str):
        with self.turn_lock:
            self.was_interrupted = why != "shutdown"
            t = self.turn
            if t is not None and not t.cancel.is_set():
                t.cancel.set()
                if t.resp is not None:
                    try:
                        t.resp.close()          # aborts the Ollama HTTP stream mid-prompt-eval too
                    except Exception:
                        pass
            self._clear_tts_queue()             # pending_lines: nothing old leaks into the next turn
            self.play.cancel()
            if t is not None and not t.done:
                print(f"[interrupt] {why}")

    def _clear_tts_queue(self):
        try:
            while True:
                self.tts_q.get_nowait()
        except queue.Empty:
            pass

    # ---- one conversational turn -------------------------------------------------------
    def start_turn(self, text: str, t_endpoint: float):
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
            self.turn = turn
            self.spoken_words = set()
            self.play.begin_turn(turn)
        print(f'\n[turn {turn.id}] heard: "{text}"')
        if self.a.ack and self.acks:
            ack = random.choice(self.acks)
            if self.play.push(turn.id, ack):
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
        chunker = ClauseChunker(a.first_min_words, a.first_max_words, a.next_min_words, a.next_max_words)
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
                    tok = obj.get("message", {}).get("content", "")
                    if tok:
                        if turn.t_token is None:
                            turn.t_token = now()
                        reply.append(tok)
                        for clause in chunker.feed(tok):
                            self._emit(turn, clause)
                    if obj.get("done"):
                        break
            if not turn.cancel.is_set():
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

    # ---- TTS worker ---------------------------------------------------------------------
    def tts_loop(self):
        import torch
        torch.set_num_threads(1)           # OpenMP setting is per-thread: set it in THIS thread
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
                self._report(turn)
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
                    self.play.push(turn.id, self.up(chunk))
            except Exception as e:
                print(f"[tts error] {type(e).__name__}: {e}")

    def _report(self, turn: Turn):
        # wait briefly for playback to have started so t_play is filled in
        for _ in range(100):
            if turn.t_play is not None or turn.cancel.is_set():
                break
            time.sleep(0.01)

        def ms(x, y):
            return f"{(x - y) * 1000:6.0f} ms" if x is not None and y is not None else "   n/a   "

        print(f"  endpoint silence      {self.a.endpoint_silence * 1000:6.0f} ms (config)")
        print(f"  LLM first token       {ms(turn.t_token, turn.t_request)}")
        print(f"  first clause ready    {ms(turn.t_clause, turn.t_endpoint)}   \"{turn.first_clause_text}\"")
        print(f"  TTS first chunk       {ms(turn.t_tts_chunk, turn.t_tts_start)}")
        if turn.t_play is not None:
            since_ep = turn.t_play - turn.t_endpoint
            tag = " (ack)" if turn.ack_used else ""
            print(f"  first playback        {since_ep * 1000:6.0f} ms after endpoint{tag}"
                  f"  ~ {since_ep * 1000 + self.a.endpoint_silence * 1000:.0f} ms after you stopped talking")
        print(f"  underruns so far      {self.play.underruns}")
        print(f"  reply: {turn.reply}")

    # ---- run -------------------------------------------------------------------------------
    def run(self):
        threading.Thread(target=self.tts_loop, daemon=True).start()
        self.warmup()
        self.open_mic()
        threading.Thread(target=self.stt_loop, daemon=True).start()
        print("\n[ready] Speak. Say 'stop' to interrupt. Ctrl+C to quit.\n")
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.running = False
            self._interrupt("shutdown")
            try:
                self.mic.stop()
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
