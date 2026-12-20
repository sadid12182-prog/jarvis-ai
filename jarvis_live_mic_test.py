import asyncio
import json
import re
import time
import httpx
import numpy as np
import sounddevice as sd
import torch
from pocket_tts import TTSModel
from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

torch.set_num_threads(2)

OLLAMA_URL = "http://localhost:11434/api/chat"
SAMPLE_RATE = 16000
BLOCK_SIZE = 512
SILENCE_THRESHOLD = 0.015  # Adjust if mic is too sensitive or quiet
SILENCE_DURATION = 0.75    # Seconds of silence before sending speech
PUNCT_RE = re.compile(r"([.!?,;:])")

class LiveVoiceBenchmark:
    def __init__(self):
        print("[1/3] Loading Moonshine Base STT (Microphone Ears)...")
        self.stt = MoonshineOnnxModel(model_name="moonshine/base")
        self.tokenizer = load_tokenizer()

        print("[2/3] Loading Pocket TTS ('michael')...")
        self.tts = TTSModel.load_model()
        self.voice_state = self.tts.get_state_for_audio_prompt("michael")
        self.tts_sr = self.tts.sample_rate
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0))

    def record_until_silence(self) -> tuple[np.ndarray, float]:
        """Listens to mic until you speak and then pause."""
        print("\n[MIC] Listening... Speak now (or say 'switch' / 'quit')...")
        frames = []
        started = False
        silence_blocks = 0
        max_silence_blocks = int(SILENCE_DURATION * SAMPLE_RATE / BLOCK_SIZE)
        speech_end_time = 0.0

        with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=BLOCK_SIZE) as stream:
            while True:
                data, _ = stream.read(BLOCK_SIZE)
                mono = data[:, 0]
                rms = float(np.sqrt(np.mean(mono ** 2)))

                if rms > SILENCE_THRESHOLD:
                    if not started:
                        print("[MIC] Voice detected...")
                        started = True
                    frames.append(mono.copy())
                    silence_blocks = 0
                elif started:
                    frames.append(mono.copy())
                    silence_blocks += 1
                    if silence_blocks >= max_silence_blocks:
                        speech_end_time = time.perf_counter()
                        break

        audio = np.concatenate(frames) if frames else np.array([], dtype=np.float32)
        return audio, speech_end_time

    def transcribe(self, audio: np.ndarray) -> str:
        if len(audio) < SAMPLE_RATE * 0.3:
            return ""
        tokens = self.stt.generate(audio[np.newaxis, :])
        return self.tokenizer.decode_batch(tokens)[0].strip()

    def _synthesize(self, text: str) -> np.ndarray:
        chunks = []
        for chunk in self.tts.generate_audio_stream(self.voice_state, text):
            chunks.append(chunk.numpy().squeeze())
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

    async def run_turn(self, model_name: str, user_text: str, t_speech_end: float, stt_ms: float):
        text_queue: asyncio.Queue[str | None] = asyncio.Queue()
        audio_queue: asyncio.Queue[tuple[np.ndarray, float] | None] = asyncio.Queue()

        metrics = {
            "llm_first_ms": None,
            "llm_total_ms": None,
            "tts_first_ms": None,
            "voice_out_ms": None,
            "total_turn_ms": None,
        }

        async def tts_worker():
            loop = asyncio.get_running_loop()
            first = True
            while True:
                phrase = await text_queue.get()
                if phrase is None:
                    await audio_queue.put(None)
                    break
                t_tts0 = time.perf_counter()
                audio = await loop.run_in_executor(None, self._synthesize, phrase)
                tts_dur = (time.perf_counter() - t_tts0) * 1000
                if first:
                    metrics["tts_first_ms"] = tts_dur
                    first = False
                await audio_queue.put((audio, time.perf_counter()))

        async def audio_player():
            loop = asyncio.get_running_loop()
            first = True
            while True:
                item = await audio_queue.get()
                if item is None:
                    break
                audio, _ = item
                if len(audio) > 0:
                    if first:
                        metrics["voice_out_ms"] = (time.perf_counter() - t_speech_end) * 1000
                        first = False
                    await loop.run_in_executor(None, lambda a=audio: (sd.play(a, self.tts_sr), sd.wait()))

        tts_task = asyncio.create_task(tts_worker())
        player_task = asyncio.create_task(audio_player())

        t_llm0 = time.perf_counter()
        payload = {
            "model": model_name,
            "messages": [{"role": "user", "content": user_text}],
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {"num_ctx": 384, "num_predict": 55, "num_thread": 3},
        }

        buf = ""
        opener_sent = False
        full_text = []

        async with self.client.stream("POST", OLLAMA_URL, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                tok = data.get("message", {}).get("content", "")
                if tok:
                    full_text.append(tok)
                    words = buf.strip().split()
                    if not opener_sent and (PUNCT_RE.search(buf) or (len(words) >= 3 and tok.startswith(" "))):
                        phrase = buf.strip()
                        metrics["llm_first_ms"] = (time.perf_counter() - t_llm0) * 1000
                        await text_queue.put(phrase)
                        buf = tok if not PUNCT_RE.search(phrase) else ""
                        opener_sent = True
                        continue

                    buf += tok
                    words = buf.strip().split()
                    if opener_sent and len(words) >= 4 and (PUNCT_RE.search(buf) or len(words) >= 7):
                        await text_queue.put(buf.strip())
                        buf = ""

                if data.get("done"):
                    break

        if buf.strip():
            if metrics["llm_first_ms"] is None:
                metrics["llm_first_ms"] = (time.perf_counter() - t_llm0) * 1000
            await text_queue.put(buf.strip())

        metrics["llm_total_ms"] = (time.perf_counter() - t_llm0) * 1000
        await text_queue.put(None)
        await asyncio.gather(tts_task, player_task)
        metrics["total_turn_ms"] = (time.perf_counter() - t_speech_end) * 1000

        print(f"[JARVIS ({model_name})]: {''.join(full_text).strip()}")
        print("=" * 64)
        print(f"  1. STT (Ears):            {stt_ms:.0f} ms")
        print(f"  2. HTTP + LLM First Word: {metrics['llm_first_ms']:.0f} ms")
        print(f"  3. TTS First Chunk:       {metrics['tts_first_ms']:.0f} ms")
        print(f"  --> MOUTH-TO-EAR VOICE:   {metrics['voice_out_ms']:.0f} ms  <-- (Time until you hear JARVIS)")
        print(f"  4. LLM Full Generation:   {metrics['llm_total_ms']:.0f} ms")
        print(f"  5. Total Turn Complete:   {metrics['total_turn_ms']:.0f} ms")
        print("=" * 64)

async def main():
    bench = LiveVoiceBenchmark()
    models = ["jarvis-reflex", "qwen-jarvis"]
    idx = 0

    print(f"[3/3] Warming active model: {models[idx]}...")
    await bench.client.post(OLLAMA_URL, json={"model": models[idx], "messages": [{"role": "user", "content": "hi"}], "think": False, "stream": False})

    print(f"\nLIVE BENCHMARK READY! Active Model: [{models[idx]}]")
    print("Say 'switch model' to swap between Gemma (jarvis-reflex) and Qwen (qwen-jarvis), or 'quit' to exit.")

    while True:
        audio, t_end = bench.record_until_silence()
        t_stt0 = time.perf_counter()
        text = bench.transcribe(audio)
        stt_ms = (time.perf_counter() - t_stt0) * 1000

        if not text:
            continue

        print(f"\n[YOU]: {text}")
        low = text.lower()
        if "quit" in low or "exit" in low:
            break
        if "switch" in low:
            idx = 1 - idx
            print(f"\n[SWITCHING] Loading & warming {models[idx]} in RAM...")
            await bench.client.post(OLLAMA_URL, json={"model": models[idx], "messages": [{"role": "user", "content": "hi"}], "think": False, "stream": False})
            print(f"[ACTIVE MODEL]: {models[idx]}")
            continue

        await bench.run_turn(models[idx], text, t_end, stt_ms)

if __name__ == "__main__":
    asyncio.run(main())
