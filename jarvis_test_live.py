import asyncio
import json
import re
import time
import httpx
import numpy as np
import sounddevice as sd
import torch
from pocket_tts import TTSModel

# 2 threads gives Pocket TTS ~0.5s synthesis without starving Ollama
torch.set_num_threads(2)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen-jarvis"
PUNCT_RE = re.compile(r"([.!?,;:])")

class NaturalVoiceJarvis:
    def __init__(self):
        print("[1/2] Loading Pocket TTS ('michael')...")
        self.tts = TTSModel.load_model()
        self.voice_state = self.tts.get_state_for_audio_prompt("michael")
        self.sample_rate = self.tts.sample_rate
        self.audio_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0))

    def _synthesize(self, text: str) -> np.ndarray:
        chunks = []
        for chunk in self.tts.generate_audio_stream(self.voice_state, text):
            chunks.append(chunk.numpy().squeeze())
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

    async def _audio_player(self):
        loop = asyncio.get_running_loop()
        while True:
            audio = await self.audio_queue.get()
            if audio is None:
                break
            if len(audio) > 0:
                await loop.run_in_executor(None, lambda a=audio: (sd.play(a, self.sample_rate), sd.wait()))

    async def _tts_worker(self, text_queue: asyncio.Queue[str | None]):
        loop = asyncio.get_running_loop()
        t_start = time.perf_counter()
        first_audio = True
        while True:
            phrase = await text_queue.get()
            if phrase is None:
                await self.audio_queue.put(None)
                break
            audio = await loop.run_in_executor(None, self._synthesize, phrase)
            if first_audio:
                print(f"  [{(time.perf_counter()-t_start)*1000:.0f} ms] FIRST VOICE OUT -> '{phrase}'")
                first_audio = False
            await self.audio_queue.put(audio)

    async def speak_turn(self, user_text: str):
        t0 = time.perf_counter()
        text_queue: asyncio.Queue[str | None] = asyncio.Queue()

        player_task = asyncio.create_task(self._audio_player())
        tts_task = asyncio.create_task(self._tts_worker(text_queue))

        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": user_text}],
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {"num_ctx": 384, "num_predict": 55, "num_thread": 3},
        }

        buf = ""
        opener_sent = False

        async with self.client.stream("POST", OLLAMA_URL, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                tok = data.get("message", {}).get("content", "")
                if tok:
                    words = buf.strip().split()

                    # HARD CEILING: Fire on punctuation OR as soon as 3 words are complete
                    if not opener_sent and (PUNCT_RE.search(buf) or (len(words) >= 3 and tok.startswith(" "))):
                        phrase = buf.strip()
                        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Opener -> '{phrase}'")
                        await text_queue.put(phrase)
                        buf = tok if not PUNCT_RE.search(phrase) else ""
                        opener_sent = True
                        continue

                    buf += tok
                    words = buf.strip().split()

                    if opener_sent and len(words) >= 4 and (PUNCT_RE.search(buf) or len(words) >= 7):
                        phrase = buf.strip()
                        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Clause -> '{phrase}'")
                        await text_queue.put(phrase)
                        buf = ""

                if data.get("done"):
                    break

        if buf.strip():
            print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Final  -> '{buf.strip()}'")
            await text_queue.put(buf.strip())

        await text_queue.put(None)
        await asyncio.gather(tts_task, player_task)
        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Turn complete.\n")

async def main():
    jarvis = NaturalVoiceJarvis()
    print("[2/2] Warming qwen-jarvis in RAM...")
    await jarvis.client.post(OLLAMA_URL, json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "think": False, "stream": False})

    print("\nReady! Test 'tell whats llm in one line' now (type 'quit' to exit):\n")
    while True:
        user_msg = input("YOU > ").strip()
        if user_msg.lower() in ("quit", "exit"):
            break
        if user_msg:
            await jarvis.speak_turn(user_msg)

if __name__ == "__main__":
    asyncio.run(main())
