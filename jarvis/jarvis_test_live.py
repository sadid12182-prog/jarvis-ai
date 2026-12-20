import asyncio
import json
import re
import time
import httpx
import numpy as np
import sounddevice as sd
from pocket_tts import TTSModel

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen-jarvis"
SPLIT_RE = re.compile(r"([.!?,;:])")

class FastJarvisVoice:
    def __init__(self):
        print("[1/3] Loading Pocket TTS & voice 'michael'...")
        self.tts = TTSModel.load_model()
        self.voice_state = self.tts.get_state_for_audio_prompt("michael")
        self.sample_rate = self.tts.sample_rate

        print("[2/3] Pre-caching 0.1s instant cue in RAM...")
        self.ack_audio = self._synthesize("On it.")

        self.audio_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue()
        self.client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0))

    def _synthesize(self, text: str) -> np.ndarray:
        chunks = []
        for chunk in self.tts.generate_audio_stream(self.voice_state, text):
            chunks.append(chunk.numpy().squeeze())
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.float32)

    async def _audio_player(self):
        """Plays audio chunks continuously as soon as they arrive."""
        loop = asyncio.get_running_loop()
        while True:
            audio = await self.audio_queue.get()
            if audio is None:
                break
            if len(audio) > 0:
                await loop.run_in_executor(None, lambda a=audio: (sd.play(a, self.sample_rate), sd.wait()))

    async def _tts_worker(self, text_queue: asyncio.Queue[str | None]):
        """Converts 2-word Qwen phrases into audio immediately."""
        loop = asyncio.get_running_loop()
        while True:
            phrase = await text_queue.get()
            if phrase is None:
                await self.audio_queue.put(None)
                break
            audio = await loop.run_in_executor(None, self._synthesize, phrase)
            await self.audio_queue.put(audio)

    async def speak_turn(self, user_text: str):
        t0 = time.perf_counter()
        text_queue: asyncio.Queue[str | None] = asyncio.Queue()

        player_task = asyncio.create_task(self._audio_player())
        tts_task = asyncio.create_task(self._tts_worker(text_queue))

        # STEP A: Play instant 0.1s acknowledgment from RAM (zero AI delay)
        await self.audio_queue.put(self.ack_audio)
        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Instant cue playing ('On it.')")

        # STEP B: Stream Qwen tokens and push the first 2 words ASAP
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": user_text}],
            "stream": True,
            "think": False,
            "keep_alive": -1,
            "options": {"num_ctx": 256, "num_predict": 35, "num_thread": 3},
        }

        buf = ""
        first_sent = False

        async with self.client.stream("POST", OLLAMA_URL, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                data = json.loads(line)
                tok = data.get("message", {}).get("content", "")
                if tok:
                    buf += tok
                    words = buf.strip().split()

                    # Trigger TTS as soon as 2 words are ready (or punctuation hits)
                    if not first_sent and (len(words) >= 2 and tok.endswith(" ") or SPLIT_RE.search(buf)):
                        phrase = buf.strip()
                        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] First Qwen phrase -> '{phrase}'")
                        await text_queue.put(phrase)
                        buf = ""
                        first_sent = True
                    elif first_sent and len(words) >= 4 and SPLIT_RE.search(buf):
                        phrase = buf.strip()
                        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Next Qwen phrase  -> '{phrase}'")
                        await text_queue.put(phrase)
                        buf = ""

                if data.get("done"):
                    break

        if buf.strip():
            print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Final Qwen phrase -> '{buf.strip()}'")
            await text_queue.put(buf.strip())

        await text_queue.put(None)
        await asyncio.gather(tts_task, player_task)
        print(f"  [{(time.perf_counter()-t0)*1000:.0f} ms] Turn complete.\n")

async def main():
    jarvis = FastJarvisVoice()
    print("[3/3] Warming qwen-jarvis in RAM...")
    await jarvis.client.post(OLLAMA_URL, json={"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "think": False, "stream": False})

    print("\nReady! Type a message to hear real-time streaming (type 'quit' to exit):\n")
    while True:
        user_msg = input("YOU > ").strip()
        if user_msg.lower() in ("quit", "exit"):
            break
        if user_msg:
            await jarvis.speak_turn(user_msg)

if __name__ == "__main__":
    asyncio.run(main())
