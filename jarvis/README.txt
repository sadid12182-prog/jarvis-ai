JARVIS LOCAL VOICE PATCH

This patch adds local speech providers to the ACTIVE production application:
- Sherpa-ONNX streaming Zipformer (local STT)
- Pocket TTS 18M (local TTS, voice michael)
- Silero VAD (local speech/interruption detection)
- Ollama Gemma remains the local brain.

INSTALL
1. Download this ZIP.
2. Extract its contents into the Jarvis project root: the folder containing pyproject.toml.
   IMPORTANT: the ZIP has a payload folder; it does NOT overwrite production files just by extracting.
3. Open PowerShell in that project root and run:
       python .\install_local_voice.py
4. Start the actual application:
       uv run python -m jarvis.main console --input-device 6 --output-device 8

The installer validates the expected current source, syntax-checks staged code, then backs up
src/jarvis/agent.py and src/jarvis/voice.py before replacing them. It also backs up an
existing src/jarvis/local_voice.py if present.

It does not edit .env.local, delete models, or modify experiments/voice_lab.
It removes the active application's requirement for Deepgram and Cartesia speech credentials.

OPTIONAL ENVIRONMENT SETTINGS (put in .env.local; do not paste secrets into chat):
JARVIS_STT_THREADS=1
JARVIS_STT_ENDPOINT_SILENCE=0.85
JARVIS_TTS_THREADS=2
JARVIS_TTS_LANGUAGE=english_18m_2026-10
JARVIS_TTS_VOICE=michael
JARVIS_STT_MODEL_DIR=experiments/voice_lab/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17

FIRST TEST
Use headphones. Say: "Jarvis, can you hear me?" Then ask a complete question. While Jarvis is
speaking, interrupt with: "Stop. Tell me something different." Check that the first reply stops
and the new instruction is handled.

NOTES
- First startup may take longer while local models load or Pocket TTS assets download.
- Speech recognition and synthesis run locally once assets are present.
- The installed 20M Zipformer may still misrecognize some speech. Test in a quiet room first.
- Local VAD is used for interruption; adaptive cloud interruption is intentionally not enabled.
