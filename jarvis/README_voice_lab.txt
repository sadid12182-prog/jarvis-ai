JARVIS LOCAL VOICE LAB - STARTER

This package adds one experimental file:
experiments/voice_lab/runners/local_voice_chat.py

It does not modify src/jarvis, scripts/, pyproject.toml, or production configuration.

Install the one new STT dependency from the project root:
    uv pip install faster-whisper

Run from the project root:
    python .\experiments\voice_lab\runners\local_voice_chat.py

Controls:
- Press Enter to start recording.
- Speak, then press Enter again to stop.
- JARVIS transcribes locally, sends text to Ollama on localhost, then speaks using Pocket TTS.
- Say "quit" or "exit" to stop.
- Say "clear history" to reset the conversation.

Defaults:
- Ollama model: gemma4:e2b
- Faster-Whisper model: base.en (CPU int8)
- Pocket TTS voice prompt: models/local_tts/pocket_tts/michael.wav

Optional environment overrides:
    $env:JARVIS_LAB_MODEL = 'qwen3.5:4b'
    $env:JARVIS_LAB_STT_MODEL = 'small.en'
    $env:JARVIS_LAB_VOICE = 'models\local_tts\pocket_tts\michael_18m.wav'

The first run may download Faster-Whisper and Pocket TTS model weights once. Audio inference then runs locally. The script records microphone WAVs and responses in experiments/voice_lab/audio and latency rows in experiments/voice_lab/results/local_sessions.csv.
