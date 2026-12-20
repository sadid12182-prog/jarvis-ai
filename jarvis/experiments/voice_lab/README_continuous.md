# JARVIS Continuous Local Conversation

This is a separate experimental runner. It does not edit production files under `src/jarvis`.

## Pipeline

- Microphone: one full-duplex `sounddevice` stream at 48 kHz mono.
- Audio processing: local WebRTC Audio Processing Module with acoustic echo cancellation (AEC), noise suppression, high-pass filtering and automatic gain control (AGC).
- STT: Moonshine Voice English Small Streaming model, fed continuously from the processed microphone signal.
- Brain: local Ollama model (default `gemma4:e2b`), streaming `/api/chat`, `think: false`, model kept resident.
- TTS: Pocket TTS using the existing `models/local_tts/pocket_tts/michael.wav` voice prompt. TTS chunks are placed into a playback queue and played by the audio callback.
- Barge-in: changing partial transcripts can cancel the current Ollama response and Pocket TTS stream when recent microphone speech activity is detected.

## Install

Run from the project root, in the existing activated project environment:

```powershell
uv pip install -r .\experiments\voice_lab\requirements-continuous.txt
```

## Run

```powershell
python .\experiments\voice_lab\runners\local_conversation.py
```

The first run may download the Moonshine model. Pocket TTS may also download its base weights if they are not already cached. Ollama must be running locally and have the requested model installed.

## Controls

- Speak naturally. The microphone stays active; there is no Enter-to-record loop.
- Speak over JARVIS to attempt to interrupt him.
- Say `stop` to silence him.
- Say `clear history` to reset the conversation.
- Say `quit` or press Ctrl+C to exit.

## Optional

```powershell
python .\experiments\voice_lab\runners\local_conversation.py --list-devices
python .\experiments\voice_lab\runners\local_conversation.py --model qwen3.5:4b
python .\experiments\voice_lab\runners\local_conversation.py --no-aec
```

Use `--list-devices` to identify the input and output device IDs. Then use `--input-device ID --output-device ID` if the defaults are not correct.

## Measurements

Results are appended to `experiments/voice_lab/results/continuous_local_sessions.csv`. The runner records STT finalization latency, Ollama first-token time, first audible playback time, generation token rate, audio underflows, APM errors, and whether a turn was interrupted.

## Notes and limitations

- This is an experimental Python prototype, not a production voice stack. Python callbacks and Windows audio drivers introduce variability.
- Headphones are strongly recommended. AEC needs the exact speaker render reference, and real room acoustics / driver delay affect how well it suppresses echo.
- Noise suppression, AGC and AEC are local. There is no hosted STT or TTS call in this runner; the first model downloads require internet.
- The runner uses English transcription and the Moonshine Small Streaming model. Its published benchmark numbers are not a guarantee of personal accuracy.
- The code is syntax-checked, but it has not been executed on the user's specific Windows microphone and speaker hardware. Audio-device/API differences may require a small adjustment.
