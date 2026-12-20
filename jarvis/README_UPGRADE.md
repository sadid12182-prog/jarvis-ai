# JARVIS live voice upgrade

This upgrade replaces the manual half-duplex microphone loop with LiveKit `AgentSession`.
It uses the local console session without requiring explicit room dispatch, and is designed for live, interruptible conversation rather than a listen-wait-speak loop.

## What changes

- Microphone processing stays active while JARVIS speaks.
- Local Silero VAD detects speech during playback; LiveKit can stop the current response when you speak over it.
- Deepgram Flux handles speech transcription and turn-finalization.
- Cartesia Sonic 3.6 generates streamed speech.
- Gemma 4 E2B remains the only reasoning model and runs locally through Ollama.
- The LiveKit OpenAI-compatible adapter points at `http://localhost:11434/v1`; the model request is sent to your local Ollama server, not OpenAI.
- `reasoning_effort="none"` disables Gemma's extra thinking for the spoken response path.

## Apply

1. Extract the ZIP contents directly into the JARVIS project root (the folder containing `pyproject.toml` and `src/jarvis`).
2. Open PowerShell in that project root and run:

   ```powershell
   uv run python .\apply_jarvis_voice_upgrade.py
   ```

3. Add your own provider keys to `.env.local` (do not paste them into chat):

   ```dotenv
   DEEPGRAM_API_KEY=your_deepgram_key
   CARTESIA_API_KEY=your_cartesia_key
   ```

4. Start JARVIS with the same command as before:

   ```powershell
   uv run python -m jarvis.main
   ```

The installer creates a timestamped backup under `jarvis_voice_backups/`. It does not modify `.env.local`, `src/jarvis_terminal.py`, or `archive/`.

## Audio devices

List local devices:

```powershell
uv run python -m jarvis.main console --list-devices
```

Select devices by ID or name:

```powershell
uv run python -m jarvis.main console --input-device "Microphone Array" --output-device "Speakers"
```

Existing `JARVIS_MIC_DEVICE_ID` and `JARVIS_SPEAKER_DEVICE_ID` values are passed through as console defaults.

## Important notes

- This direct-provider setup needs `DEEPGRAM_API_KEY` and `CARTESIA_API_KEY`. Existing LiveKit credentials can remain in `.env.local`, but this local console path does not require them.
- The OpenAI-named LiveKit plugin is only the protocol adapter to Ollama at `localhost`; it does not send JARVIS prompts to OpenAI.
- Use headphones or a headset where possible. Otherwise, the laptop microphone may hear JARVIS through its speakers and interpret the playback as your interruption.
- Zero latency is not physically achievable. This architecture removes the app's half-duplex restriction and overlaps parts of STT, LLM and TTS processing to reduce perceived delay.
- Validation before handoff: the Python files compile and 9 lightweight logic tests pass with LiveKit imports stubbed. This does not test live provider connectivity, Windows audio, or real barge-in; those must be checked on your laptop.
