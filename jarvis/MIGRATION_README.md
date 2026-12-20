# JARVIS Modular V1 — migration package

This package migrates the existing 758-line `src/jarvis_terminal.py` into a real modular package.

## What is included

- `src/jarvis/main.py`: application entry point (`python -m jarvis.main`).
- `src/jarvis/agent.py`: assistant lifecycle and conversation orchestration.
- `src/jarvis/voice.py`: microphone device selection, speaker device selection, LiveKit STT/TTS, and streaming audio playback.
- `src/jarvis/config.py`: environment loading and central configuration.
- `src/jarvis/brain/ollama.py`: native Ollama streaming and warm-up.
- `src/jarvis/brain/personality.py`: JARVIS system prompt and quick small-talk.
- `src/jarvis/brain/memory.py`: bounded conversation history.
- `src/jarvis/vision` and `src/jarvis/tools`: explicit future placeholders, not implemented features.

## Safety

- The existing `src/jarvis_terminal.py` is not overwritten or deleted.
- The installer backs up the current `src/jarvis` package, `pyproject.toml`, and `uv.lock` into a timestamped folder under `archive/`.
- Existing tests are not deleted; two new small unit-test files are added.
- No `.env.local` file or API secret is included.

## Install

1. Extract this ZIP into the project root (the folder containing `pyproject.toml`).
2. In PowerShell, from that project root, run:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass -Force; .\install_jarvis_migration.ps1
   ```

3. Install/update dependencies and lock file:

   ```powershell
   uv sync
   ```

4. Run unit tests:

   ```powershell
   uv run pytest
   ```

5. Start the modular version:

   ```powershell
   uv run python -m jarvis.main
   ```

6. The old version remains available for rollback:

   ```powershell
   uv run python .\src\jarvis_terminal.py
   ```

## Current limitations carried forward intentionally

This is the first safe code migration, not the full real-time voice redesign. It preserves the existing turn-based conversation model. It does not yet implement barge-in interruption, full-duplex listening, echo cancellation, camera perception, screen understanding, or desktop automation. Those should be added and tested after this modular baseline runs.

The voice subsystem now selects an output device explicitly. Set `JARVIS_SPEAKER_DEVICE_ID` in `.env.local` if the Windows default output is not the desired device. Existing `JARVIS_MIC_DEVICE_ID` remains supported.
