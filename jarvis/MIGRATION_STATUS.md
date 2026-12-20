# JARVIS Modular V1 - migration status

## Current safe entry point
`uv run python .\src\jarvis_terminal.py`

## New target structure
- `main.py`: future application entry point
- `agent.py`: conversation orchestration, turn management and interruptions
- `config.py`: shared configuration
- `voice.py`: microphone, speaker, STT, TTS and VAD in one place
- `brain/`: Ollama/Gemma, personality and memory
- `vision/`: future camera and screen understanding
- `tools/`: future computer, browser and system actions

## Important
The new modules are placeholders. No working implementation has been moved into them yet.
Keep running `src/jarvis_terminal.py` until migration and testing are complete.
Previous package files and older entrypoints are preserved in the dated `archive/pre_modular_v1_*` folder.
