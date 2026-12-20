# JARVIS Voice Lab

Independent experimental workspace for local and cloud voice pipelines.

## Current objective
Build and compare fully local voice pipelines without changing production JARVIS.

## Components
- STT: interchangeable speech recognition engines
- LLM: local Ollama models
- TTS: interchangeable local speech engines
- Runners: experimental conversation pipelines
- Audio: recorded test samples
- Results: latency and quality benchmarks

## Isolation rules
- Do not modify src/jarvis production files.
- Do not overwrite existing scripts in scripts/.
- Do not change production API credentials or configuration.
- Keep experimental results inside this workspace.
