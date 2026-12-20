"""Top-level JARVIS voice-mode controller."""
from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load project settings before selecting an engine. Existing process variables
# take precedence over values in .env.local.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env.local", override=False)


def _run_local() -> None:
    from jarvis.local_voice import main as run_local_voice

    run_local_voice()


def _run_cloud() -> None:
    from livekit.agents import cli

    from jarvis.cloud_voice import server
    from jarvis.config import MIC_DEVICE_ID, SPEAKER_DEVICE_ID

    # Keep the existing default console workflow for cloud speech providers.
    if len(sys.argv) == 1:
        sys.argv.append("console")

    if "console" in sys.argv[1:]:
        if MIC_DEVICE_ID and "--input-device" not in sys.argv:
            sys.argv.extend(["--input-device", MIC_DEVICE_ID])
        if SPEAKER_DEVICE_ID and "--output-device" not in sys.argv:
            sys.argv.extend(["--output-device", SPEAKER_DEVICE_ID])

    cli.run_app(server)


def main() -> None:
    """Start the selected voice engine; local Duplex is the safe default."""
    mode = os.getenv("JARVIS_VOICE_MODE", "local").strip().lower()

    if mode in {"local", "duplex"}:
        _run_local()
    elif mode in {"cloud", "livekit"}:
        _run_cloud()
    else:
        raise ValueError(
            "Invalid JARVIS_VOICE_MODE. Use 'local' or 'cloud'. "
            f"Received: {mode!r}"
        )


if __name__ == "__main__":
    main()