from __future__ import annotations

import ast
import shutil
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT
SRC = PROJECT / "src" / "jarvis"
AGENT = SRC / "agent.py"
VOICE = SRC / "voice.py"
LOCAL_VOICE = SRC / "local_voice.py"
PAYLOAD_VOICE = ROOT / "payload" / "src" / "jarvis" / "voice.py"
PAYLOAD_LOCAL_VOICE = ROOT / "payload" / "src" / "jarvis" / "local_voice.py"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"Expected exactly one {label} block; found {count}. No production files changed.")
    return text.replace(old, new, 1)


def main() -> None:
    if not (PROJECT / "pyproject.toml").is_file() or not AGENT.is_file():
        raise SystemExit("Run this installer from the extracted Jarvis project root (the folder containing pyproject.toml).")

    agent_text = AGENT.read_text(encoding="utf-8")
    agent_text = replace_once(
        agent_text,
        """from jarvis.config import (
    CARTESIA_TTS_MODEL,
    DEEPGRAM_MODEL,
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    check_ollama,
    require_gemma_model,
    require_speech_credentials,
)
""",
        """from jarvis.config import (
    OLLAMA_MODEL,
    OLLAMA_TIMEOUT_SECONDS,
    check_ollama,
    require_gemma_model,
)
""",
        "cloud speech config imports",
    )
    agent_text = replace_once(
        agent_text,
        """from jarvis.voice import (
    build_turn_handling_options,
    create_llm,
    create_stt,
    create_tts,
)
""",
        """from jarvis.voice import (
    build_turn_handling_options,
    create_llm,
    create_stt,
    create_tts,
    create_vad,
)
""",
        "voice factory imports",
    )
    agent_text = replace_once(
        agent_text,
        "    require_speech_credentials()\n",
        "",
        "cloud speech credential check",
    )
    agent_text = replace_once(
        agent_text,
        """    logger.info(
        "Starting JARVIS | local LLM=%s | STT=%s | TTS=%s",
        OLLAMA_MODEL,
        DEEPGRAM_MODEL,
        CARTESIA_TTS_MODEL,
    )
""",
        """    logger.info(
        "Starting JARVIS | local LLM=%s | STT=Sherpa-ONNX | TTS=Pocket TTS",
        OLLAMA_MODEL,
    )
""",
        "startup provider log",
    )
    agent_text = replace_once(
        agent_text,
        """    session = AgentSession(
    stt=create_stt(),
    llm=create_llm(),
    tts=create_tts(),

    conn_options=SessionConnectOptions(
        llm_conn_options=llm_connection_options,
    ),

    turn_handling=build_turn_handling_options(),
)
""",
        """    logger.info("[Startup] Loading local Sherpa-ONNX and Pocket TTS...")
    local_stt = await asyncio.to_thread(create_stt)
    local_tts = await asyncio.to_thread(create_tts)
    await asyncio.to_thread(local_tts.warm_up)
    local_vad = await asyncio.to_thread(create_vad)

    logger.info(
        "[Startup] Local voice ready | STT=%s | TTS=%s (%s)",
        local_stt.model_dir.name,
        local_tts.voice,
        local_tts.language,
    )

    session = AgentSession(
        stt=local_stt,
        llm=create_llm(),
        tts=local_tts,
        vad=local_vad,
        conn_options=SessionConnectOptions(
            llm_conn_options=llm_connection_options,
        ),
        turn_handling=build_turn_handling_options(),
    )
""",
        "AgentSession provider construction",
    )

    # Syntax-check all candidate files before backing up or replacing production files.
    local_voice_text = PAYLOAD_LOCAL_VOICE.read_text(encoding="utf-8")
    voice_text = PAYLOAD_VOICE.read_text(encoding="utf-8")
    for filename, source in (("agent.py", agent_text), ("voice.py", voice_text), ("local_voice.py", local_voice_text)):
        ast.parse(source, filename=filename)

    backup = PROJECT / ("_local_voice_backup_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    backup_src = backup / "src" / "jarvis"
    backup_src.mkdir(parents=True)
    shutil.copy2(AGENT, backup_src / "agent.py")
    shutil.copy2(VOICE, backup_src / "voice.py")
    if LOCAL_VOICE.exists():
        shutil.copy2(LOCAL_VOICE, backup_src / "local_voice.py")

    # Write staged files only after all source transformations and syntax checks pass.
    AGENT.write_text(agent_text, encoding="utf-8")
    VOICE.write_text(voice_text, encoding="utf-8")
    shutil.copy2(PAYLOAD_LOCAL_VOICE, LOCAL_VOICE)
    print("LOCAL VOICE INSTALLATION SUCCESSFUL")
    print(f"Backup: {backup}")
    print("STT: local Sherpa-ONNX streaming Zipformer")
    print("TTS: local Pocket TTS 18M, voice michael")
    print("LLM: local Gemma through Ollama (unchanged)")
    print("Interruption: local Silero VAD + LiveKit turn management")
    print("No Deepgram or Cartesia credentials are required by the active agent.")
    print("Python syntax: valid")


if __name__ == "__main__":
    main()
