from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


FILES_TO_REPLACE = (
    Path("src/jarvis/config.py"),
    Path("src/jarvis/voice.py"),
    Path("src/jarvis/agent.py"),
    Path("src/jarvis/main.py"),
    Path("tests/test_voice_pipeline.py"),
)

DEPENDENCIES = (
    "livekit-agents[openai]==1.9.4",
    "livekit-plugins-deepgram==1.9.4",
    "livekit-plugins-cartesia==1.9.4",
    "livekit-plugins-silero==1.9.4",
)


def find_project_root(script_dir: Path) -> Path:
    candidates = (script_dir, Path.cwd().resolve())
    for candidate in candidates:
        if (
            (candidate / "pyproject.toml").is_file()
            and (candidate / "src/jarvis/brain/ollama.py").is_file()
            and (candidate / "src/jarvis/brain/personality.py").is_file()
        ):
            return candidate
    raise SystemExit(
        "Could not identify the JARVIS project root. Extract this upgrade into "
        "the folder containing pyproject.toml and src/jarvis/brain/ollama.py, "
        "then run it from that folder."
    )


def run(command: list[str], root: Path) -> None:
    print("\n> " + " ".join(command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Safely install the JARVIS live voice upgrade."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the planned changes without modifying the project.",
    )
    args = parser.parse_args()

    installer_dir = Path(__file__).resolve().parent
    root = find_project_root(installer_dir)
    payload_dir = installer_dir / "payload"

    missing_payload = [
        rel for rel in FILES_TO_REPLACE if not (payload_dir / rel).is_file()
    ]
    if missing_payload:
        raise SystemExit(
            "The upgrade payload is incomplete: "
            + ", ".join(str(path) for path in missing_payload)
        )

    backup_name = datetime.now().strftime("voice_upgrade_%Y%m%d_%H%M%S")
    backup_dir = root / "jarvis_voice_backups" / backup_name
    backup_targets = [Path("pyproject.toml"), Path("uv.lock"), *FILES_TO_REPLACE]

    print(f"JARVIS project: {root}")
    print("The installer will replace only:")
    for rel in FILES_TO_REPLACE:
        print(f"  - {rel}")
    print("It will update the LiveKit voice dependencies and lock file.")
    print("It will NOT edit .env.local, src/jarvis_terminal.py, or archive/.")

    if args.dry_run:
        print("\nDry run complete. No files were changed.")
        return 0

    backup_dir.mkdir(parents=True, exist_ok=False)
    for rel in backup_targets:
        source = root / rel
        if source.is_file():
            destination = backup_dir / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    print(f"\nBackup created at: {backup_dir}")

    # Install compatible LiveKit framework and direct speech plugins first.
    try:
        run(["uv", "add", *DEPENDENCIES], root)
        run(["uv", "sync"], root)
    except (OSError, subprocess.CalledProcessError) as exc:
        print("\nDependency installation failed. Restoring the original project files.")
        restore_backup(root, backup_dir, backup_targets)
        print(f"Original files restored. Backup retained at: {backup_dir}")
        print(f"Cause: {exc}", file=sys.stderr)
        return 2

    # Replace only the modular runtime files listed above.
    for rel in FILES_TO_REPLACE:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(payload_dir / rel, target)

    print("\nUpdated modular voice files. Running formatting, lint and tests...")
    source_paths = [str(path) for path in FILES_TO_REPLACE]
    checks = (
        ["uv", "run", "ruff", "format", *source_paths],
        ["uv", "run", "ruff", "check", *source_paths],
        ["uv", "run", "pytest", "-q"],
    )
    for command in checks:
        try:
            run(list(command), root)
        except (OSError, subprocess.CalledProcessError) as exc:
            print("\nA verification step failed. The backup has been retained.")
            print(f"Review the error above, or restore from: {backup_dir}")
            print(f"Cause: {exc}", file=sys.stderr)
            return 3

    print("\nJARVIS live voice upgrade installed.")
    print("Next: add DEEPGRAM_API_KEY and CARTESIA_API_KEY to .env.local.")
    print("Then run: uv run python -m jarvis.main")
    print(f"Backup retained at: {backup_dir}")
    return 0


def restore_backup(root: Path, backup_dir: Path, targets: tuple[Path, ...] | list[Path]) -> None:
    for rel in targets:
        saved = backup_dir / rel
        destination = root / rel
        if saved.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(saved, destination)
        elif rel == Path("uv.lock") and destination.exists():
            destination.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
