$ErrorActionPreference = 'Stop'

# JARVIS Modular V1 - safe structure reset
# Keeps the currently working src/jarvis_terminal.py untouched.
# Archives previous implementations and scaffolding; never permanently deletes source code.

$ProjectRoot = (Get-Location).Path
$Src = Join-Path $ProjectRoot 'src'
$WorkingEntry = Join-Path $Src 'jarvis_terminal.py'

if (-not (Test-Path (Join-Path $ProjectRoot 'pyproject.toml'))) {
    throw 'pyproject.toml was not found. Run this script from the JARVIS project root.'
}
if (-not (Test-Path $Src -PathType Container)) {
    throw 'The src folder was not found. Run this script from the JARVIS project root.'
}
if (-not (Test-Path $WorkingEntry -PathType Leaf)) {
    throw 'src\jarvis_terminal.py was not found. Stopping to protect your project.'
}

$Stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$ArchiveRoot = Join-Path $ProjectRoot ("archive\pre_modular_v1_" + $Stamp)
$OldPackageArchive = Join-Path $ArchiveRoot 'previous_src_jarvis_package'
$OldFilesArchive = Join-Path $ArchiveRoot 'previous_entrypoints'
New-Item -ItemType Directory -Force -Path $OldPackageArchive, $OldFilesArchive | Out-Null

Write-Host ''
Write-Host 'JARVIS Modular V1 restructuring' -ForegroundColor Cyan
Write-Host "Project: $ProjectRoot"
Write-Host "Archive: $ArchiveRoot"
Write-Host ''

# Make a dated backup of the known working file, while leaving the original in place.
Copy-Item -LiteralPath $WorkingEntry -Destination (Join-Path $ArchiveRoot 'jarvis_terminal_working_backup.py')
Write-Host '[BACKUP] Current working src\jarvis_terminal.py copied; original remains in place.' -ForegroundColor Green

# Preserve the previously generated package scaffold in the archive.
$ExistingPackage = Join-Path $Src 'jarvis'
if (Test-Path $ExistingPackage -PathType Container) {
    Move-Item -LiteralPath $ExistingPackage -Destination $OldPackageArchive
    Write-Host '[ARCHIVED] Previous src\jarvis package (all previous modules preserved).' -ForegroundColor Yellow
}

# Move alternative/older entrypoints out of src. The working jarvis_terminal.py is excluded.
$LegacyNames = @(
    'agent.py',
    'jarvis_live.py',
    'jarvis_v1.py',
    'jarvis_terminal_before_human_tuning.py',
    'jarvis_terminal_fixed.py',
    'jarvis_terminal_low_latency.py',
    'jarvis_terminal_gemma_fast.py',
    'jarvis_terminal_backup.py',
    'jarvis_terminal_backup_latency.py',
    'jarvis_terminal_backup_before_tts_fix.py',
    'Jarvis terminal backup.py',
    'jarvis terminal backup.py',
    'Jarvis terminal before human tuning.py',
    'jarvis terminal before human tuning.py'
)

foreach ($Name in $LegacyNames) {
    $Candidate = Join-Path $Src $Name
    if (Test-Path $Candidate -PathType Leaf) {
        $Destination = Join-Path $OldFilesArchive $Name
        if (Test-Path $Destination) {
            $Base = [System.IO.Path]::GetFileNameWithoutExtension($Name)
            $Destination = Join-Path $OldFilesArchive ($Base + '_' + $Stamp + '.py')
        }
        Move-Item -LiteralPath $Candidate -Destination $Destination
        Write-Host "[ARCHIVED] src\$Name" -ForegroundColor Yellow
    }
}

# Also archive known old copies in the project root, if present.
foreach ($Name in $LegacyNames) {
    $Candidate = Join-Path $ProjectRoot $Name
    if (Test-Path $Candidate -PathType Leaf) {
        $Destination = Join-Path $OldFilesArchive ('root_' + $Name)
        Move-Item -LiteralPath $Candidate -Destination $Destination
        Write-Host "[ARCHIVED] $Name from project root" -ForegroundColor Yellow
    }
}

# The earlier inventory script is a helper, not part of the JARVIS runtime.
$AuditHelper = Join-Path $ProjectRoot 'jarvis_audit.ps1'
if (Test-Path $AuditHelper -PathType Leaf) {
    Move-Item -LiteralPath $AuditHelper -Destination (Join-Path $OldFilesArchive 'jarvis_audit.ps1')
    Write-Host '[ARCHIVED] jarvis_audit.ps1 (one-time helper)' -ForegroundColor Yellow
}

# Create the simplified architecture: one voice module, one agent orchestrator.
$Directories = @(
    'src\jarvis',
    'src\jarvis\brain',
    'src\jarvis\vision',
    'src\jarvis\tools'
)
foreach ($Directory in $Directories) {
    New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot $Directory) | Out-Null
}

function Write-IfMissing {
    param(
        [Parameter(Mandatory = $true)][string]$RelativePath,
        [Parameter(Mandatory = $true)][string]$Content
    )
    $FullPath = Join-Path $ProjectRoot $RelativePath
    if (-not (Test-Path $FullPath -PathType Leaf)) {
        $Parent = Split-Path -Parent $FullPath
        New-Item -ItemType Directory -Force -Path $Parent | Out-Null
        Set-Content -LiteralPath $FullPath -Value $Content -Encoding UTF8
        Write-Host "[CREATED] $RelativePath" -ForegroundColor Green
    }
    else {
        Write-Host "[KEPT] $RelativePath already exists" -ForegroundColor DarkYellow
    }
}

Write-IfMissing 'src\jarvis\__init__.py' @'
"""JARVIS desktop assistant package."""
'@

Write-IfMissing 'src\jarvis\main.py' @'
"""JARVIS application entry point.

The modular migration is not complete yet. Keep using src/jarvis_terminal.py
until the existing working implementation has been migrated and tested.
"""


def main() -> int:
    print("JARVIS Modular V1 is scaffolded, but code migration is not complete.")
    print(r"For now, run: uv run python .\src\jarvis_terminal.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'@

Write-IfMissing 'src\jarvis\agent.py' @'
"""Conversation orchestrator for JARVIS.

This module will coordinate listening, reasoning, speaking, turn state,
and user interruptions. Existing working code has not been migrated yet.
"""
'@

Write-IfMissing 'src\jarvis\config.py' @'
"""Central configuration for JARVIS.

Move environment loading, model names, voice IDs and device settings here
when migrating the working terminal implementation.
"""
'@

Write-IfMissing 'src\jarvis\voice.py' @'
"""Unified voice pipeline for JARVIS.

This is intentionally one module for now. It will own microphone capture,
speaker playback, speech recognition (STT), speech synthesis (TTS), and
voice activity detection (VAD). Split it further only if it becomes useful.
"""
'@

Write-IfMissing 'src\jarvis\brain\__init__.py' @'
"""Reasoning, personality and memory."""
'@
Write-IfMissing 'src\jarvis\brain\ollama.py' @'
"""Local Ollama/Gemma client. Migration pending."""
'@
Write-IfMissing 'src\jarvis\brain\personality.py' @'
"""JARVIS identity, system prompt and response style. Migration pending."""
'@
Write-IfMissing 'src\jarvis\brain\memory.py' @'
"""Conversation history and long-term memory. Migration pending."""
'@

Write-IfMissing 'src\jarvis\vision\__init__.py' @'
"""Visual perception modules."""
'@
Write-IfMissing 'src\jarvis\vision\camera.py' @'
"""Camera capture and image input. Not implemented yet."""
'@
Write-IfMissing 'src\jarvis\vision\screen.py' @'
"""Screen capture and screen understanding. Not implemented yet."""
'@

Write-IfMissing 'src\jarvis\tools\__init__.py' @'
"""Tools and actions available to JARVIS."""
'@
Write-IfMissing 'src\jarvis\tools\computer.py' @'
"""Computer interaction and automation. Not implemented yet."""
'@
Write-IfMissing 'src\jarvis\tools\browser.py' @'
"""Browser interaction. Not implemented yet."""
'@
Write-IfMissing 'src\jarvis\tools\system.py' @'
"""Windows system operations. Not implemented yet."""
'@

# Remove only regenerable Python bytecode caches.
$Caches = Get-ChildItem -LiteralPath $Src -Directory -Filter '__pycache__' -Recurse -ErrorAction SilentlyContinue
foreach ($Cache in $Caches) {
    Remove-Item -LiteralPath $Cache.FullName -Recurse -Force
}
if ($Caches.Count -gt 0) {
    Write-Host '[CLEANED] Regenerable __pycache__ folders.' -ForegroundColor Green
}

$Notes = @'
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
'@
Write-IfMissing 'MIGRATION_STATUS.md' $Notes

Write-Host ''
Write-Host '============================================' -ForegroundColor Cyan
Write-Host 'JARVIS MODULAR V1 STRUCTURE IS READY' -ForegroundColor Green
Write-Host '============================================' -ForegroundColor Cyan
Write-Host 'Simplified layout:' -ForegroundColor Cyan
Write-Host '  src\jarvis\main.py'
Write-Host '  src\jarvis\agent.py'
Write-Host '  src\jarvis\config.py'
Write-Host '  src\jarvis\voice.py       (mic + speaker + STT + TTS + VAD)'
Write-Host '  src\jarvis\brain\         (Ollama + personality + memory)'
Write-Host '  src\jarvis\vision\        (camera + screen)'
Write-Host '  src\jarvis\tools\         (computer + browser + system)'
Write-Host ''
Write-Host 'Your working src\jarvis_terminal.py was NOT changed.' -ForegroundColor Green
Write-Host 'Older files and previous scaffold were ARCHIVED, not permanently deleted.' -ForegroundColor Yellow
Write-Host "Archive location: $ArchiveRoot"
Write-Host ''
Write-Host 'Continue to run the current working assistant with:' -ForegroundColor Cyan
Write-Host 'uv run python .\src\jarvis_terminal.py' -ForegroundColor Green
Write-Host 'Do not run src\jarvis\main.py until code migration is complete.' -ForegroundColor Yellow
