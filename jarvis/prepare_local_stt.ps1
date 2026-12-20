$ErrorActionPreference = 'Stop'

# Run this script from the Jarvis project root.
$ProjectRoot = (Get-Location).Path
$ExpectedRunner = Join-Path $ProjectRoot 'experiments\voice_lab\runners'
if (-not (Test-Path -LiteralPath $ExpectedRunner)) {
    throw "Run this script from the Jarvis project root. Could not find: $ExpectedRunner"
}

$Python = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $Python)) {
    throw "Project virtual-environment Python not found: $Python"
}

Write-Host "Checking Sherpa-ONNX in: $Python" -ForegroundColor Cyan
& $Python -c "import sherpa_onnx; print('Sherpa-ONNX import OK:', getattr(sherpa_onnx, '__version__', 'version not exposed'))"
if ($LASTEXITCODE -ne 0) {
    throw "Sherpa-ONNX is not importable in this virtual environment. Install it first with: .\.venv\Scripts\python.exe -m pip install sherpa-onnx"
}

$ModelName = 'sherpa-onnx-streaming-zipformer-en-20M-2023-02-17'
$ModelsRoot = Join-Path $ProjectRoot 'experiments\voice_lab\models'
$ModelDir = Join-Path $ModelsRoot $ModelName
$Archive = Join-Path $ModelsRoot "$ModelName.tar.bz2"
$Url = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$ModelName.tar.bz2"

New-Item -ItemType Directory -Force -Path $ModelsRoot | Out-Null

if ((Test-Path (Join-Path $ModelDir 'tokens.txt')) -and
    (Test-Path (Join-Path $ModelDir 'encoder-epoch-99-avg-1.int8.onnx')) -and
    (Test-Path (Join-Path $ModelDir 'decoder-epoch-99-avg-1.onnx')) -and
    (Test-Path (Join-Path $ModelDir 'joiner-epoch-99-avg-1.int8.onnx'))) {
    Write-Host "Model already present: $ModelDir" -ForegroundColor Green
} else {
    Write-Host "Downloading the 20M streaming Zipformer model..." -ForegroundColor Cyan
    Invoke-WebRequest -Uri $Url -OutFile $Archive
    Write-Host 'Extracting model archive...' -ForegroundColor Cyan
    tar -xjf $Archive -C $ModelsRoot
    if ($LASTEXITCODE -ne 0) { throw 'Model archive extraction failed.' }
    Remove-Item -LiteralPath $Archive -Force -ErrorAction SilentlyContinue
}

$Required = @(
    'tokens.txt',
    'encoder-epoch-99-avg-1.int8.onnx',
    'decoder-epoch-99-avg-1.onnx',
    'joiner-epoch-99-avg-1.int8.onnx'
)
foreach ($File in $Required) {
    $Path = Join-Path $ModelDir $File
    if (-not (Test-Path -LiteralPath $Path)) {
        throw "Model file missing after extraction: $Path"
    }
}

Write-Host "`nREADY: Sherpa-ONNX package and streaming model are available." -ForegroundColor Green
Write-Host "Next command: python .\experiments\voice_lab\runners\sherpa_mic_test.py --input-device 1"
