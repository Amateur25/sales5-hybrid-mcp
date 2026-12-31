param(
    [string]$Index = "$PSScriptRoot\..\data\current",
    [string]$ModelDir = "$PSScriptRoot\..\data\models\e5-small",
    [string]$ListenAddress = '127.0.0.1',
    [int]$Port = 8001,
    [string]$Python = "$PSScriptRoot\..\.venv\Scripts\python.exe"
)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
try {
    & $Python -m sales5_hybrid serve --index $Index --model-dir $ModelDir --transport streamable-http --host $ListenAddress --port $Port
    $serviceExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $serviceExitCode
