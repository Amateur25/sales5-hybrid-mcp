param(
    [string]$Index = "$PSScriptRoot\..\data\current",
    [string]$ModelDir = "$PSScriptRoot\..\data\models\e5-small",
    [string]$Python = "$PSScriptRoot\..\.venv\Scripts\python.exe"
)
$ErrorActionPreference = 'Stop'
Push-Location "$PSScriptRoot\.."
try {
    & $Python -m sales5_hybrid serve --index $Index --model-dir $ModelDir --transport stdio
    $serviceExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $serviceExitCode
