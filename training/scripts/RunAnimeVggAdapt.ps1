param(
    [string]$Output = 'runs/quality-study/anime-vgg-adapt',
    [int]$Steps = 100000,
    [int]$Threads = 4
)

$ErrorActionPreference = 'Stop'
$trainingRoot = Split-Path -Parent $PSScriptRoot
$outputPath = Join-Path $trainingRoot $Output
if (Test-Path -LiteralPath $outputPath) {
    throw "Output already exists: $outputPath. Choose a new -Output folder."
}
$env:PATH = (Join-Path $trainingRoot 'libtorch\lib') + ';' + $env:PATH
Set-Location -LiteralPath $trainingRoot
$trainer = Join-Path $trainingRoot 'TrainDetail.exe'
$arguments = @(
    '--threads', "$Threads", '--models', '../models',
    'fit', 'configs/anime-vgg-adapt.yml', $Output,
    '--gt', 'data', '--list', 'data/anime-clean-gt.txt', '--vgg', 'vgg19.safetensors',
    '--size', '96', '--batch', '1', '--save', '500', '--steps', "$Steps",
    '--model', 'KGen-AnimeLite_x4', '--initial', 'runs/anime-refined/step-3000/ema.safetensors'
)
& $trainer @arguments
exit $LASTEXITCODE
