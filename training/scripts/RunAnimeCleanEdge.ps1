param(
    [Parameter(Mandatory = $true)]
    [string]$Resume,
    [string]$Output = 'runs/quality-study/anime-clean-edge',
    [int]$Steps = 7500,
    [int]$Threads = 8
)

$ErrorActionPreference = 'Stop'
$trainingRoot = Split-Path -Parent $PSScriptRoot
$outputPath = Join-Path $trainingRoot $Output
if (Test-Path -LiteralPath $outputPath) {
    throw "Output already exists: $outputPath. Choose a new -Output folder."
}
if ($Steps -lt 1 -or $Threads -lt 1) {
    throw 'Steps and Threads must be positive integers.'
}

$env:PATH = (Join-Path $trainingRoot 'libtorch\lib') + ';' + $env:PATH
Set-Location -LiteralPath $trainingRoot
$trainer = Join-Path $trainingRoot 'TrainDetail.exe'
$arguments = @(
    '--threads', "$Threads", '--models', '../models',
    'fit', 'configs/anime-clean-edge.yml', $Output,
    '--gt', 'data', '--list', 'data/anime-clean-gt.txt', '--vgg', 'vgg19.safetensors',
    '--size', '96', '--batch', '1', '--save', '500', '--steps', "$Steps",
    '--model', 'RealESRGAN_x4plus_anime_6B', '--resume', $Resume
)
& $trainer @arguments
exit $LASTEXITCODE
