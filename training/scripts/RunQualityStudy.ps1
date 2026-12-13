param(
    [int]$BudgetHours = 2
)

$ErrorActionPreference = 'Stop'
$trainingRoot = Split-Path -Parent $PSScriptRoot
$deadline = (Get-Date).AddHours($BudgetHours)
$statePath = Join-Path $trainingRoot 'runs\quality-study\study-status.json'
$stateDir = Split-Path -Parent $statePath
New-Item -ItemType Directory -Force -Path $stateDir | Out-Null
$env:PATH = (Join-Path $trainingRoot 'libtorch\lib') + ';' + $env:PATH
$trainer = Join-Path $trainingRoot 'TrainDetail.exe'

$phases = @(
    [pscustomobject]@{
        Name = 'photo-clean'
        WindowMinutes = [Math]::Min(60, [Math]::Max(1, $BudgetHours * 30))
        Config = 'configs/photo-clean.yml'
        Output = 'runs/quality-study/photo-clean'
        List = 'data/photo-clean-gt.txt'
        Initial = '../models/RealESRGAN_x4plus.onnx'
        Model = 'RealESRGAN_x4plus'
    },
    [pscustomobject]@{
        Name = 'anime-clean'
        WindowMinutes = 0
        Config = 'configs/anime-clean.yml'
        Output = 'runs/quality-study/anime-clean'
        List = 'data/anime-clean-gt.txt'
        Initial = '../models/RealESRGAN_x4plus_anime_6B.onnx'
        Model = 'RealESRGAN_x4plus_anime_6B'
    }
)

$records = [System.Collections.Generic.List[object]]::new()
foreach ($phase in $phases) {
    if ((Get-Date) -ge $deadline) { break }

    if ($phase.WindowMinutes -gt 0) {
        $phaseDeadline = [Math]::Min($deadline.Ticks, (Get-Date).AddMinutes($phase.WindowMinutes).Ticks)
    } else {
        $phaseDeadline = $deadline.Ticks
    }
    $stdout = Join-Path $stateDir "$($phase.Name).stdout.log"
    $stderr = Join-Path $stateDir "$($phase.Name).stderr.log"
    $arguments = @(
        '--threads', '6', '--models', '../models',
        'fit', $phase.Config, $phase.Output,
        '--gt', 'data', '--list', $phase.List,
        '--initial', $phase.Initial,
        '--discriminator', 'experiments/pretrained_models/RealESRGAN_x4plus_netD.pth',
        '--vgg', 'vgg19.safetensors', '--size', '96', '--batch', '1',
        '--save', '1000', '--steps', '100000', '--model', $phase.Model
    )

    $start = Get-Date
    $process = Start-Process -FilePath $trainer -WorkingDirectory $trainingRoot `
        -ArgumentList $arguments -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput $stdout -RedirectStandardError $stderr
    $record = [ordered]@{
        model = $phase.Name
        pid = $process.Id
        started = $start.ToString('o')
        state = 'running'
        config = $phase.Config
        output = $phase.Output
        deadline = [DateTime]::new($phaseDeadline).ToString('o')
    }
    $records.Add($record)
    @{ budget_hours = $BudgetHours; deadline = $deadline.ToString('o'); phases = @($records) } |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statePath -Encoding utf8

    while ((Get-Date).Ticks -lt $phaseDeadline -and (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) {
        Start-Sleep -Seconds 20
    }

    $running = Get-Process -Id $process.Id -ErrorAction SilentlyContinue
    if ($running) {
        Stop-Process -Id $process.Id -Force
        $record.state = 'stopped-at-budget-boundary'
    } else {
        $record.state = 'completed'
        $record.exit_code = $process.ExitCode
    }
    $record.finished = (Get-Date).ToString('o')
    @{ budget_hours = $BudgetHours; deadline = $deadline.ToString('o'); phases = @($records) } |
        ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $statePath -Encoding utf8
}
