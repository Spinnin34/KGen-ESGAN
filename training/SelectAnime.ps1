param([int]$TrainerId=0)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$root = 'runs/anime'
$best = -1.0
$last = 0
do {
    $items = Get-ChildItem "$root/step-*" -Directory | Where-Object {Test-Path "$($_.FullName)/step.txt"} | Sort-Object {[int]$_.Name.Substring(5)}
    $next = $null
    foreach ($item in $items) {
        $step = [int]$item.Name.Substring(5)
        if ($step -le $last) {continue}
        $value = (Get-Content "$root/validation-$step/psnr.txt" -Raw).Split(' ')[0]
        $score = [double]::Parse($value,[Globalization.CultureInfo]::InvariantCulture)
        if ($score -gt $best -and $score -lt 100) {
            $next = $item
            $best = $score
        }
        $last = $step
    }
    if ($next) {
        $file = "$($next.FullName)/AnimePreview_x4.onnx"
        if (!(Test-Path $file)) {
            $temp = "$($next.FullName)/preview-$PID.onnx"
            & .\train.cmd convert "$($next.FullName)/ema.safetensors" $temp -n KGen-AnimeLite_x4 --fp16
            if ($LASTEXITCODE) {throw 'Error durante la exportacion'}
            Move-Item -LiteralPath $temp -Destination $file
        }
        Set-Content "$root/best.txt" $next.Name -Encoding ascii
        Write-Output "Mejor resultado de validacion en $($next.Name) con $best dB"
    }
    if (!$TrainerId -or !(Get-Process -Id $TrainerId -ErrorAction SilentlyContinue) -or $last -ge 120000) { break }
    Start-Sleep -Seconds 15
} while ($true)
