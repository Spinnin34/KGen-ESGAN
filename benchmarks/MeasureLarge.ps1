$ErrorActionPreference = 'Stop'
Push-Location (Split-Path $PSScriptRoot)
try {
$rows = foreach ($round in 1..1) {
    $names = @('KGen-Portrait_x4','RealESRGAN_x4plus','KGen-AnimeRefined_x4','RealESRGAN_x4plus_anime_6B','KGen-Photo_x4','KGen-Fusion_x4')
    if ($round -eq 2) {[array]::Reverse($names)}
    foreach ($name in $names) {
        $base = $name.Replace('-eco','')
        $tile = if ($base -eq $name) {0} else {256}
        $margin = if ($tile) {6} else {16}
        $dest = Join-Path $env:TEMP "kgen-$PID-$round-$name.png"
        $log = "$dest.log"
        $job = Start-Process -FilePath .\kgen.exe -WindowStyle Hidden -ArgumentList "-i tests/benchmark.png -o `"$dest`" --fast -n $base -t $tile --margin $margin --repeat 8" -RedirectStandardError $log -PassThru
        $peak = 0
        while (!$job.HasExited) {
            $job.Refresh()
            $peak = [Math]::Max([long]$peak,$job.PeakWorkingSet64)
            Start-Sleep -Milliseconds 10
        }
        $text = Get-Content $log -Raw
        if ($job.ExitCode -or $text -notmatch 'Motor DirectML') {throw $text}
        [pscustomobject]@{round=$round;model=$name;file_bytes=(Get-Item "fp16/$base.onnx").Length;peak_mib=[Math]::Round($peak/1MB,1);times=($text.Split("[")[-1].Split("]")[0])}
    }
}
$rows|Export-Csv benchmarks/large-performance.csv -NoTypeInformation
} finally {Pop-Location}



