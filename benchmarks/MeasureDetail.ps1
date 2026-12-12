param([Parameter(Mandatory=$true)][string]$Baseline)
$ErrorActionPreference='Stop'
Push-Location (Split-Path $PSScriptRoot)
try {
$rows=foreach($name in 'KGen-Portrait_x4','KGen-AnimeRefined_x4','KGen-Photo_x4','RealESRGAN_x4plus_anime_6B','RealESRGAN_x4plus'){
  foreach($version in 'base','detail'){
    if($version -eq 'detail' -and !$name.StartsWith('KGen')){continue}
    $dir=if($version -eq 'base'){$Baseline}else{'.'}
    $file=Join-Path $dir "fp16/$name.onnx"
    $times=(& .\benchmark.exe -i tests/benchmark.png -n $file --runs 7 --warmup 1)|ConvertFrom-Json
    if($LASTEXITCODE -or $times.Count -ne 7){throw 'Error de medicion'}
    [pscustomobject]@{model=$name;version=$version;median=($times|Sort-Object)[3];runs=$times -join ' '}
  }
}
$rows|Export-Csv benchmarks/detail-speed.csv -NoTypeInformation
} finally {Pop-Location}
