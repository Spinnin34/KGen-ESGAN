param([string]$Model='KGen-Portrait_x4',[string]$Directory="$env:LOCALAPPDATA\KGenESGAN")
$ErrorActionPreference='Stop'
$base='https://github.com/Spinnin34/KGen-ESGAN/releases'
$catalog=Invoke-RestMethod "$base/latest/download/catalog.json"
if($catalog.schema -ne 1 -or $catalog.version -notmatch '^v\d+\.\d+\.\d+$' -or $Model -notmatch '^[a-zA-Z0-9_-]+$'){throw 'Perfil no valido'}
$root=Join-Path $Directory $catalog.version
foreach($name in @("$Model.onnx",'DirectML.dll','kgen.exe')){
    $entry=$catalog.files.$name
    if(!$entry -or $entry.size -gt 100MB -or $entry.size -lt 1){throw "Archivo no disponible: $name"}
    $folder=if($name.EndsWith('.onnx')){Join-Path $root fp16}else{$root}
    New-Item -ItemType Directory -Force -Path $folder|Out-Null
    $dest=Join-Path $folder $name
    if((Test-Path $dest) -and (Get-FileHash $dest).Hash -eq $entry.sha256){continue}
    $temp="$dest.$PID.part"
    try {
        Invoke-WebRequest "$base/download/$($catalog.version)/$name" -OutFile $temp -UseBasicParsing -TimeoutSec 180
        if((Get-Item $temp).Length -ne $entry.size -or (Get-FileHash $temp).Hash -ne $entry.sha256){throw 'Descarga no valida'}
        Move-Item -LiteralPath $temp -Destination $dest -Force
    } finally {if(Test-Path $temp){Remove-Item -LiteralPath $temp}}
}
Write-Output "Listo en $root"
