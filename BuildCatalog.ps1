param([Parameter(Mandatory=$true)][ValidatePattern('^v\d+\.\d+\.\d+$')][string]$Version)
$ErrorActionPreference='Stop'
$files=[ordered]@{}
$items=@((Get-Item "$PSScriptRoot/kgen.exe"),(Get-Item "$PSScriptRoot/DirectML.dll"))+@(Get-ChildItem "$PSScriptRoot/fp16/*.onnx" -File|Sort-Object Name)
if($items.Count -lt 3){throw 'Faltan modelos FP16'}
foreach($item in $items){
    if($item.Length -lt 1 -or $item.Length -gt 100000000 -or $item.Name -notmatch '^[A-Za-z0-9_.-]+$'){throw "Revisa $item"}
    $files[$item.Name]=[ordered]@{size=$item.Length;sha256=(Get-FileHash $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()}
}
$data=[ordered]@{schema=1;version=$Version;files=$files}
[IO.File]::WriteAllText("$PSScriptRoot/catalog.json",($data|ConvertTo-Json -Depth 5),[Text.UTF8Encoding]::new($false))
