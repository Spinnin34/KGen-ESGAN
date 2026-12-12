param(
    [Parameter(Mandatory=$true)][string]$Source,
    [Parameter(Mandatory=$true)][string]$Destination,
    [ValidateSet('portrait','anime','photo','double')][string]$Profile='portrait',
    [ValidateSet(2,3,4,6,8)][int]$Scale=4,
    [switch]$Cpu
)
$ErrorActionPreference='Stop'
$flags=@('--config',"$PSScriptRoot\profiles\$Profile.json",'-i',$Source,'-o',$Destination,'-s',$Scale)
if ($Cpu) {$flags+='--cpu'}
& "$PSScriptRoot\kgen.exe" @flags
exit $LASTEXITCODE
