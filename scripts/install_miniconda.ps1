$root = Split-Path -Parent $PSScriptRoot
$installer = Join-Path $root "tools\miniconda.exe"
$target = Join-Path $root "tools\miniconda3"
$p = Start-Process -FilePath $installer -ArgumentList "/InstallationType=JustMe", "/RegisterPython=0", "/AddToPath=0", "/S", "/D=$target" -Wait -PassThru
Write-Output "installer_exit_code=$($p.ExitCode)"
if (Test-Path "$target\Scripts\conda.exe") { Write-Output "conda_found=yes" } else { Write-Output "conda_found=no" }
