# Einen bestehenden Lauf fortsetzen, z. B.:  .\start_resume.ps1 sac_v4a
param([Parameter(Mandatory = $true)][string]$Run)
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = "Training $Run"
& ..\.venv\Scripts\python.exe train.py --resume "runs\$Run" --steps 1000000000
