# Runde 7 starten, je Lauf ein Fenster:  .\start_runde7.ps1 sac_v7a
# Ab sac_v6b best MIT runs/sac_v4a/replay_buffer.npz (1,3 GB, vom Mac kopieren), Schutz gegen Q-Divergenz (Standard).
param([Parameter(Mandatory = $true)][ValidateSet("sac_v7a", "sac_v7b")][string]$Run)
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = "Training $Run"
$base = "w_forward=5,w_upright=2,height_scan=1,level_mix=0.3,curr_safe=1"
$variant = @{
    "sac_v7a" = @("", "Runde 7: ab v6b best, gleiche Einstellungen, mit Schutz gegen Q-Divergenz")
    "sac_v7b" = @(",friction_min=0.25,push_force=80", "Runde 7: ab v6b best + Reibung 0,25-1,2 und Stösse 80 N, mit Schutz")
}[$Run]
& ..\.venv\Scripts\python.exe train.py --name $Run --scene terrain --init-from runs/sac_v6b/best_model.zip --init-buffer runs/sac_v4a/replay_buffer.npz --eval-mix --steps 1000000000 --reward "$base$($variant[0])" --note $variant[1]
