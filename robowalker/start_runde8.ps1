# Runde 8 starten, je Lauf ein Fenster:  .\start_runde8.ps1 sac_v8a
# Ab sac_v7b best MIT runs/sac_v4a/replay_buffer.npz (1,3 GB, vom Mac kopieren), Hindernis-Übung, Schutz mit Notbremse.
param([Parameter(Mandatory = $true)][ValidateSet("sac_v8a", "sac_v8b")][string]$Run)
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = "Training $Run"
$base = "w_forward=5,w_upright=2,height_scan=1,level_mix=0.3,curr_safe=1,friction_min=0.25,push_force=80"
$variant = @{
    "sac_v8a" = @(",drill_mix=0.3", "Runde 8: ab v7b best + Hindernis-Übung 30 %")
    "sac_v8b" = @(",drill_mix=0.5", "Runde 8: ab v7b best + Hindernis-Übung 50 %")
}[$Run]
& ..\.venv\Scripts\python.exe train.py --name $Run --scene terrain --init-from runs/sac_v7b/best_model.zip --init-buffer runs/sac_v4a/replay_buffer.npz --eval-mix --steps 1500000 --reward "$base$($variant[0])" --note $variant[1]
