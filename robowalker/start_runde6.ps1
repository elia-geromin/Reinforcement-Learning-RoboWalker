# Runde 6 (= Runde 5 mit Replay-Buffer von sac_v4a) starten, je Lauf ein Fenster:  .\start_runde6.ps1 sac_v6a
# Alle ab sac_v4a (final_model) MIT runs/sac_v4a/replay_buffer.npz (1,3 GB, vom Mac kopieren), Höhenkarte, --eval-mix.
param([Parameter(Mandatory = $true)][ValidateSet("sac_v6o", "sac_v6a", "sac_v6b", "sac_v6c")][string]$Run)
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = "Training $Run"
$base = "w_forward=5,w_upright=2,height_scan=1"
$variant = @{
    "sac_v6o" = @("", "Runde 6 Kontrolle: ab v4a mit dessen Replay-Buffer")
    "sac_v6a" = @(",friction_min=0.25,push_force=80", "Runde 6: zufällige Reibung 0,25-1,2 + Stösse 80 N")
    "sac_v6b" = @(",level_mix=0.3,curr_safe=1", "Runde 6: gemischte Schwierigkeit + Lehrplan zählt sicheres Ankommen")
    "sac_v6c" = @(",w_clearance=1.5", "Runde 6: Belohnung Fussfreiheit im Schwung (8 cm)")
}[$Run]
& ..\.venv\Scripts\python.exe train.py --name $Run --scene terrain --init-from runs/sac_v4a/final_model.zip --init-buffer --eval-mix --steps 1000000000 --reward "$base$($variant[0])" --note $variant[1]
