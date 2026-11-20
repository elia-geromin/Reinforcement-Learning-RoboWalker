# Runde 5 (Allrounder) starten, je Lauf ein Fenster:  .\start_runde5.ps1 sac_v5a
# Alle ab sac_v4a (Mac-Stand 10,5 Mio., final_model), Höhenkarte, Allrounder-Auswertung (--eval-mix).
param([Parameter(Mandatory = $true)][ValidateSet("sac_v5o", "sac_v5a", "sac_v5b", "sac_v5c")][string]$Run)
Set-Location $PSScriptRoot
$Host.UI.RawUI.WindowTitle = "Training $Run"
$base = "w_forward=5,w_upright=2,height_scan=1"
$variant = @{
    "sac_v5o" = @("", "Runde 5 Kontrolle: ab v4a, nur längerer Schutz + Allrounder-Auswertung")
    "sac_v5a" = @(",friction_min=0.25,push_force=80", "Runde 5: zufällige Reibung 0,25-1,2 + Stösse 80 N")
    "sac_v5b" = @(",level_mix=0.3,curr_safe=1", "Runde 5: gemischte Schwierigkeit + Lehrplan zählt sicheres Ankommen")
    "sac_v5c" = @(",w_clearance=1.5", "Runde 5: Belohnung Fussfreiheit im Schwung (8 cm)")
}[$Run]
& ..\.venv\Scripts\python.exe train.py --name $Run --scene terrain --init-from runs/sac_v4a/final_model.zip --eval-mix --steps 1000000000 --reward "$base$($variant[0])" --note $variant[1]
