Set-Location $PSScriptRoot
& ..\.venv\Scripts\python.exe train.py --name sac_v4d --scene terrain --init-from archiv/2026-11-18_reward_v2.1b_sac_v3b/best_model.zip --steps 1000000000 --reward "w_upright=2,height_scan=1" --note "Runde 4 PC: Gelände + Höhenkarte, ab v3b best"
