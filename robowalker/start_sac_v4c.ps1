Set-Location $PSScriptRoot
& ..\.venv\Scripts\python.exe train.py --name sac_v4c --scene terrain --init-from archiv/2026-11-18_reward_v2.1g_sac_v3g/best_model.zip --steps 1000000000 --reward "w_healthy=2,w_upright=2,w_knee=1,height_scan=1" --note "Runde 4 PC: Gelände + Höhenkarte, ab v3g best (Knie-Belohnung)"
