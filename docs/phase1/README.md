# Phase 1: SAC walking baseline (complete)


Start with the [report](report/Phase1_Report.pdf) or the [visuals gallery](Visuals.md). To learn the material from the beginning, use the [study guide](study_guide/Telos_Phase1_Study_Guide.pdf) ([about it](study_guide/README.md)).

- `report/Phase1_Report.md` / `.pdf`: the full Phase 1 report (14 pages). It covers setup, every experiment E001–E030, the debugging history, results, limitations and the Phase 2 starting point. Rebuild the PDF with `.venv-report/Scripts/python.exe reports/md_to_pdf.py docs/phase1/report/Phase1_Report.md docs/phase1/report/Phase1_Report.pdf`.
- `figures/`: every Phase 1 figure (copied from `docs/figures/phase1/`, exact files) plus new stills:
  - `four_policies_snapshot.png`
  - `gait_filmstrip_seed0.png`
  - `seed0_front_side.png`
- `videos/`:
  - `four_policies_side_by_side.mp4`: ours s0/s1/s2 and SB3 s1, dev seed 1000, 15 s real time.
  - `seed0_closeup.mp4`: the reference policy, close tracking camera.
  - `bandwidth_20hz_vs_6hz.mp4`: the reference policy with actuators low-passed at 20 Hz (walks) vs 6 Hz (falls after 2.8 s).
  - `E004_*.gif`, `E008_*.gif`, `E013_*.gif`: earlier clips (SB3 3M, Brax PPO, first JAX run).
- `raw_data/`: index of all Phase 1 raw data (what it is, where it lives, what is in git and what is on this PC only), plus Excel-ready CSV summaries. Start with `raw_data/README.md`.
- `media_manifest.json`: survival and speed of every recorded episode, so each clip can be matched to its numbers.

Made by `experiments/phase1_media.py` and `experiments/record_grid_video.py` (CPU MuJoCo, deterministic policies, dev seeds only).
