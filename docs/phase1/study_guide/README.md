# Phase 1 study guide

**[Telos_Phase1_Study_Guide.pdf](Telos_Phase1_Study_Guide.pdf)**: 97 slides that teach Phase 1 from no assumed
robotics knowledge up to our code, experiments and plots. Educational guide for Phase 1; Michael's study and review are ongoing. The [documentation center](../../README.md) links the separate study guides for Phases 2, 3 and 4.

| Lesson | Topic | Slides |
|---|---|---|
| 0 | Start here and symbol key | 1–3 |
| 1 | MuJoCo and the humanoid | 4–8 |
| 2 | 348 observations, 17 actions | 9–14 |
| 3 | The learning loop and reward | 15–19 |
| 4 | SAC from zero (derivations are in the [Phase 0 guide](../../phase0/)) | 20–29 |
| 5 | MuJoCo, MJX, JAX, PyTorch, Stable-Baselines3 | 30–33 |
| 6 | Our code and parallel training | 34–42 |
| 7 | CPU and GPU experiments | 43–49 |
| 8 | Instability and every change | 50–64 |
| 9 | Gait analysis | 65–77 |
| 10 | Metrics, seeds, reading plots | 78–84 |
| 11 | Limits and open questions | 85–87 |
| 12 | Answers to the knowledge checks | 88–97 |

**How to use it:** one lesson per sitting. Answer each knowledge check out loud before turning to the answers.
Coloured boxes say how much to trust a statement: *confirmed by our data*, *hypothesis*, *not established*, or
*made-up numbers* used only to teach a method.

## What is measured and what is not

No training was run to make this guide. To get the worked example, robot pictures and gait plots,
`extract_examples.py` played **one** noise-free episode (start seed 1000) of the frozen reference policy on the
CPU. Those numbers illustrate concepts; they are one episode of one policy, not new results. Human walking
values are approximate textbook figures. All other numbers come from the Phase 1 logs, report and run files.

## Source and rebuild

| File | Contents |
|---|---|
| `content.py` | every slide's words (edit this to change the guide) |
| `build_guide.py` | page layout, writes the PDF |
| `make_figures.py` | diagrams and annotated plots, from committed run data |
| `extract_examples.py` | worked example, robot renders, gait data (`examples.json`, `gait.json`) |
| `figures/` | generated figures |

From the repository root:

```powershell
.venv-report\Scripts\python.exe docs\phase1\study_guide\make_figures.py
```

```powershell
.venv-report\Scripts\python.exe docs\phase1\study_guide\build_guide.py
```

`extract_examples.py` only needs rerunning to regenerate the robot data. It uses `.venv` (MuJoCo) and the
reference checkpoint `runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl`.

```powershell
.venv\Scripts\python.exe docs\phase1\study_guide\extract_examples.py
```
