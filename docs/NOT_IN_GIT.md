# What is not on GitHub, and why

Everything is under `C:\Users\Michael\Project-Telos` unless noted.

| Left out | Size | Why | Where |
|---|---|---|---|
| Intermediate model checkpoints (every run's **final** policy is in git) | about 1.6 GB | Large binaries | `runs/*/checkpoints/` |
| Per-step raw trajectories of experiment E026 (10 files) | 116 MB | Large binaries | `data/e026/` |
| Third-party pretrained expert export (E009) | under 1 MB | Not ours to republish | `runs/reference/` |
| Model files of smoke tests (their logs and configs are in git) | about 40 MB | Throwaway 1,000–3,000 step tests | `runs/smoke*/` |
| Python environments and caches (package versions are in `configs/environment_freeze/`) | several GB | Rebuildable | `.venv/`, `.venv-report/`, WSL `~/telos-mjx` |
| Page previews and video-frame checks | a few MB | Images of PDFs and videos that are in git | temporary folder |
| Experiments from before Project Telos | – | Not part of this project, deliberately left untouched | `C:\Users\Michael\MuJoCo-Experiments` |
| A training run that is still in progress | – | Added when it finishes | `runs/p3*` |

The large items exist only on the PC, so they are not backed up by GitHub.
