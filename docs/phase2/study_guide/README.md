# Phase 2 study guide

[**Telos_Phase2_Study_Guide.pdf**](Telos_Phase2_Study_Guide.pdf): 63 slides. Actuator bandwidth: the lag model from zero, how it was verified, how walking degrades and why robots fall.

| Lesson | Topic | Slides |
|---|---|---|
| 0 | Start here | 1–3 |
| 1 | Motors are not instant | 4–7 |
| 2 | The lag model, from zero | 8–12 |
| 3 | Bandwidth, size and lateness | 13–17 |
| 4 | Putting it inside the simulator | 18–23 |
| 5 | Checking that the model is right | 24–28 |
| 6 | Designing the experiment | 29–34 |
| 7 | What happened to walking | 35–39 |
| 8 | Why the robot falls | 40–46 |
| 9 | Delay and single joint groups | 47–50 |
| 10 | Limits and lessons | 51–54 |
| 11 | Answers | 55–63 |

Read one lesson per sitting. Answer each knowledge check before opening the answers at the end.

Building the guide trained and simulated nothing. It uses formulas, saved results and figures already in the repository.

## Files and rebuilding

`content.py` holds the words and `make_figures.py` the figures. The layout engine is the Phase 1 `build_guide.py`.

```powershell
.venv-report\Scripts\python.exe docs\phase2\study_guide\make_figures.py
```

```powershell
.venv-report\Scripts\python.exe docs\phase2\study_guide\build_guide.py
```
