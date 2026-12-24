# Phase 3 study guide

[**Telos_Phase3_Study_Guide.pdf**](Telos_Phase3_Study_Guide.pdf): 51 slides. Training under slow motors: pass marks, three rounds of training and the one-time fresh-start test. Read Phase 2 first.

| Lesson | Topic | Slides |
|---|---|---|
| 0 | Start here | 1–3 |
| 1 | The question and the pass marks | 4–7 |
| 2 | Training with slow motors | 8–12 |
| 3 | Round 1: one fixed bandwidth | 13–17 |
| 4 | Randomizing the motors | 18–21 |
| 5 | Rounds 2 and 3 | 22–26 |
| 6 | Delay and joint groups | 27–29 |
| 7 | The one-time test on fresh starts | 30–35 |
| 8 | Engineering problems | 36–38 |
| 9 | Conclusions and limits | 39–43 |
| 10 | Answers | 44–51 |

Read one lesson per sitting. Answer each knowledge check before opening the answers at the end.

Building the guide trained and simulated nothing. It uses formulas, saved results and figures already in the repository.

## Files and rebuilding

`content.py` holds the words and `make_figures.py` the figures. The layout engine is the Phase 1 `build_guide.py`.

```powershell
.venv-report\Scripts\python.exe docs\phase3\study_guide\make_figures.py
```

```powershell
.venv-report\Scripts\python.exe docs\phase3\study_guide\build_guide.py
```
