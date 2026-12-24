"""Build the Phase 2 study guide. Uses the Phase 1 layout engine; the words are in content.py here.

Run from the repo root, after make_figures.py:
    .venv-report/Scripts/python.exe docs/phase2/study_guide/build_guide.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so the engine's "from content import ..." finds this folder's content.py

spec = importlib.util.spec_from_file_location("engine", HERE.parents[1] / "phase1/study_guide/build_guide.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
engine.PHASE, engine.FIG, engine.OUT = 2, HERE / "figures", HERE / "Telos_Phase2_Study_Guide.pdf"
engine.build()
