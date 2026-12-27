"""Build the Phase 5 study guide. Uses the Phase 1 layout engine; the words are in content.py here.

Run from the repo root, after make_figures.py:
    python docs/phase5/study_guide/build_guide.py
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # so the engine's "from content import ..." finds this folder's content.py

spec = importlib.util.spec_from_file_location("engine", HERE.parents[1] / "phase1/study_guide/build_guide.py")
engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(engine)
engine.PHASE, engine.FIG, engine.OUT = 5, HERE / "figures", HERE / "Telos_Phase5_Study_Guide.pdf"
engine.build()
