# Phase 2: Actuator dynamics

To learn this phase from the beginning, use the [study guide](study_guide/Telos_Phase2_Study_Guide.pdf) ([about it](study_guide/README.md)).

**Status:** Complete. Stages 2A–2C (D012: frozen policies, original reward, no training), then the deferred delay and joint-group sweeps and due-diligence checks. Training under the filter (former Stage 2D) is in [Phase 3](../phase3/).

Start with the [report](report/Phase2_Report.pdf) ([Markdown](report/Phase2_Report.md)).

- `PLAN_v1_draft.md`: the draft reviewed with ChatGPT.
- `PLAN_v2_approved.md`: the approved plan with D012's 11 conditions.
- `STAGE2B_PROTOCOL.md`: the sweep protocol, fixed before the sweep was run.
- `report/`: the Phase 2 report, in Markdown and PDF.
- `figures/`: step response, Bode, oscilloscope, degradation curves, f_c50, fall-aligned curves, fall filmstrip.
- `videos/`:
  - `ladder_ref_policy_seed3000.mp4`: the reference policy at nominal, 20, 10 and 6 Hz.
  - `same_10hz_success_vs_failure.mp4`: one walk and one fall at the same cutoff.
- `raw_data/`: an index of every Phase 2 result file, plus Excel-ready CSV tables.
- `media_manifest.json`: seeds and outcomes of every video and still.

**Code:** `experiments/phase2/`, plus the MJX filter in `experiments/mjx/telos_humanoid_mjx.py`.
