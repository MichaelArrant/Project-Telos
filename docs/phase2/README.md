# Phase 2: Actuator dynamics

**Status:** next. Starts after Michael's review of Phase 1.

**Goal (outline objective O2):**
- Introduce a verified actuator-bandwidth model, checked against its analytical step response.
- Quantify how walking degrades as actuators slow.
- Diagnose the failure mechanisms.

**Starting point from Phase 1:**
- The frozen baseline: [configs/phase1_frozen_baseline.json](../../configs/phase1_frozen_baseline.json).
- The reference policy: `runs/sac_jax_hum_lsmax0_mreg_s0/checkpoints/actor_3008000.pkl`.
- A first zero-shot test (E028, [Phase 1 report §13](../phase1/report/Phase1_Report.md)): every nominal policy walks with 20 Hz actuators and falls at 6 Hz or slower.

**Open choices for Michael:**
- which actuator models to study first;
- whether to add a smoothness term to the reward;
- a fresh untouched validation-seed set (the Phase 1 set is used).

Report, figures, videos and raw data will go in this folder, as in [phase1](../phase1/).
