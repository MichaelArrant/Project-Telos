# Telos visual gallery

[Project home](../README.md) | [Research phases](RESEARCH_PHASES.md) | [Documentation center](README.md) | [Reproducibility](REPRODUCIBILITY.md)

A curated tour of the actual simulation and measurement outputs. Conceptual diagrams are explicitly labeled. Click the MP4 links to open or download the full recordings; the silent GIF plays inline.

## Robustness at 6 Hz - representative comparison

[![Ideal-trained and randomized-trained policies compared with all motors at 6 Hz](assets/readme/locomotion_6hz.gif)](assets/readme/locomotion_6hz_comparison.mp4)

*Both robots are tested with the same 6 Hz actuator bandwidth. The ideal-trained robot falls at 2.9 s; the randomized-trained robot walks for the full 15 s at 1.17 m/s. One example per policy, not an aggregate benchmark. [Full recording with plain-language labels](assets/readme/locomotion_6hz_comparison.mp4) | [Five-seed evidence](phase3/FOLLOWUP_2026-12-24.md).*

**Reproduction details:** training seed 0 for both policies; initial state from development evaluation seed 3000 (the same randomized starting condition for both robots). [Original unmodified recording](phase4/videos/locomotion_6hz_comparison.mp4) | [Experiment log](EXPERIMENT_LOG.md).

## [Phase 0 - Mathematical foundations](phase0/README.md)

![Conceptual state, reward and action feedback loop](phase1/study_guide/figures/d_loop.png)

*Educational diagram from the Phase 1 study guide, illustrating the agent-environment loop; not an experiment. [SAC mathematical study guide](phase0/Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf).*

## [Phase 1 - Nominal locomotion](phase1/README.md)

![Four policies compared on the same episode](phase1/figures/four_policies_snapshot.png)

*Actual CPU MuJoCo output: three final JAX SAC seeds and the SB3 reference at the same moment of a development episode.*

![Reference gait filmstrip](phase1/figures/gait_filmstrip_seed0.png)

*One example of the nominal policy walking; the gait is stiff-legged and jittery.*

- [Four-policy side-by-side video](phase1/videos/four_policies_side_by_side.mp4)
- [Reference close-up video](phase1/videos/seed0_closeup.mp4)
- [20 Hz vs 6 Hz video](phase1/videos/bandwidth_20hz_vs_6hz.mp4)
- [Training survival by seed](phase1/figures/phase1_survival_seeds.png) | [Gait metrics](phase1/figures/e026_gait_quality.png) | [Saturation before falls](phase1/figures/e026_saturation_aligned.png)
- [Full Phase 1 gallery](phase1/Visuals.md) | [All figures](phase1/figures/) | [Episode manifest](phase1/media_manifest.json)

## [Phase 2 - Actuator dynamics](phase2/README.md)

![Actuator step-response curves](phase2/figures/p2_step_response.png)

*Modeled and verified first-order actuator response; bandwidth determines how rapidly the applied command follows the request.*

![Sequence leading to a simulated fall at 10 Hz](phase2/figures/p2_fall_filmstrip_10hz.png)

*Actual example of a failure sequence; timestamps run relative to the fall.*

![Survival and speed versus bandwidth](phase2/figures/p2_degradation_curves.png)

- [Bandwidth ladder video](phase2/videos/ladder_ref_policy_seed3000.mp4) | [Success vs failure at 10 Hz video](phase2/videos/same_10hz_success_vs_failure.mp4)
- [Bode response](phase2/figures/p2_bode.png) | [Command response trace](phase2/figures/p2_oscilloscope_policy.png) | [All figures](phase2/figures/) | [Episode manifest](phase2/media_manifest.json)

## [Phase 3 - Robust learning](phase3/README.md)

![Randomized training bandwidth vs survival and speed](phase3/figures/p3_final_curves.png)

*Initial validation curves. Survival and speed must be read separately.*

![Five-seed follow-up comparison](phase3/figures/p3_followup_e3_seeds.png)

*E3 follow-up: every training seed is shown, including slow or unsuccessful policies. The combined walking threshold is survival for 15 s and average forward speed of at least 1 m/s.*

- [Performance map showing survival versus walking success](phase3/figures/p3_followup_performance_map.png)
- [Full follow-up analysis](phase3/FOLLOWUP_2026-12-24.md) | [All figures](phase3/figures/)

## [Phase 4 - Held-out validation](phase4/README.md)

![Pure delay and single-slow-joint-group held-out results](phase4/figures/p4_held_out.png)

*Measured held-out evaluation: the prespecified transfer verdicts are inconclusive.*

- [15 ms command delay video](phase4/videos/delay_15ms.mp4)
- [Single slow joint group video](phase4/videos/one_slow_group_6hz.mp4)
- [6 Hz representative ideal-vs-randomized clip](phase4/videos/locomotion_6hz_comparison.mp4)
- [Held-out raw results](../results/phase4/held_out/)

## [Phase 5 - Mixed actuator dynamics](phase5/README.md)

![Conceptual linear actuator crank linkage](phase5/study_guide/figures/d_crank.png)

![Analytical knee model](phase5/figures/p5b_model.png)

*Hardware-inspired conceptual linkage and model curves, not measured walking results or a specific commercial actuator. The geometry and force–speed model are conceptual; walking results are shown separately below.*

![Final held-out evaluation](phase5/figures/p5c_final.png)

*Measured final evaluation, with training seeds shown individually. H2 at 10 Hz, H3 and H4 were inconclusive; see the report for the secondary tests.*

- [Slow versus fast hips at 10 Hz](phase5/videos/hips_slow_vs_hips_fast_10hz.mp4)
- [Linear knees at half torque](phase5/videos/linear_knees_half_torque.mp4)
- [One joint group versus all joints slow at 6 Hz](phase5/videos/one_group_vs_all_slow_6hz.mp4)
- [Narrated project summary](phase5/videos/telos_summary_narrated.mp4) / [captions](phase5/videos/telos_summary_narrated.srt)
- [All figures](phase5/figures/) | [Phase 5 report](phase5/report/Phase5_Report.md) | [Frozen protocol](phase5/PROTOCOL.md).

---

All original figure and video paths are retained. [Navigation asset builder](assets/readme/build_navigation_assets.py) generates only the small phase-card previews and silent loop from existing assets; it does not run simulations.
