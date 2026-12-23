# Phase 1 visuals

Pictures and videos of the Phase 1 SAC walking baseline. All are rendered from the saved policies on the CPU simulator, with deterministic actions on development seeds. Every number in a caption comes from [`media_manifest.json`](media_manifest.json) or the [report](report/Phase1_Report.md).

## Videos

GitHub does not play MP4 files inline. Click a file to open it, then use the download button.

| Video | What it shows |
|---|---|
| [four_policies_side_by_side.mp4](videos/four_policies_side_by_side.mp4) | Our three final policies and SB3 seed 1, same start, 15 s real time. All four stay up; ours walk at 1.2, 0.8 and 1.2 m/s, SB3 at 1.4 m/s |
| [seed0_closeup.mp4](videos/seed0_closeup.mp4) | The reference policy (ours, seed 0), close tracking camera, 15 s |
| [bandwidth_20hz_vs_6hz.mp4](videos/bandwidth_20hz_vs_6hz.mp4) | The reference policy with actuators limited to 20 Hz (keeps walking) vs 6 Hz (falls after 2.8 s). The first look at Phase 2 |

Earlier clips (GIFs, play inline):

**SB3 SAC, seed 0, 3M steps (the CPU reference, E004)**

![SB3 SAC seed 0 after 3M steps](videos/E004_sb3_sac_s0_3M_seed1000.gif)

**First JAX SAC run on the GPU, seed 0, 2.96M steps (E013)**

![First JAX SAC run](videos/E013_jax_sac_s0_2.96M_seed1000.gif)

**Brax PPO on Brax's own humanoid (E008).** An infrastructure test only, not part of the baseline.

![Brax PPO skipping gait](videos/E008_brax_ppo_50m_seed1000.gif)

## The final policies

![Our three final policies and SB3 at t = 9 s](figures/four_policies_snapshot.png)

![Reference policy walking, 8 frames 0.15 s apart](figures/gait_filmstrip_seed0.png)

![Reference policy from the side, front and above](figures/seed0_front_side.png)

## Key plots

**Training survival:** frozen baseline (3 seeds) vs SB3 (2 seeds)

![Survival during training](figures/phase1_survival_seeds.png)

**Actuator bandwidth (E028):** every policy falls when its motors respond slower than about 6–10 Hz

![Actuator bandwidth](figures/phase1_bandwidth.png)

**Saturation around falls (E026)**

![Saturation around falls](figures/e026_saturation_aligned.png)

**Gait quality of every policy (E026)**

![Gait quality](figures/e026_gait_quality.png)

**CPU vs MJX simulator agreement**

![Cross-simulator agreement](figures/cross_sim.png)

All 31 Phase 1 figures are in [figures/](figures/), and the report explains each one.
