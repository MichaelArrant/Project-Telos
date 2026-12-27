# Phase 4: Evaluation

**Status:** complete (Dec 27, 2026).

**Question (outline objective O4):** is training under actuator limits more robust on held-out conditions, with matched budgets, and what does it cost?

**Answer:** clearly against slow motors, the fault it practised. Against new kinds of fault (pure delay, one slow joint group) the preset rule gives **inconclusive**: large gains for some training seeds, losses for others.

![Held-out delay and slow joint groups](figures/p4_held_out.png)

| Material | Link |
|---|---|
| Report | [PDF](report/Phase4_Report.pdf) · [Markdown](report/Phase4_Report.md) |
| Study guide | [PDF, 26 slides](study_guide/Telos_Phase4_Study_Guide.pdf) |
| Audit of the original objectives | [PHASE4_AUDIT.md](PHASE4_AUDIT.md) |
| Protocol, frozen before the run | [HELD_OUT_PROTOCOL.md](HELD_OUT_PROTOCOL.md) |
| Raw data, every episode | [results/phase4/held_out](../../results/phase4/held_out/) |
| Clips | [15 ms delay](videos/delay_15ms.mp4) · [one slow joint group](videos/one_slow_group_6hz.mp4) |
| Side-by-side clip, all motors at 6 Hz | [locomotion_6hz_comparison.mp4](videos/locomotion_6hz_comparison.mp4). **A representative example, not an aggregate result:** one episode per policy (training seed 0, start state 3000, chosen before rendering). Aggregate walking success at 6 Hz over 100 start states (E3), training seeds 0 to 4: ideal-motor training 0 / 0 / 0 / 0 / 0%, random 3–200 Hz 91 / 68 / 0 / 88 / 96% |
| Bandwidth comparison with five training seeds (E3) | [Phase 3 follow-up](../phase3/FOLLOWUP_2026-12-24.md) |

Reproduce: `python experiments/phase5/sweep.py phase4`, then `analyze.py phase4` and `figures.py phase4` in the same folder.
