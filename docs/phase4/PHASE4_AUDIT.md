# Were the original Phase 4 objectives completed?

Checked 2026-12-26 against outline Rev 0.3 (objective O4, hypothesis H3, Gate 4, the evaluation protocol and the deliverables), using saved files only. No new episodes.

**Verdict: the core comparison is done. Two parts are not: a fully held-out test, and the publication deliverables.** Phase 5's final test closes the first. The second remains as closing work after Phase 5.

| Outline requirement | Evidence | Status |
|---|---|---|
| Robust vs nominal comparison (O4) | E3: 18 policies, 22 bandwidths, 100 start states, 39,600 episodes (`results/followup/e3/`) | Done |
| Matched training budgets | The `config.json` files of 15 runs differ only in seed, bandwidth settings and logging intervals (evaluation and checkpoint frequency). All ran 3,008,000 steps | Done |
| Matched evaluation | Same start states, simulator and episode length for every policy | Done |
| At least three training seeds | Five for ideal, 3-200 Hz, and 3-200 Hz + 25% ideal; three for 3-30 Hz; one or two for fixed bandwidths (disclosed) | Done |
| Untouched start states | E3 used 100 new ones, once | Done |
| **Held-out actuator conditions** | E3 added nine bandwidths never tested before, but eight lie inside the 3-200 Hz training range. Outside it: 2 and 2.5 Hz, where no policy reaches walking success. Pure delay and single slow joint groups were run on development start states, seeds 0-2 only, and never for the 25% design | **Partly** |
| Trade-off with nominal performance (H3) | Ideal-motor bar (95% survival and 1 m/s): 3 of 5 ideal, 2 of 5 for 3-200 Hz, 3 of 5 with the 25% share | Done |
| Require survival **and** forward progress | Added by E1 and E3 as combined success. The original Phase 3 report led with survival | Done late |
| Negative results reported (Gate 4) | Follow-up E2, the failed A3 bar, corrections section of the Phase 3 report | Done |
| Repository, configs, data, scripts | In git; exceptions in `docs/NOT_IN_GIT.md` | Done |
| **Integrated technical report** | One report per phase; no single report across phases | **Open** |
| **Narrated demonstration video** | Silent clips only | **Open** |

## What the main result looks like with walking success as the measure

Combined success = survives 15 s and averages at least 1 m/s. Mean over 8, 6, 5 and 4 Hz, seeds 0 to 4, from `results/followup/e3/summary.json`:

| Trained with | Ideal motors | 4-8 Hz |
|---|---|---|
| ideal motors | 99 / 0 / 95 / 94 / 96% | 0 / 0 / 0 / 0 / 0% |
| random 3-200 Hz | 98 / 65 / 92 / 86 / 100% | 81 / 54 / 0 / 81 / 80% |
| 3-200 Hz + 25% ideal | 100 / 0 / 96 / 97 / 77% | 29 / 0 / 18 / 0 / 8% |

So the benefit of randomized training holds under the stricter measure for four of five 3-200 Hz seeds. Seed 2 stays upright but shuffles. Two policies (ideal seed 1 and 25%-ideal seed 1) never reach 1 m/s even with ideal motors.

## Consequence

Phase 5 can be the final **experimental** phase. Its final test (heterogeneous bandwidth and knee limits, on untouched start states) supplies the missing held-out conditions. The integrated report and narrated video are then the remaining Phase 4 deliverables.
