# Phase 3 one-time validation protocol

Written 2026-12-24 about 03:05 Central, **before** any episode on these seeds was run. Commit history is the evidence.

- **Seeds:** 100 new ones, `numpy.random.default_rng(20261224).choice(pool, 100, replace=False)`, where pool is 100000-999999 without the Phase 1 set in `docs/VALIDATION_SEEDS.md`. Never used before.
- **Candidates (12, all reported):** the nine randomized-training policies (3-30 Hz, 3-200 Hz, 3-200 Hz with 25% ideal episodes; training seeds 0-2) and the three ideal-motor references (ours s0-s2). The fixed-bandwidth policies are not included: they fail with ideal motors.
- **Cells:** the same 13 test bandwidths as the development sweep, CPU simulator, deterministic actions, 15 s.
- **Read-out, fixed now:** A2 (slow-side f_c50 below ours s0's by more than both bootstrap intervals) and A3 (ideal-motor survival at least 95% and survivor speed at least 1.0 m/s), per training seed. A method "passes" a criterion only if all three of its seeds do.
- **Once only.** No retraining, retuning or re-selection after seeing the results in Phase 3.

```
100960 102034 103185 107868 109298 111466 122168 152269 153763 168147
174173 184171 184615 186370 190157 208500 223832 232346 241173 248147
270677 279386 279429 304707 307212 313771 321841 322629 343139 345712
372445 407625 415510 423804 429476 430095 430611 435534 445656 476527
482520 487056 491905 493696 497620 504960 505183 506849 517102 529315
530104 531791 559058 560503 585002 586669 598077 633544 655422 684664
697859 710453 712183 715848 718792 724510 732476 733918 736595 745581
749301 751831 759559 764321 790657 805760 807298 817837 835448 839256
850219 862715 876170 879231 881929 905595 915704 921580 922085 928545
938962 940167 943033 944746 949840 954309 956510 984876 993883 993919
```
