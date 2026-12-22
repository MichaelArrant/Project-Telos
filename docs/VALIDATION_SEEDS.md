# Final-validation seed set (reserved 2026-12-22, D008)

**Why:** Michael (2026-12-22) pointed out that held-out seeds 5000–5049 have been looked at (E015, E021), and those results influenced development. So they no longer count as untouched. They are now **development seeds**: free to use for diagnosis.

**New untouched set:** 100 reset seeds, drawn once with `numpy.random.default_rng(20261222).choice(np.arange(100000, 1000000), 100, replace=False)` and sorted. The range 100000–999999 does not overlap any seed used before. Those were training seeds 0–2, dev 1000–1009, 2000–2049 (E020) and 5000–5049.

```
114355 117221 136251 148589 154413 157899 161494 191352 222604 231376 231892 237687 249130 253486 270535 278789 284373 285404 289505 306931 310445 326006 348454 367873 385919 400101 431688 436938 451000 464336 464473 473737 478742 484053 485344 503487 507811 518403 518735 527066 534957 536220 536538 540019 542345 545746 549815 551402 557398 572186 583181 610236 617278 620944 636806 647240 650840 651295 654046 654853 674010 674406 688506 696960 701460 710417 730489 740870 757356 767324 774303 787025 791091 799989 805887 811553 814373 814582 831855 846879 861679 866344 868709 890531 892987 896897 899333 908061 909586 917380 937691 938864 958777 963244 963486 967186 977776 985622 986781 994506
```

**Rules:**
1. No script or experiment uses these seeds until the Phase 1 baseline is frozen, *and* Michael has reviewed it and agreed to run final validation.
2. Run them once per frozen candidate. Report every candidate that was run, not just the best.
3. Diagnosis (gait, falls, saturation) uses dev seeds 1000–1009, 2000–2049 and 5000–5049.
4. If this set is ever used for anything else, record it in EXPERIMENT_LOG and draw a new set.
