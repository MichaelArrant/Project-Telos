# Results

Measured results of every experiment: evaluations, benchmarks, validation and analysis outputs, as JSON (per-episode records plus summaries).

- `sanity/`: E001 evaluation sanity checks.
- `mjx/`: E006 MJX benchmarks; E009 environment validation and cross-simulator evaluations.
- `sac_validation/`: E010–E011 SAC verification (SB3 comparison, Pendulum, diagnostics).
- `stage2/`: E013 onward, including every CPU checkpoint evaluation, `eval50/` (E020), `heldout/` (E015, E021), `falls/` and `gait/` (E024, E026), `bandwidth/` (E028) and `validation/` (E030, the one-time final validation).
- `videos/`: early GIFs; the Phase 1 videos are in `docs/phase1/videos/`.

The index of all raw data, with Excel-ready summaries, is `docs/phase1/raw_data/README.md`. Experiment details are in `docs/EXPERIMENT_LOG.md`.
