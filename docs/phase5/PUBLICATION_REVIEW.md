# Phase 5 publication review — 2026-12-28

Reviewed the completed Phase 5 branch against the frozen protocol, episode files, summary tables, model checks and research documentation before integrating it into main.

## Independent checks

- Recomputed the saved results without rerunning held-out simulations. Audited 157,150 episode records: 154,150 valid (including the separate 20,800-episode time-step comparison) and 3,000 invalid records retained from four faulty 5B conditions. Recomputed all 495 summary rows (219 for 5A, 240 for 5B, 36 for 5C), both walking thresholds and the protocol verdicts.
- Verified the 5A selection rule used for the 5C joint-group conditions, the separation of Sets F and R, H1 Shapley attribution, H2–H4 verdicts and the retraining trigger. See [audit script](../../experiments/phase5/audit_saved_results.py).
- Reran the development-only verification checks V1–V8 and V11 locally. V10 is reported by V7; its chatter count was zero. All of these checks reported PASS. V9 was not rerun: its original failure remains documented. Its amended time-step comparison was audited from already saved records, with a maximum shift of 3.62 percentage points.
- Rebuilt and rendered the two reports (7 and 4 pages) and the 47-slide study guide; checked the updated documentation links. All four MP4 files decoded without errors; checked the supplied narration captions, not a full real-time playback review.

## Publication decision

Ready to publish as a completed simulated evaluation with limitations. H1 supported; H2 (10 Hz), H3 and H4 (1 m/s) inconclusive; secondary H2 (6 Hz) and H4 (0.75 m/s) supported. The invalidated evidence and original failed V9 check are preserved. Clarified the limits of generalizing hip/arm sensitivity, linear-knee gearing, and force–speed power matching. No new training, new 5C tests or reserved-start reuse was performed. The retraining trigger is not approval to train a new policy.
