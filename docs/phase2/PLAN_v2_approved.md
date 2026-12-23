# Phase 2 plan, approved version (D012, 2026-12-22)

Michael reviewed the draft ([PLAN_v1_draft.md](PLAN_v1_draft.md)) with ChatGPT and approved Stages 2A–2C with these conditions, recorded verbatim in substance:

1. Stages 2A, 2B and 2C only. All policy weights stay frozen; the original reward function is retained.
2. Exact first-order actuator model at the 3 ms physics step, with the policy command held constant over the five substeps. Verify against MuJoCo's native `filterexact`, explicitly accounting for activation timing and the `actearly` setting. No unintended extra delay.
3. Validate the analytical step response, magnitude response, phase response and discretized response. Distinguish the physics sampling frequency (333 Hz) from the policy update frequency (66.7 Hz). Include oscilloscope-style plots of commanded input vs realized activation and torque.
4. Activation starts at zero in the primary experiments. A separate warm-start diagnostic is allowed if startup falls dominate.
5. Filter the scaled actuator command (MuJoCo `ctrl`, ±0.4) before the existing actuator transmission (gear). The reward is still computed from the commanded action. Realized actuation is logged separately. No independent torque limits yet.
6. A 13-bandwidth sweep over all six frozen policies, with matched development seeds: 50 per cell, increased to 100 near the survival transition by a predeclared rule. Report confidence intervals and bandwidth thresholds without forcing monotonicity. Distinguish evaluation-seed uncertainty from training-seed variability.
7. Correct the joint groups: Humanoid-v5 has no independently actuated ankle joints. Its 17 actuators are abdomen y/z/x, hip x/z/y and knee on each leg, and shoulder 1/2 and elbow on each arm.
8. Investigate saturation, tracking error, command frequency content, and startup vs mid-walk failures. Correlations are evidence of possible mechanisms, not proof. Extra command smoothing adds another dynamic constraint and is not an isolated test of vibration, so that diagnostic is dropped.
9. Stage 2D (training under the filter) moves entirely to Phase 3. Failure to learn at a bandwidth would not establish physical infeasibility.
10. The optional pure-delay and joint-group experiments are deferred until the core bandwidth results are reviewed.
11. Preserve all raw data, configurations, verification tests, plots, representative successful and failed videos, and the final PDF and Markdown report. Reserve separate untouched validation conditions for later phases.

**Process:** a brief checkpoint to Michael after the actuator-model verification (2A). Stop before any new policy training.
