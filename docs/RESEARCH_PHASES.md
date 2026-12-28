# Research phases

[Project home](../README.md) | [Visual gallery](VISUALS.md) | [Documentation center](README.md)

Select a phase to explore its research question, methods, results, technical reports, study guides and supporting evidence.

- **Phase 0 — Mathematical foundations:** ongoing study of the mathematics behind Soft Actor-Critic and control systems.
- **Phases 1–4 — Locomotion and actuator robustness:** establish the baseline, characterize actuator lag, train under randomized bandwidth, and evaluate transfer on held-out conditions.
- **Phase 5 — Hardware-aware follow-on investigation:** examine unequal joint bandwidths and simplified knee mechanics using the frozen policies. Evaluation is complete; additional retraining is not approved.

<table>
<tr>
<td width="33%" valign="top" align="center"><a href="phase0/README.md"><img src="assets/readme/phase0_concept.jpg" alt="Concept illustration of the SAC entropy-regularized value term and a probability distribution" width="100%"><br><b>Phase 0 - Mathematical foundations</b></a><br>Study in progress<br><sub>SAC theory and worked examples</sub></td>
<td width="33%" valign="top" align="center"><a href="phase1/README.md"><img src="assets/readme/phase1_concept.jpg" alt="Concept illustration of a wireframe humanoid walking gait cycle" width="100%"><br><b>Phase 1 - Nominal locomotion</b></a><br>Complete<br><sub>Custom SAC baseline and training diagnostics</sub></td>
<td width="33%" valign="top" align="center"><a href="phase2/README.md"><img src="assets/readme/phase2_concept.jpg" alt="Concept illustration of a rotary motor and first-order torque response lag" width="100%"><br><b>Phase 2 - Actuator dynamics</b></a><br>Complete<br><sub>Verified lag model and failure analysis</sub></td>
</tr>
<tr>
<td width="33%" valign="top" align="center"><a href="phase3/README.md"><img src="assets/readme/phase3_concept.jpg" alt="Concept illustration of different actuator response speeds used during randomized training from 3 to 200 Hz" width="100%"><br><b>Phase 3 - Robust learning</b></a><br>Complete<br><sub>Bandwidth randomization and five-seed follow-up</sub></td>
<td width="33%" valign="top" align="center"><a href="phase4/README.md"><img src="assets/readme/phase4_concept.jpg" alt="Concept illustration of command delay and a slow joint in held-out tests" width="100%"><br><b>Phase 4 - Held-out validation</b></a><br>Complete<br><sub>Transfer, matched budgets and performance trade-offs</sub></td>
<td width="33%" valign="top" align="center"><a href="phase5/README.md"><img src="assets/readme/phase5_concept.jpg" alt="Concept illustration of joint-specific actuator dynamics and a knee linkage" width="100%"><br><b>Phase 5 - Mixed actuator dynamics</b></a><br>Complete<br><sub>Heterogeneous bandwidth and mechanical knee limits</sub></td>
</tr>
</table>

*All six phase thumbnails are AI-generated conceptual illustrations, not measured data, actual MuJoCo output or physical hardware. The linked phase pages contain the research evidence.*
