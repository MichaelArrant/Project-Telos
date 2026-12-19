# Project Telos - 2027

![Concept illustration of humanoid locomotion and actuator-response dynamics](docs/assets/banner.jpg)

**Learning Robust Humanoid Locomotion Under Non-Ideal Actuator Dynamics**

Independent research by Michael Arrant. **Status: research design / preliminary planning.** No Telos training results or measured robustness improvements have been established.

## Research question

How do finite actuator dynamics affect the stability of reinforcement-learning-based humanoid locomotion, and can training under these constraints improve robustness without materially sacrificing nominal performance?

The project combines humanoid robot simulation, Soft Actor-Critic (SAC), control theory, physical dynamics, and quantitative validation. The core experimental variable is actuator bandwidth: how quickly an actuator can respond to a command.

[**Preliminary project outline (PDF)**](docs/Project_Telos_Outline_Rev_0.3.pdf) — the original planning document, not a completed technical report. Its filename is Rev 0.3; the internal document headers say Rev 0.2.

## Planned research roadmap

1. **Establish the baseline:** study SAC mathematics, verify the MuJoCo environment and train a reproducible nominal locomotion policy.
2. **Model the actuator response:** validate the finite-bandwidth model and characterize locomotion failures as the response slows.
3. **Investigate robust training:** select a constraint-aware training method based on baseline evidence; initially investigate dynamics randomization.
4. **Evaluate trade-offs:** compare nominal and held-out actuator conditions using matched budgets and repeated trials. Report both improvements and failures.

## Scope

One simulated humanoid, flat-ground forward locomotion, and model-free SAC. Latency and individual-joint sensitivity are optional extensions only after the core investigation. Learned world models are a possible future research direction, not a capability of the initial study. No physical deployment or safety claims.

## Repository structure

- [Documents](docs/) — research outline and future technical documentation.
- [Source code](src/) — reserved for simulation, learning, and actuator-model implementation.
- [Configuration](configs/) — reserved for versioned experiment settings.
- [Experiments](experiments/) — reserved for training and evaluation workflows.
- [Results](results/) — reserved for measured evidence, plots, and summaries.

No implementation, checkpoints or experimental data are included at this initial repository milestone.
