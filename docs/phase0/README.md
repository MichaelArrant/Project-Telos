# Phase 0: Mathematics study

**Status:** in progress, as a separate study (Michael, with ChatGPT). Content will be added here.

**Scope (from the [project outline](../Project_Telos_Outline_Rev_0.3.pdf)):**
- the mathematics of Soft Actor-Critic: maximum-entropy RL, soft Q-learning, the tanh-Gaussian policy and its log-probability correction, and automatic temperature tuning;
- the control theory and physical dynamics behind actuator bandwidth (first-order response, the −3 dB point, step response);
- reading the closest technical work.

Phase 0 runs alongside Phase 1, not before it.

**Related material already in the repository:**
- the outline's reading list (page 8);
- [literature notes](../notes/);
- the SAC math unit tests in [tests/test_sac_math.py](../../tests/test_sac_math.py), which check the tanh correction, Bellman targets and temperature gradient against hand calculations.
