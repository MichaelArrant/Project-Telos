"""The words of the Phase 1 study guide. Edit here, then rerun build_guide.py.

A slide: lesson number, title, body (list of blocks), optional figure, layout, and "look it up" source files.
Block types: "text" | ("ul", [...]) | ("ol", [...]) | ("eq", mathtext) | ("code", text) |
             ("table", rows, column_fractions) | (callout_kind, text). Callout kinds are in build_guide.KINDS.
"""

LESSONS = {
    0: ("Start here", "#17263a"),
    1: ("MuJoCo and the humanoid", "#0f7a55"),
    2: ("What the robot senses and commands", "#1f5fae"),
    3: ("The learning loop and reward", "#4a3aa7"),
    4: ("SAC from zero", "#8a2f7a"),
    5: ("The software stack", "#56616f"),
    6: ("Our code and parallel training", "#1f5fae"),
    7: ("Experiments on CPU and GPU", "#b06a00"),
    8: ("Instability and every change we made", "#b3372f"),
    9: ("Gait analysis", "#0f7a55"),
    10: ("Metrics, seeds and reading plots", "#4a3aa7"),
    11: ("Limits and open questions", "#17263a"),
    12: ("Answers", "#56616f"),
}

SLIDES = []
ANSWERS = []
LOG = ("experiment log", "docs/EXPERIMENT_LOG.md")
REPORT = ("Phase 1 report", "docs/phase1/report/Phase1_Report.md")
SAC = ("sac.py", "src/telos_sac/sac.py")
TRAIN = ("train.py", "src/telos_sac/train.py")
ENV = ("telos_humanoid_mjx.py", "experiments/mjx/telos_humanoid_mjx.py")
P0 = "docs/phase0/Project_Telos_SAC_Study_Guide_Phase_0_Sections_1_and_2.pdf"


def p0(label, page):
    return (f"Phase 0 {label} (p. {page})", f"{P0}#page={page}")


def slide(lesson, title, body=None, **kw):
    SLIDES.append(dict(lesson=lesson, title=title, body=body or [], **kw))


def check(lesson, questions, answers):
    """A knowledge-check slide now; its answers go to the appendix."""
    slide(lesson, f"Knowledge check {lesson}: explain it in your own words",
          ["Answer aloud or on paper <b>before</b> opening the answers at the back. If you can only recognise "
           "the answer when you see it, go back one lesson.", ("ol", questions),
           "<font color='#566679'>Answers: Lesson 12, at the end of the guide.</font>"], wide=True)
    ANSWERS.append((lesson, answers))


# =================================================================== 0
slide(0, "What this guide is for", [
    "Phase 1 asked one question: <b>can we build a simulated humanoid that walks reliably, with ideal motors, "
    "using our own implementation of Soft Actor-Critic (SAC)?</b> Everything later in Telos is measured "
    "against that walker.",
    "By the end you should be able to:",
    ("ul", ["say what the robot senses, what it commands and how it is rewarded;",
            "draw the SAC training loop and name what each network does;",
            "explain why training was unsteady, what we changed and what the evidence shows;",
            "read our plots without being misled by them."]),
    ("key", "Result in one line: our three final policies survive <b>99%</b> of 15-second trials on 100 start "
            "states they had never seen, and walk at 0.8 to 1.2 m/s. They are less steady <i>during</i> training "
            "than the standard library we compare with, and their walk looks stiff and jittery."),
], wide=True, src=[REPORT])

slide(0, "The whole project on one page", [
    ("table", [["Word", "Plain meaning"],
               ["Simulator", "A program that computes how the body moves, step by step"],
               ["Policy", "The function that looks at the robot's state and chooses motor commands"],
               ["Transition", "One remembered experience: state, action, reward, next state"],
               ["Training", "Repeatedly adjusting network numbers using stored transitions"],
               ["Evaluation", "Testing a frozen policy, with no learning, on fixed starting conditions"],
               ["Seed", "A number that fixes the random choices, so a run can be identified or repeated"]],
     [0.18, 0.82]),
    "Follow the arrows once now. Every lesson zooms in on one box.",
], fig="d_big", layout="top", fig_h=200)

slide(0, "Symbols you will meet", [
    ("table", [["Symbol", "Read it as", "Meaning"],
               ["s, s'", "state, next state", "what the policy sees now, and one step later"],
               ["a", "action", "17 numbers, each between −1 and 1"],
               ["u", "command", "what MuJoCo receives: u = 0.4 a"],
               ["z", "raw action", "the network's number before squashing: a = tanh(z)"],
               ["r", "reward", "one number scoring the step"],
               ["d", "terminated", "1 if the humanoid fell, otherwise 0"],
               ["γ", "gamma", "discount: how much the future counts (0.99)"],
               ["π, θ", "policy, theta", "the policy and the adjustable numbers inside it"],
               ["Q, ϕ", "Q-value, phi", "predicted long-run score, and the critic's numbers"],
               ["α", "alpha", "temperature: how much randomness is worth (not the learning rate)"],
               ["μ, σ, ε", "mean, std, noise", "centre and width of the action distribution; random draw"],
               ["τ", "tau", "how fast the target critics follow the critics (0.005)"],
               ["E[ ]", "expected value", "average over the randomness"]], [0.1, 0.18, 0.72]),
    "These follow your Phase 0 glossary. One warning: our code calls the raw action <font name='DVM'>u</font>; "
    "Phase 0 and this guide call it <b>z</b>.",
], wide=True, src=[p0("glossary", 22), ("distributions.py", "src/telos_sac/distributions.py")])

# =================================================================== 1
slide(1, "MuJoCo: a physics calculator", [
    "<b>MuJoCo</b> is a physics engine. You give it a model of a body (masses, joints, motors, floor) and the "
    "current motor commands. It returns where everything is a tiny moment later.",
    "Each tiny moment it has to work out:",
    ("ul", ["gravity pulling on every body part;",
            "the torque each motor adds at its joint;",
            "contact forces wherever the body touches the floor or itself;",
            "the new positions and velocities that result."]),
    "It knows nothing about walking or learning. It only answers: <i>given this situation and these commands, "
    "what happens next?</i>",
], fig="p_robot", split=0.45, src=[("Humanoid-v5 copy", "experiments/mjx/telos_humanoid_mjx.py")])

slide(1, "The body: Humanoid-v5", [
    "<b>Humanoid-v5</b> is a standard task from the Gymnasium library. We use it unchanged so our numbers can be "
    "compared with other work.",
    ("table", [["Property", "Value"], ["Total mass", "42 kg"], ["Moving body parts", "13"],
               ["Motors (actuators)", "17"], ["Position numbers (qpos)", "24"], ["Velocity numbers (qvel)", "23"]],
     [0.62, 0.38]),
    "A <b>joint</b> lets two parts rotate relative to each other. An <b>actuator</b> is the motor that drives a "
    "joint. The free-floating torso also has 6 ways to move that no motor controls: the robot can only move its "
    "centre by pushing on the floor.",
], fig="p_robot", split=0.45)

slide(1, "Two clocks: physics steps and control steps", [
    "The physics advances every <b>3 ms</b>. The policy only chooses a new command every <b>5th</b> physics step, "
    "so it acts about 67 times per second.",
    ("eq", r"\Delta t_{control}=5\times 0.003\,\mathrm{s}=0.015\,\mathrm{s},\qquad 1000\times 0.015=15\,\mathrm{s}"),
    "Everywhere in this guide, one <b>step</b> means one 15 ms control step, not one physics step.",
], fig="d_timing", layout="top", fig_h=170)

slide(1, "When an episode ends", [
    "An <b>episode</b> is one attempt from a standing start. The start is nudged by tiny random amounts "
    "(up to ±0.01 on each position and velocity), which is what a <i>start seed</i> fixes.",
    ("table", [["How it ends", "Rule", "Name", "What learning does"],
               ["The robot falls", "torso height leaves 1.0 to 2.0 m", "<b>terminated</b>",
                "nothing good follows: future value is zero"],
               ["Time runs out", "1,000 steps reached", "<b>truncated</b>",
                "the walk could have continued: keep the future value"]], [0.17, 0.3, 0.14, 0.39]),
    "Mixing these two up is a classic bug. It would teach the robot that reaching 15 seconds is as bad as "
    "falling. Our replay buffer stores them separately.",
    ("key", "<b>Survival</b> in every table of this project means: the share of evaluation episodes that reached "
            "the full 1,000 steps without terminating."),
], wide=True, src=[("replay.py", "src/telos_sac/replay.py"), ("envs.py", "src/telos_sac/envs.py")])

check(1, [
    "The policy runs 67 times per second but the physics runs 333 times per second. What happens to the command "
    "between two policy decisions?",
    "A policy stands perfectly still for 1,000 steps. Is it terminated, truncated, or neither? Does it count as "
    "surviving, and does that make it a good walker?",
    "Why can the robot not move its torso forward by motor torque alone?",
], [
    "It is held constant for all 5 physics steps (with ideal motors).",
    "Truncated. It counts as survived, but its speed is zero, so it fails the 1 m/s walking bar. Survival alone "
    "does not measure walking.",
    "Motors only create torques between parts of the body. To move the whole body's centre, the robot needs an "
    "outside force, which here comes from the floor through foot contact.",
])

# =================================================================== 2
slide(2, "The observation: 348 numbers", [
    "At every step the policy receives a flat list of 348 numbers. It never sees a picture. The list is built from "
    "six blocks of simulator quantities, always in this order.",
    ("eq", r"348=22+23+130+78+17+78"),
], fig="p_obs_layout", layout="top", fig_h=215, src=[ENV])

slide(2, "What each block means", [
    ("table", [["Block", "Size", "What it tells the policy", "Everyday version"],
               ["qpos[2:]", "22", "torso height and orientation, and every joint angle", "Am I upright? How bent am I?"],
               ["qvel", "23", "how fast the torso and each joint are moving", "Which way am I toppling?"],
               ["cinert", "130", "mass and inertia of the 13 body parts, 10 numbers each", "How is my weight spread?"],
               ["cvel", "78", "linear and angular velocity of the 13 parts, 6 each", "How is each limb moving?"],
               ["qfrc_actuator", "17", "force each motor is applying at its joint", "How hard am I pushing?"],
               ["cfrc_ext", "78", "outside (contact) force on the 13 parts, 6 each", "What am I touching?"]],
     [0.15, 0.07, 0.46, 0.32]),
    "Two things are left out on purpose: the absolute x and y position (the first 2 numbers of qpos). Walking "
    "should work the same wherever you are on the floor.",
    "A detail that matters in Phase 2: <b>qfrc_actuator</b> is the force actually applied, so the policy can "
    "partly feel a sluggish motor even though nobody tells it the motor's speed.",
], wide=True, src=[ENV])

slide(2, "The numbers have very different sizes", [
    "Over one walking episode of our reference policy, joint positions stay near 1, motor forces reach about 120 "
    "and contact forces reach thousands.",
    ("real", "In this one episode 13 of the 130 cinert entries and 66 of the 78 contact entries hardly changed at "
             "all (most body parts never touch anything while walking)."),
    "A network treats a change of 1 the same in every input unless it learns otherwise. This is why "
    "<b>observation normalisation</b> (rescaling each input to a similar size) is popular, and why our first "
    "attempt at it could go wrong (Lesson 8, pilot P1).",
], fig="p_obs_scale", src=[("extract_examples.py", "docs/phase1/study_guide/extract_examples.py")])

slide(2, "The action: 17 motor commands", [
    ("table", [["Motors", "Joints", "Gear"], ["3", "abdomen (bend, twist, lean)", "100"],
               ["2 × 2", "hip: sideways and twist", "100"], ["2", "hip: forward and back", "300"],
               ["2", "knee", "200"], ["2 × 3", "shoulders (2) and elbow", "25"]], [0.18, 0.62, 0.2]),
    "The policy outputs a in (−1, 1). The simulator receives u = 0.4 a. The joint torque is the gear times u.",
    ("eq", r"\mathrm{torque}=\mathrm{gear}\times u,\qquad u=0.4\,a"),
    ("real", "A knee command a = 1 means u = 0.4 and a torque of 200 × 0.4 = 80 N·m. A forward hip can reach "
             "120 N·m, an elbow only 10 N·m."),
    "These are <b>torque</b> commands: the policy says how hard to push, not which angle to go to.",
], fig="p_robot", split=0.48)

slide(2, "Squashing and saturation", [
    "A network can output any number. Motors cannot. So the raw number z is squashed:",
    ("eq", r"a=\tanh(z)\ \in(-1,\,1)"),
    "When |z| is large, a sits next to ±1. The command is <b>saturated</b>: the motor is at full strength.",
    "The orange curve is the slope. Near saturation it is almost zero, so changing z barely changes a. "
    "Gradients through a flat region are tiny, and a saturated policy is slow to correct itself.",
    ("key", "Saturation became the clearest measurable difference between our early policies and the reference "
            "library. Keep this picture in mind for Lesson 8."),
], fig="p_tanh", src=[("distributions.py", "src/telos_sac/distributions.py")])

check(2, [
    "The policy is never told its x position. Give one reason that is good for walking, and one thing it could "
    "not learn because of it.",
    "z jumps from 4 to 8. Roughly how much does the motor command change, and why does this matter for learning?",
    "An elbow and a knee both receive a = 0.5. Compute both torques.",
    "Which observation block would change first if a foot landed harder, and which if a motor became sluggish?",
], [
    "Good: the same walking behaviour works anywhere. It could not learn to walk to, or stop at, a particular spot.",
    "Almost nothing: tanh(4) = 0.9993 and tanh(8) is about 1.0000. The slope is near zero, so the learner gets "
    "little signal about which way to move z.",
    "u = 0.2 for both. Elbow: 25 × 0.2 = 5 N·m. Knee: 200 × 0.2 = 40 N·m.",
    "cfrc_ext for the landing; qfrc_actuator for the sluggish motor.",
])

# =================================================================== 3
slide(3, "The loop: state, action, reward, next state", [
    "Reinforcement learning repeats one exchange. The policy sees s, sends a; the world answers with r and s'. "
    "Nobody shows the robot how to walk: it only gets the score.",
    ("eq", r"(s_t,\,a_t,\,r_t,\,s_{t+1},\,d_t)\qquad\mathrm{= one\ transition}"),
], fig="d_loop", layout="top", fig_h=250, src=[("envs.py", "src/telos_sac/envs.py")])

slide(3, "The reward", [
    ("eq", r"r = 5\cdot\mathrm{upright} + 1.25\,v_x - 0.1\sum_i u_i^2 - \min\!\left(5\times10^{-7}\sum F^2,\ 10\right)"),
    ("table", [["Term", "Meaning", "Encourages"],
               ["5 × upright", "upright = 1 while torso height is inside 1.0 to 2.0 m", "do not fall"],
               ["1.25 × v<sub>x</sub>", "forward speed of the centre of mass, m/s", "walk forward"],
               ["−0.1 Σ u²", "sum of squared commands", "do not waste effort"],
               ["contact cost", "squared contact forces F, capped at 10", "do not slam into things"]],
     [0.18, 0.56, 0.26]),
    ("real", "Reference policy, seed 1000, step 300: 5.00 (upright) + 1.63 (speed 1.30 m/s) − 0.16 (control) "
             "− 0.08 (contact) = <b>6.39</b>."),
    "Note what is <b>not</b> there: nothing about smooth motion, bent knees, symmetry or looking human.",
], wide=True, src=[ENV])

slide(3, "Where the reward comes from during a walk", [
    "One full episode of the reference policy.",
    ("ul", ["The upright bonus is a flat 5: it is the largest part.",
            "The forward term climbs from 0 to about 1.6 as the robot gets going.",
            "Control cost is small.",
            "Contact cost spikes at hard landings."]),
    ("confirmed", "A policy that only stands still collects about 5,000 of the roughly 6,100 points a walker "
                  "gets. Our first 1M-step run did almost exactly that: 0.63 m/s, about 90% of its return from "
                  "standing."),
], fig="p_reward", split=0.36, src=[LOG])

slide(3, "Return and discounting", [
    "The policy should not maximise this step's reward, but the total from now on, counting the near future "
    "more than the far future.",
    ("eq", r"G_t=r_t+\gamma r_{t+1}+\gamma^2 r_{t+2}+\cdots,\qquad\gamma=0.99"),
    ("example", "Reward of exactly 5 on every step, forever: G = 5 / (1 − 0.99) = <b>500</b>."),
    "So values near 500 to 600 in our critic plots are expected, and most of that is the bonus for staying "
    "upright. Forward speed adds comparatively little, which helps explain why <b>balance is learned long "
    "before speed</b>.",
    "γ = 0.99 also sets a horizon: after about 1 second of simulated time a reward counts half.",
], fig="p_gamma", src=[p0("2.1 soft Bellman", 9)])

check(3, [
    "Policy A: 6 reward per step, falls after 200 steps. Policy B: 5 per step, never falls. Without discounting, "
    "which scores higher over 1,000 steps?",
    "Why is a fall so costly even though the reward function has no explicit fall penalty?",
    "Someone says the reward teaches a natural human walk. Which terms would you point to, and what is missing?",
], [
    "A: 6 × 200 = 1,200. B: 5 × 1,000 = 5,000. B wins by far.",
    "Termination removes every future reward. Losing the stream of +5 (about 500 discounted) is the penalty.",
    "Only forward speed, effort and contact force. Nothing rewards smoothness, knee bend, left-right symmetry or "
    "rhythm, so none of those can be expected.",
])

# =================================================================== 4
slide(4, "Three jobs, five networks", [
    "SAC trains several neural networks. A <b>neural network</b> here is a chain of multiply-add steps with "
    "adjustable numbers (weights); training nudges them to reduce an error.",
    ("table", [["Network", "Question it answers", "Used when acting?"],
               ["1 actor π<sub>θ</sub>", "given this state, what action should I try?", "<b>yes</b>"],
               ["2 critics Q<sub>ϕ1</sub>, Q<sub>ϕ2</sub>", "how good is this action in this state, in the long run?",
                "no, training only"],
               ["2 target critics", "slow copies of the critics, used to build stable learning targets",
                "no, training only"]], [0.26, 0.55, 0.19]),
    "The finished walker is <b>only the actor</b>: a file of about 0.6 MB. The other four networks are scaffolding.",
    "This lesson gives the shape of SAC. The derivations are in your Phase 0 guide; each slide links the section.",
], wide=True, src=[SAC, p0("2.10 recap", 21)])

slide(4, "The actor network", [
    "Two hidden layers of 256 units. <b>ReLU</b> means: replace negative values with zero.",
    "It does not output one action. For each of the 17 motors it outputs a centre μ and a width σ (as log σ).",
    "Training: draw noise ε, form z = μ + σε, squash. Testing: no noise, a = tanh(μ).",
    ("real", "Weights: 348×256+256 = 89,344, then 65,792, then two heads of 4,369. About 164,000 numbers."),
], fig="d_actor", split=0.36, src=[("nets.py", "src/telos_sac/nets.py"), p0("2.6 Gaussian policy", 14)])

slide(4, "The critic networks", [
    "A critic takes a state <b>and</b> an action and returns one number: the predicted discounted return.",
    "There are two, started differently. Their errors differ, and SAC uses the <b>smaller</b> answer.",
    ("eq", r"Q_{min}(s,a)=\min\left(Q_{\phi_1}(s,a),\,Q_{\phi_2}(s,a)\right)"),
    ("example", "Critic 1 says 540, critic 2 says 520. SAC believes 520."),
    "Why: the actor hunts for actions the critic rates highly, so it finds the critic's optimistic mistakes. "
    "Taking the minimum pushes back.",
], fig="d_critic", split=0.38, src=[p0("2.3 twin Q", 11)])

slide(4, "What makes SAC “soft”: entropy", [
    "Ordinary RL maximises reward. SAC also pays the policy for staying <b>uncertain</b>, measured by entropy.",
    ("eq", r"J=\mathbb{E}\left[\sum_t \gamma^t\left(r_t+\alpha\,\mathcal{H}(\pi(\cdot|s_t))\right)\right],\qquad \mathcal{H}=\mathbb{E}[-\log\pi(a|s)]"),
    "High entropy: actions are spread out, the robot explores. Low entropy: actions are nearly fixed.",
    "α sets the exchange rate between reward and entropy. It is adjusted automatically to hold entropy near a "
    "<b>target</b>. The library default, which we use, is minus the number of motors: <b>−17</b>.",
    "Entropy of a continuous action can be negative. −17 simply means “quite concentrated”.",
    ("key", "If entropy is above target, α falls (randomness is over-supplied). If below, α rises."),
], wide=True, src=[p0("1.1 to 1.4", 3), p0("2.9 temperature", 19)])

slide(4, "The learning target for the critics", [
    "We do not know the true long-run score. SAC builds an estimate from one real step plus the target critics' "
    "opinion of what comes next.",
    ("eq", r"y=r+\gamma\,(1-d)\left(\min_i \bar{Q}_i(s',a')-\alpha\log\pi(a'|s')\right),\qquad a'\sim\pi(\cdot|s')"),
    ("eq", r"L_Q=\frac{1}{2}\sum_{i=1}^{2}\mathrm{mean}\left(Q_{\phi_i}(s,a)-y\right)^2"),
    ("example", "r = 5.9, minimum target Q = 520, α = 0.015, log π = 17.<br/>"
                "Soft value = 520 − 0.015 × 17 = 519.745.<br/>"
                "y = 5.9 + 0.99 × 519.745 = <b>520.45</b>. If the robot had fallen (d = 1), y = 5.9 only."),
    "Both critics are nudged so their answer for (s, a) moves toward y. y is treated as fixed while doing it.",
], wide=True, src=[SAC, p0("2.5 critic loss", 13)])

slide(4, "The actor update and the two slow parts", [
    "The actor is nudged toward actions the critics like, while keeping entropy.",
    ("eq", r"L_\pi=\mathrm{mean}\left(\alpha\log\pi(\tilde{a}|s)-Q_{min}(s,\tilde{a})\right)"),
    "The noise trick z = μ + σε lets the error signal flow from the critic back into μ and σ.",
    ("eq", r"\bar\phi\leftarrow\tau\phi+(1-\tau)\bar\phi,\qquad\tau=0.005"),
    ("example", "Critic weight 1.00, target 0.00. After one update the target is 0.005; after about 138 updates it "
                "is halfway."),
], fig="d_update", split=0.42, src=[SAC, p0("2.4, 2.7, 2.8", 12)])

slide(4, "One detail that changes the objective: the tanh correction", [
    "Squashing z into a changes probability densities, so log π needs a correction:",
    ("eq", r"\log\pi(a|s)=\log\mathcal{N}(z;\mu,\sigma)-\sum_{j=1}^{17}\log(1-a_j^2)"),
    "The reference library adds 0.000001 inside the log to avoid log 0. That small number <b>caps</b> the "
    "correction at about 13.8 per motor.",
    ("got", "Our first update-by-update comparison <b>failed</b> (actor gradients differed by 0.00026). We had used "
            "the exact formula. Switching to the library's form brought every value within 0.00002."),
    "Consequence: in both implementations, fully saturated actions are penalised less than the exact math would.",
], fig="p_logp", split=0.5, src=[("distributions.py", "src/telos_sac/distributions.py"), p0("2.8 tanh", 18)])

slide(4, "One gradient update, in order", [
    ("ol", ["Take a random batch of 256 transitions from the replay buffer.",
            "Ask the actor for actions at s; compute log π.",
            "Adjust α toward the entropy target (the old α is used in the steps below).",
            "Compute target y with the actor at s' and the target critics.",
            "Move both critics toward y.",
            "Move the actor, using the <i>updated</i> critics.",
            "Move the target critics 0.5% of the way toward the critics."]),
    "A <b>gradient</b> says which way to change each weight to reduce a loss. The <b>learning rate</b> (0.0003) "
    "sets the step size. <b>Adam</b> is the rule that applies it.",
    ("key", "Our code follows the library's order exactly, so the two can be compared number by number."),
], wide=True, src=[SAC, ("tests", "tests/test_sac_math.py")])

slide(4, "Our fixed settings", [
    ("table", [["Setting", "Value", "What it controls", "Phase 0"],
               ["hidden layers", "256, 256", "size of each network", "2.6"],
               ["learning rate", "0.0003", "size of each nudge (actor, critics, α)", "1.3"],
               ["batch size", "256", "transitions averaged in one update", "2.2"],
               ["replay capacity", "1,000,000", "how much past experience is kept", "2.2"],
               ["γ", "0.99", "weight of the future", "2.1"],
               ["τ", "0.005", "speed of the target critics", "2.4"],
               ["starting α", "1.0", "initial value of randomness", "2.9"],
               ["target entropy", "−17", "how random the policy is asked to stay", "2.9"],
               ["random warm-up", "10,000 transitions", "fill the buffer before learning", "2.2"]],
     [0.22, 0.18, 0.48, 0.12]),
    "These are the library's defaults. We kept them so that any difference could be traced to our changes.",
], wide=True, src=[("frozen config", "configs/phase1_frozen_baseline.json"), p0("guide", 1)])

check(4, [
    "A critic predicts 600 at the start state, but the discounted reward actually collected is 500. Name the "
    "likely direction of the error and the design feature meant to limit it.",
    "Recompute y with r = 6.4, minimum target Q = 500, α = 0.02, log π = 17, not fallen. Then with fallen.",
    "Entropy has been −25 for many updates with target −17. What does α do, and what should happen to the actions?",
    "Which networks could you delete after training and still run the robot? Why were they needed?",
], [
    "Overestimation; taking the minimum of two critics (and slow target copies) is meant to limit it. Note the "
    "comparison is imperfect: Q is for the noisy policy, the test run is noise-free.",
    "Soft value = 500 − 0.34 = 499.66; y = 6.4 + 0.99 × 499.66 = 501.06. Fallen: y = 6.4.",
    "Entropy is below target, so α rises, rewarding randomness more; actions should spread out.",
    "Both critics and both target critics. They only exist to tell the actor which way to improve.",
])

# =================================================================== 5
slide(5, "Who does what", [
    ("table", [["Name", "What it is", "Role in Telos"],
               ["MuJoCo", "physics engine written for the CPU", "the reference physics"],
               ["Gymnasium", "a standard interface plus ready-made tasks", "defines Humanoid-v5 (rules, reward)"],
               ["MJX", "MuJoCo's physics rewritten so it runs on a GPU", "steps 256 humanoids at once"],
               ["JAX", "array library that computes gradients and compiles to GPU code",
                "our SAC and our environment are written in it"],
               ["PyTorch", "another array and neural network library", "used by the reference SAC"],
               ["Stable-Baselines3 (SB3)", "a widely used library of RL algorithms, built on PyTorch",
                "the yardstick we compare with"]], [0.23, 0.45, 0.32]),
    "A <b>CPU</b> does a few things very fast, one after another. A <b>GPU</b> does thousands of similar things at "
    "the same time, but each one may be slow to start.",
], wide=True, src=[("requirements", "requirements-lock.txt"), ("environment records", "configs/environment_freeze/wsl_telos_mjx.txt")])

slide(5, "Two paths to the same task", [
    "Left: the trusted standard. Right: our fast version. The same model file and the same rules must produce the "
    "same task, or a comparison means nothing.",
], fig="d_stack", layout="top", fig_h=300, src=[ENV])

slide(5, "How we checked the GPU copy of the task", [
    ("why", "SB3 cannot train on MJX, and Gymnasium's humanoid cannot run on MJX as it is. So we rewrote the "
            "task. A rewrite can differ silently."),
    ("got", "<b>Step by step:</b> observations, rewards and termination matched Gymnasium to single-precision "
            "accuracy.<br/><b>With a policy:</b> an expert trained on the CPU scored 100% and 2.88 m/s on MJX, "
            "against 100% and 2.86 m/s on the CPU."),
    ("table", [["Known difference", "CPU", "GPU"], ["Contact solver", "PGS, 50 iterations", "Newton, 4 iterations"],
               ["Simulator version", "MuJoCo 4.2.0", "MuJoCo / MJX 3.17.0"]], [0.34, 0.33, 0.33]),
    ("confirmed", "Policies perform about the same on both (speed within 0.03 m/s on 50 held-out starts). A "
                  "policy on the edge of falling can differ: one scored 36% on CPU and 52% on MJX."),
], wide=True, src=[("validate_mjx_env.py", "experiments/mjx/validate_mjx_env.py"), LOG])

check(5, [
    "If our MJX environment had a wrong reward, which of the two checks above would be more likely to reveal it?",
    "Why keep a CPU evaluation at all when training is on the GPU?",
    "“Our code is faster, therefore our algorithm is better.” What is wrong with this sentence?",
], [
    "The step-by-step comparison, which compares rewards directly. A policy can still walk well under a wrong reward.",
    "It is the standard simulator others use, it is where SB3 is measured, and it catches GPU-specific mistakes.",
    "Speed comes from running many copies in parallel on a GPU. It says nothing about the quality or stability of "
    "what is learned; in fact ours was less steady.",
])

# =================================================================== 6
slide(6, "The files that make up our SAC", [
    ("table", [["File", "What is in it", "Lines"],
               ["src/telos_sac/nets.py", "actor and critic layers, written out by hand", "69"],
               ["src/telos_sac/distributions.py", "noise, tanh, log π", "48"],
               ["src/telos_sac/sac.py", "settings, the three losses, one update", "187"],
               ["src/telos_sac/replay.py", "the replay buffer on the GPU", "39"],
               ["src/telos_sac/envs.py", "many environments at once, time limit, auto-reset", "94"],
               ["src/telos_sac/train.py", "the training loop, logs, checkpoints", "445"],
               ["experiments/mjx/telos_humanoid_mjx.py", "Humanoid-v5 on MJX", "~180"]], [0.4, 0.5, 0.1]),
    "About a thousand lines in total. Suggested reading order: replay, envs, nets, distributions, sac, train.",
], wide=True, src=[("src/", "src/README.md"), SAC, TRAIN])

slide(6, "Decision: write our own SAC in JAX", [
    ("why", "SB3 cannot use MJX. Understanding SAC deeply is also a stated goal (decision D002)."),
    ("expected", "Same learning behaviour as SB3 for the same settings, many times faster."),
    ("got", "About 1 to 1.7 hours per 3-million-step run, against 13.4 hours. Early learning matched. Late in "
            "training it was less steady (Lesson 8)."),
], right_body=[
    "“It learns something” is not proof that code is right. We checked in three layers:",
    ("ol", ["<b>Unit tests</b> of each formula: log π, targets including the time limit, temperature, target "
            "copy, buffer, reset.",
            "<b>Update-by-update match with SB3:</b> same weights, batches and noise, 3 updates.",
            "<b>A small task:</b> Pendulum solved on 3 of 3 seeds within 4,000 steps."]),
    ("notshown", "A 3-update match does not show the two behave identically over millions of updates."),
], src=[("tests", "tests/test_sac_math.py"), ("compare with SB3", "tests/reference/compare.py")])

slide(6, "One policy, 256 humanoids", [
    "There is only <b>one</b> actor. All 256 humanoids are copies of the body in different situations, each asking "
    "the same network what to do, each with its own noise.",
    "One <b>vector step</b> moves all 256 forward by 15 ms. Their transitions all go into one buffer.",
    "This is not 256 robots learning separately, and not 256 training runs.",
], fig="d_parallel", layout="top", fig_h=260, src=[TRAIN])

slide(6, "The replay buffer", [
    "A table of the last 1,000,000 transitions. New ones overwrite the oldest. Updates draw random rows, so "
    "one batch mixes many different moments and many versions of the policy.",
    "SAC can do this because it is <b>off-policy</b>: it may learn from actions an older policy chose.",
    ("real", "Each row is 348 + 17 + 1 + 348 + 2 = 716 numbers of 4 bytes. A million rows is about <b>2.9 GB</b>, "
             "on a graphics card with 8 GB."),
    ("example", "A batch of 256 from 1,000,000 rows gives any one row a 1 in 3,900 chance per update. Over the "
                "million updates it stays in the buffer, it is used about 256 times on average."),
], wide=True, src=[("replay.py", "src/telos_sac/replay.py"), p0("2.2 replay", 10)])

slide(6, "Counting words: steps, batches, updates, ratio", [
    ("table", [["Term", "Meaning", "In our final runs"],
               ["environment step", "one transition from one humanoid", "3,008,000"],
               ["vector step", "one step of all copies together", "11,750"],
               ["gradient update", "one run of the 7-step recipe in Lesson 4", "about 3 million"],
               ["batch size", "rows used in one update", "256"],
               ["update-to-data ratio (UTD)", "updates per new transition", "1"],
               ["burst", "updates done back to back before acting again", "256"],
               ["checkpoint", "saved copy of the actor", "every ~50,000 steps"]], [0.27, 0.48, 0.25]),
    ("key", "Two different 256s: the <b>batch</b> (rows per update) and the <b>number of humanoids</b>. They are "
            "equal by choice, not by rule."),
], wide=True, src=[TRAIN])

slide(6, "Decision: 256 humanoids, not thousands", [
    ("why", "The goal was speed with the same ratio of learning to data as SB3 (UTD 1)."),
    ("expected", "The learner manages about 700 to 1,700 updates per second, so it is the limit. More copies than "
                 "that can use would only add unused data."),
    ("got", "About 950 to 1,030 transitions per second in training, about 16 times SB3's 62."),
    ("notshown", "256 was chosen as a middle value without a clean re-measurement; the benchmark was cut short to "
                 "start training. It was not tuned."),
], fig="repo:docs/phase1/figures/mjx_scaling.png", split=0.36, src=[LOG])

slide(6, "What parallel training changes, even with the same ratio", [
    "SB3: one humanoid, act, store 1, update once, act with the newer policy.",
    "Ours: 256 humanoids act with <b>the same</b> policy, store 256 together, then 256 updates in a row.",
    ("ul", ["Fresh data arrives in large clumps from a single policy version.",
            "A bad policy can write 256 bad transitions at once.",
            "The buffer fills with many short, early-episode pieces."]),
    ("key", "Same ratio does not mean same learning. This is the root of the next two lessons."),
], right_body=[
    ("table", [["", "SB3", "Ours"], ["Humanoids", "1", "256"], ["New rows per policy version", "1", "256"],
               ["Updates per row", "1", "1"], ["Updates per action round", "1", "256"],
               ["Hardware for physics", "CPU", "GPU"]], [0.56, 0.2, 0.24]),
], src=[("parallelism note", "docs/notes/2026-12-22_parallelism_question.md")])

slide(6, "Engineering problem: fitting it in 8 GB", [
    ("why", "A buffer kept on the GPU avoids slow copying between CPU and GPU."),
    ("expected", "2.9 GB of buffer plus small networks fits easily."),
    ("got", "Three launches failed in a row. (1) The compiled function held input <i>and</i> output copies of the "
            "buffer. (2) Two identical zero arrays shared memory, which JAX refuses to reuse in place. (3) An "
            "if-statement inside the compiled code made another full copy."),
    "Fixes: tell JAX to reuse the buffer in place (“donation”), copy the accidental duplicates, and replace the "
    "branch with a select. A Pendulum run gave identical numbers before and after.",
    ("confirmed", "Lesson: in JAX, keep large state donated and out of branches. It recurred in E027, which led to "
                  "a new rule: test new code with a full-size buffer before a long launch."),
], wide=True, src=[LOG, TRAIN])

check(6, [
    "With 32 humanoids and UTD 1, how many updates follow each vector step? How many vector steps make 3 million "
    "transitions?",
    "Why would an on-policy method not be allowed to reuse a row about 256 times over a million updates?",
    "A friend says 256 humanoids means 256 times more learning per second. Correct them using the two counts.",
    "After 3 million steps, which experiences are still in the buffer?",
], [
    "32 updates; 3,000,000 / 32 = 93,750 vector steps.",
    "Its update rule assumes data came from the current policy. SAC's critic target samples the next action from "
    "the current policy, so old rows remain usable.",
    "Data arrives faster, but updates per transition are still 1. The learner, not the simulator, sets the pace.",
    "Only the most recent 1,000,000. The early stumbling has been overwritten.",
])

# =================================================================== 7
slide(7, "The road in one table", [
    ("table", [["Experiments", "Question", "Outcome"],
               ["E001", "Is the evaluation itself trustworthy?", "yes: repeats give identical numbers"],
               ["E003 to E005", "Can SB3 learn to walk on this PC?", "not in 1M steps; yes in 3M (13.4 h)"],
               ["E006 to E009", "Can the GPU simulate this body faithfully?", "yes, after fixing a blow-up"],
               ["E010 to E012", "Is our SAC correct, and does it run?", "yes, after matching SB3 and 3 memory fixes"],
               ["E013 to E027", "Why is ours less steady, and what helps?", "Lesson 8"],
               ["E028", "Do walkers cope with slow motors?", "no: the start of Phase 2"],
               ["E029, E030", "Is the frozen recipe good on unseen starts?", "99% survival"]], [0.18, 0.46, 0.36]),
    "Every change from E013 on had a pass or fail rule written <b>before</b> the run. That stops us from moving "
    "the bar after seeing the result.",
], wide=True, src=[LOG, REPORT])

slide(7, "CPU first: the yardstick (E001 to E003)", [
    ("why", "Before building anything, we needed a trusted way to score a policy and a known-good result."),
    ("got", "Zero torque falls within 40 steps, random torque within 20, a pretrained expert survives at 2.86 m/s."),
    ("expected", "SB3 trained for 1M steps (3.5 h) would walk."),
    ("got", "It stood and shuffled at 0.63 m/s. About 90% of its return was the upright bonus."),
    "Reasoning used: the speed score was still rising and published curves reach about 1.2 m/s near 2M steps, so "
    "the likely cause was <b>too little training</b>, not a bug.",
], wide=True, src=[("evaluate.py", "experiments/evaluate.py"), LOG])

slide(7, "SB3 at 3 million steps (E004, E005)", [
    ("got", "Both seeds reach 100% survival at the final checkpoint, at 1.16 and 1.46 m/s."),
    ("ol", ["Even the trusted library has bad checkpoints. So we never judge a run by its best one.",
            "Below the dotted line (1 m/s), the robot is up but too slow.",
            "Both seeds first meet the walking bar at 1.65M steps: speed comes late."]),
    "Cost: 13.4 hours per seed. That is why there are only two SB3 seeds.",
], fig="e_sb3", split=0.3, src=[("seed 0 evals", "runs/sac_nominal_s0_3m/evals.csv"), ("seed 1 evals", "runs/sac_nominal_s1_3m/evals.csv")])

slide(7, "Moving to the GPU: the first failure (E006)", [
    ("why", "SB3 does about 60 to 80 steps per second on one humanoid; at most 5 or 6 runs fit on this PC."),
    ("expected", "The same body model would run on MJX, thousands at a time."),
    ("got", "35 to 39% of the copies blew up to NaN (“not a number”, meaning the arithmetic broke)."),
    "Tried: renormalising the orientation numbers. No effect. Raising the contact solver from 1 to 4 iterations "
    "removed every NaN.",
    ("confirmed", "Cause: this body touches itself in many places, and one solver iteration cannot resolve those "
                  "contacts. Fix kept for all GPU work."),
    "Speed afterwards: 5,400 steps per second with 256 copies, 18,400 with 8,192.",
], wide=True, src=[("diag_nan.py", "experiments/mjx/diag_nan.py"), LOG])

slide(7, "Two smoke tests and a trap (E007 to E011)", [
    "<b>Brax PPO</b> (a different algorithm and a simplified humanoid) reached 4.4 to 4.6 m/s in 15 minutes.",
    ("got", "Too good to trust, so we rendered it and measured it independently: a real but odd skipping gait on "
            "an easier body. Infrastructure test only; SAC stayed the main algorithm."),
    "<b>Same seed, different result</b> on the GPU: some sums are done in a varying order.",
    ("why", "We switched on the GPU's “deterministic” flag to make runs repeatable."),
    ("got", "Every humanoid episode then lasted 1 step with a NaN reward. A side-by-side test with and without the "
            "flag showed the flag itself breaks MJX physics in this version."),
    ("key", "So GPU humanoid runs are repeatable only statistically, across seeds, not bit for bit."),
], wide=True, src=[("diag_det_flag_nan.py", "experiments/mjx/diag_det_flag_nan.py"), LOG])

slide(7, "An efficiency decision: evaluate on the CPU (E029)", [
    ("why", "Testing on the GPU during training took about 42% of each run: 10 episodes of 1,000 one-at-a-time "
            "steps is exactly what a GPU is bad at."),
    ("expected", "Saving checkpoints and testing them on the CPU alongside training would give the same answers "
                 "without slowing the learner."),
    ("got", "A run fell from 1.7 h to 1.0 h. CPU and GPU scores of the same checkpoints agreed: 91% against 89% "
            "late survival."),
    ("confirmed", "Training itself is unaffected: the test never touches the training random numbers."),
], wide=True, src=[("cpu_eval_watcher.py", "experiments/cpu_eval_watcher.py"), ("compute log", "docs/COMPUTE_LOG.md")])

check(7, [
    "E003 failed to walk. What evidence pointed to “too little training” instead of “broken code”?",
    "Why was rendering the PPO video a useful step even though the number was already logged?",
    "A flag promises reproducibility and the results turn to NaN. What experiment isolates the cause?",
], [
    "Speed reward was still rising at 1M, the evaluation was verified on an expert, and published curves walk only "
    "after about 2M steps.",
    "A number can be right for the wrong reason (odd body, odd gait). Seeing it showed what 4.4 m/s actually was.",
    "Run the identical small script with and only with the flag changed, with no policy or wrapper involved.",
])

# =================================================================== 8
slide(8, "The problem: ours learned fast, then kept slipping (E013)", [
    ("expected", "Three seeds on the GPU with SB3's settings would look like SB3."),
    ("got", "Walking at about 1 m/s on all three, 8 times faster in wall time. But late in training only 2, 5 and "
            "4 of the last 10 checkpoints passed (SB3: 8 and 9)."),
    ("ol", ["Early learning matches SB3.",
            "Later, our curves swing while SB3's stay high."]),
    "Lines are averages of the last 5 checkpoints; single checkpoints swing even more.",
], fig="e_e013", src=[("our runs", "runs/sac_jax_hum_base_s0/evals.csv"), LOG])

slide(8, "Method: rule out explanations one at a time", [
    ("table", [["Possible explanation", "Test", "Finding"],
               ["The noise-free test action is brittle", "E016: play bad checkpoints with and without noise",
                "no: bad either way"],
               ["Our α is 3 times too low", "compare at the <i>same</i> step",
                "no: our first comparison was wrong"],
               ["The code has a bug", "E017: our learner fed like SB3 (1 humanoid, CPU)",
                "behaves like SB3, within 10% return"],
               ["10 episodes is just noisy", "E020: 50 new starts per checkpoint",
                "no: 78% against 95%, gap is real"],
               ["The simulators differ", "E015, E021: same policies on both",
                "no: agree closely"],
               ["Too many humanoids at once", "E014: 32 instead of 256", "helps about halfway"]],
     [0.32, 0.42, 0.26]),
    ("notshown", "E017 used one seed, 1M steps and a lenient bar (71% against SB3's 84 and 88%). It makes a large "
                 "code bug unlikely; it does not prove there is none. Late training was never tested with 1 humanoid."),
], wide=True, src=[("eval50.py", "experiments/eval50.py"), ("diag_stoch_vs_det.py", "experiments/diag_stoch_vs_det.py"), LOG])

slide(8, "Is it the number of humanoids? (E014, E027)", [
    ("why", "Going from 1 to 256 changes two things at once: how many <i>different bodies</i> feed the buffer and "
            "how many updates happen in a <i>burst</i>."),
    ("expected", "E027 (32 humanoids, bursts of 256) would separate them: ≤59% survival would blame the burst, "
                 "≥65% the humanoid count."),
    ("got", "32 and burst 32: 71%. 32 and burst 256: 67%. 256: about 46%."),
    ("hypothesis", "The number of simultaneous humanoids matters more than the burst. One seed each, only 2 points "
                   "past the cut, so it is weak evidence. <i>Why</i> more humanoids hurt is unknown."),
], fig="e_envs", src=[("E027 run", "runs/sac_jax_hum_env32_burst256_s0/evals.csv"), LOG])

slide(8, "Saturation: what we saw", [
    ("real", "Final policies on CPU, before the penalty fix: ours held 30 to 47% of commands at the limit; SB3 13 to 18%."),
    "Some of our policies had raw values z around 10 to 28, far into the flat part of tanh.",
    "SB3 also saturates in mid-training, then backs off by 3M steps. Ours did not.",
    ("key", "Two ways to count, not to be mixed: the CPU test counts noise-free commands above 95% of the limit. "
            "The training log counts noisy batch actions above 99%."),
], fig="e_saturation", src=[("gait_analysis.py", "experiments/gait_analysis.py"), LOG])

slide(8, "Saturation before a fall: cause or symptom?", [
    ("confirmed", "In our 49 falls, saturation is already higher than in survivors 2 s before balance goes (0.44 "
                  "against 0.38) and reaches about 0.75 at the onset."),
], right_body=[
    ("notshown", "Coming first does not prove it causes the fall. Falls in the first 2 s after a start show no "
                 "such lead. SB3 had only 2 falls, so its panel is an anecdote."),
], fig="repo:docs/phase1/figures/e026_saturation_aligned.png", layout="top", fig_h=300,
    src=[("fall analysis note", "docs/notes/2026-12-22_falls_and_gait_quality.md")])

slide(8, "Change 1: cap the exploration width (E019, E022)", [
    ("why", "SB3 lets σ grow to e² ≈ 7.4. With 256 humanoids, one bad update could fill the buffer with near "
            "random, saturated actions. FastSAC, a published recipe, caps σ at 1."),
    ("expected", "Fewer collapses. Rule: survival must rise and passing checkpoints must not fall."),
    ("table", [["Late survival (1.5 to 3M)", "Seed 0", "Seed 1", "Seed 2"], ["without cap", "66%", "76%", "76%"],
               ["with cap", "80%", "87%", "85%"]], [0.46, 0.18, 0.18, 0.18]),
    ("got", "Rule met on seeds 0 and 1. <b>Failed</b> on seed 2 by one checkpoint (3 passes against 4). Kept, "
            "because survival rose on all three."),
], right_body=[
    "In code, one number: the largest allowed log σ goes from 2 to 0.",
    ("eq", r"\log\sigma\leftarrow\mathrm{clip}(\log\sigma,\,-20,\,0)\ \Rightarrow\ \sigma\leq 1"),
    ("notshown", "On seed 0 the cap also seemed to close the speed gap. Seed 1 did not repeat that. A single seed "
                 "can invent an effect."),
    ("hypothesis", "The flooding story explains why it helps. We never tested that mechanism directly."),
], src=[SAC, LOG])

slide(8, "Change 2: a small penalty on large raw values (E025)", [
    ("why", "To stop z drifting into the flat part of tanh. The original SAC code had this term; SB3 leaves it out."),
    ("eq", r"L_\pi\ \leftarrow\ L_\pi+10^{-3}\cdot\frac{1}{2}\left(\overline{\mu^2}+\overline{(\log\sigma)^2}\right)"),
    ("expected", "Against cap-only: survival above 80%, final saturation below 46%, at least 3 of 10 passes."),
    ("got", "89%, 20%, 6 of 10. Late speed dropped from 1.30 to 1.06 m/s."),
], right_body=[
    ("example", "Every μ = 3 and log σ = −1: penalty = 0.001 × 0.5 × (9 + 1) = 0.005. Small, but it keeps pulling "
                "toward zero on every update."),
    ("confirmed", "On this seed, an intervention that lowered saturation also lowered falls."),
    ("notshown", "One seed. The log σ half of the penalty also changes exploration, so the two effects are mixed."),
], src=[SAC, ("penalty note", "docs/notes/2026-12-22_mean_reg_penalty.md")])

slide(8, "The two changes on the learning curves", [
    ("ol", ["With the penalty, survival rises earlier: 82% against 55% in the 0.5 to 1M window."]),
    "Right panel: the share of <i>training</i> actions above 99% of the limit barely differs between runs, although "
    "the noise-free test saturation halved (46% to 20%).",
    ("key", "Same word, two measurements, different pictures. Always check how a metric is computed before you "
            "read a trend into it."),
], fig="e_fixes", layout="top", fig_h=270, src=[("E025 training log", "runs/sac_jax_hum_lsmax0_mreg_s0/progress.csv")])

slide(8, "A change that helped but was not adopted (E023)", [
    ("why", "Test whether the two partial fixes add up: the cap plus only 32 humanoids."),
    ("expected", "Reach SB3's level. Rule: survival at least 94% <i>and</i> speed at least 1.19 m/s."),
    ("got", "89% and 1.17 m/s, 6 of 10 passes. Missed both bars narrowly."),
    ("table", [["Seed 0, late window", "Survival", "Hours per run"], ["256 baseline", "66%", "~1.7"],
               ["256 + cap", "80%", "~1.7"], ["32 + cap", "89%", "2.7"], ["256 + cap + penalty", "89%", "1.7"]],
     [0.5, 0.22, 0.28]),
    "The penalty reached the same survival at the faster speed, so it was chosen. “32 humanoids <b>plus</b> the "
    "penalty” was never run.",
], wide=True, src=[LOG])

slide(8, "Change the approach: audit against the literature (D009)", [
    "Rather than keep probing parallelism, we compared our setup with three published recipes using data we "
    "already had.",
    ("ul", ["<b>Already right:</b> time-limit handling; action bounds (we command real torques).",
            "<b>Critic healthy:</b> predictions within 0 to 6% of the measured return.",
            "<b>Entropy:</b> pinned on the −17 target in every run.",
            "<b>Different:</b> they normalise observations and often target entropy 0."]),
    ("hypothesis", "A low entropy target is partly met by saturating: squashed actions near ±1 have very little "
                   "spread. Consistent with what we saw; not proven."),
], fig="e_training", layout="top", fig_h=200, src=[("audit note", "docs/notes/2026-12-22_literature_audit.md")])

slide(8, "Two pilots, both failed (D010)", [
    ("why", "Try each published idea cheaply (1M steps, one seed) before spending on full runs. Rule: at least "
            "85% survival over 0.5 to 1M. The reference had 82%."),
], right_body=[
    ("table", [["Pilot", "Change", "Survival"], ["P2", "target entropy 0, starting α 0.001", "36%"],
               ["P1", "observation normalisation", "35%"]], [0.14, 0.66, 0.2]),
], fig="e_pilots", layout="top", fig_h=265, src=[LOG, TRAIN])

slide(8, "What the failed pilots taught", [
    "<b>P2: entropy target 0</b>",
    ("expected", "Less saturation, steadier walking."),
    ("got", "Saturation fell to 7%, but survival collapsed and gait slowed."),
    ("confirmed", "Lower saturation alone is <b>not</b> enough for reliability."),
    ("hypothesis", "α settled about 10 times higher; with rewards of 5 to 6 per step the bonus may have kept the "
                   "policy too noisy. Two settings changed together, so we cannot say which mattered."),
], right_body=[
    "<b>P1: observation normalisation</b>",
    ("expected", "Inputs of similar size make learning easier."),
    ("got", "Faster walking (0.8 m/s) but wildly unstable; final checkpoint fell on all 10 starts."),
    ("hypothesis", "13 inputs barely vary; dividing by their tiny spread magnifies noise up to 100,000 times. "
                   "Not tested. A minimum spread would be the fix to try."),
    ("notshown", "Neither pilot shows the published idea is wrong, only that it failed as we implemented it, "
                 "on one seed, at 1M steps."),
], src=[LOG])

slide(8, "Every setting we changed, in one table", [
    ("table", [["Change", "From → to", "Why", "Result", "Kept?"],
               ["Contact solver iterations", "1 → 4", "NaN blow-ups", "fixed", "yes"],
               ["GPU determinism flag", "on → off", "broke physics", "fixed", "off"],
               ["tanh correction", "exact → SB3's", "match the yardstick", "match within 0.00002", "yes"],
               ["Humanoids", "256 → 32", "reduce clumped data", "steadier, 1.7× slower", "no"],
               ["Update burst (at 32)", "32 → 256", "separate two causes", "little effect", "no"],
               ["σ limit", "e² → 1", "stop wild exploration", "+9 to +14 points", "yes"],
               ["Penalty on μ, log σ", "0 → 0.001", "limit saturation", "89%, saturation halved", "yes"],
               ["Entropy target, start α", "−17, 1 → 0, 0.001", "published recipe", "36%", "no"],
               ["Observation normalising", "off → on", "published recipe", "35%", "no"]],
     [0.24, 0.17, 0.21, 0.26, 0.12]),
    "Everything else (learning rate, batch, buffer, γ, τ, network size) stayed at SB3's defaults throughout.",
], wide=True, src=[LOG])

slide(8, "The frozen recipe and its final test (E029, E030)", [
    "<b>Frozen:</b> SB3 settings + σ ≤ 1 + penalty 0.001, 256 humanoids, 3M steps.",
    ("table", [["", "Late survival 1.5 to 3M", "Late speed", "Last 10 passing"], ["ours s0", "91%", "1.07", "6"],
               ["ours s1", "81%", "0.71", "2"], ["ours s2", "83%", "0.89", "3"],
               ["SB3 s0 / s1", "95% / 94%", "1.19 / 1.27", "8 / 9"]], [0.28, 0.34, 0.2, 0.18]),
    ("got", "Still less steady than SB3 during training, even after the fixes."),
], fig="e_final", layout="top", fig_h=240, src=[("CPU evals", "runs/sac_jax_hum_lsmax0_mreg_s0/evals_cpu.csv"), REPORT])

check(8, [
    "Your run shows 100% survival at one checkpoint and 20% at the next. Name two things this does <b>not</b> tell "
    "you and one thing to do.",
    "Design the experiment that would separate “32 humanoids” from “bursts of 32” more convincingly than E027.",
    "P2 cut saturation from 26% to 7% yet survived less. What does that rule out, and what does it leave open?",
    "Why is a rule written before the run worth more than the same rule chosen afterwards? Give our example "
    "where the rule said no although the trend looked good.",
], [
    "It does not tell you the recipe is bad or which change caused it. Look at many checkpoints and several seeds, "
    "with more episodes each.",
    "Several seeds per arm, and add the missing cell: 256 humanoids with updates arranged like the 32 case.",
    "It rules out “reducing saturation is sufficient”. Saturation can still be one contributing cause.",
    "It cannot be bent to fit the outcome. E022: survival rose but one fewer checkpoint passed, so the verdict "
    "was “does not help”.",
])

# =================================================================== 9
slide(9, "What “gait” means", [
    "<b>Gait</b> is the repeating pattern of movement an animal or robot uses to travel: which foot goes where, "
    "when, and what the joints do in between.",
    "Walking, running, skipping and limping are different gaits. Two walkers can have the same speed and very "
    "different gaits.",
    "<b>Gait analysis</b> means measuring that pattern instead of judging it by eye. It answers:",
    ("ul", ["When is each foot on the ground?", "How much does each joint bend, and when?",
            "Do the left and right sides do the same job?", "Does the pattern repeat regularly?"]),
    ("key", "Survival and speed say <i>whether</i> the robot gets there. Gait says <i>how</i>. Our reward scores "
            "only the first."),
], wide=True)

slide(9, "One walking cycle", [
    "A <b>gait cycle</b> runs from one landing of a foot to the next landing of the <i>same</i> foot. It contains "
    "one step with each leg. Positions in the cycle are given in percent.",
    ("textbook", "The drawing and percentages are approximate textbook values for human walking."),
], fig="g_cycle", layout="top", fig_h=280)

slide(9, "Stance, swing and double support", [
    ("table", [["Term", "Meaning", "Typical human walking"],
               ["stance phase", "this foot is on the ground and carries weight", "about 60% of the cycle"],
               ["swing phase", "this foot is in the air, moving forward", "about 40%"],
               ["double support", "both feet down at once", "twice per cycle, about 20% in total"],
               ["flight phase", "both feet in the air", "never in walking; this is what running has"],
               ["cadence", "steps per minute", "roughly 100 to 120"]], [0.2, 0.5, 0.3]),
    "The cleanest dividing line between walking and running is the flight phase. Walking always keeps at least "
    "one foot down.",
    "Human numbers here are general background, not measured in this project. They are a reference for reading "
    "our plots, not a target the robot was trained toward.",
], wide=True)

slide(9, "Joint angles", [
    "A <b>joint angle</b> says how far a joint has rotated from a reference pose.",
    ("ul", ["<b>Knee:</b> 0° is straight. In our simulator more negative means more bent (limits −160° to −2°).",
            "<b>Hip (forward and back):</b> in this model, above 0 means the thigh is angled behind the torso, "
            "below 0 in front (limits −110° to +20°).",
            "Soft joint limits can be overshot slightly, so small positive knee values appear."]),
    "A human knee bends by roughly 60° to lift the foot clear during swing. Remember that number.",
], fig="g_joint", split=0.46, src=[ENV])

slide(9, "Our robot, frozen at eight moments", [
    "Side view over 0.54 s of the reference policy, with the measured foot contact under each time.",
    "Look for: how little the knees bend, how close the legs stay together, and the forward-held arms.",
], fig="g_frames", layout="top", fig_h=290, src=[("how these were made", "docs/phase1/study_guide/extract_examples.py")])

slide(9, "Foot contact over time: the footfall diagram", [
    "A coloured bar means that foot touches the floor. Read it left to right.",
    ("real", "One episode, seed 1000: right foot down 37% of the time, left 42%; <b>both 8%, neither 29%</b>; "
             "each foot changes between on and off about 14 to 16 times per second."),
], right_body=[
    ("notshown", "This is raw contact from one episode of one policy, and tiny bounces are counted. It suggests "
                 "quick tapping with airborne gaps rather than a textbook walk; it does not measure a clean gait "
                 "cycle. No earlier report quantified flight time for this policy."),
], fig="g_footfall", layout="top", fig_h=255, src=[("gait.json", "docs/phase1/study_guide/gait.json")])

slide(9, "Joint angles over time", [
    "Each curve is one joint over 3 seconds.",
    ("ol", ["The knees stay close to straight: a movement range near 20°, far less than the human 60° of swing.",
            "Small, fast wiggles sit on top of any rhythm.",
            "The left hip barely moves while the right hip does most of the swinging."]),
    ("notshown", "A regular cycle is hard to see. The strongest repeat we found in the right hip was weak."),
], fig="g_angles", split=0.34, src=[("gait.json", "docs/phase1/study_guide/gait.json")])

slide(9, "Symmetry", [
    "In healthy human walking the two sides do nearly the same thing, half a cycle apart. <b>Asymmetry</b> (a limp) "
    "shows up as different contact times, ranges or average angles.",
    ("real", "Same episode: contact 37% right against 42% left; knee range 22° against 16°; average hip angle "
             "17° against 21°."),
    ("hypothesis", "The policy leans more on one leg to push. The reward gives no reason to be symmetric, so "
                   "seeds can settle into lopsided habits. Measured here on one episode only."),
], fig="g_symmetry", layout="top", fig_h=215, src=[ENV])

slide(9, "The project's gait-quality measures", [
    ("table", [["Measure", "How to read it", "Higher means"],
               ["mean knee bend", "average over surviving episodes", "more bent, less stiff-legged"],
               ["knee range of motion", "5th to 95th percentile of knee angle", "bigger leg movements"],
               ["command energy above 5 Hz", "share of command variation faster than 5 cycles per second",
                "more vibration"],
               ["big command jumps", "change of over half the range in one 15 ms step", "jerkier"],
               ["foot on/off changes per second", "raw contact switching", "more chatter"],
               ["actions at the limit", "|u| above 95% of 0.4", "more saturation"],
               ["cost of transport", "mechanical power ÷ (weight × speed)", "less efficient"]], [0.3, 0.48, 0.22]),
    "A <b>frequency</b> of 5 Hz means five full back-and-forth cycles per second. A leisurely human step rhythm is "
    "about 2 per second, so much above 5 Hz is faster than any stepping.",
    "<b>Cost of transport</b> has no unit: energy used to carry each unit of weight over each metre.",
], wide=True, src=[("fall_gait_analysis.py", "experiments/fall_gait_analysis.py")])

slide(9, "Our gait-quality results (E026)", [
    ("confirmed", "Every policy, SB3 included, has knees bent only 2 to 8° on average, 70 to 90% of command energy "
                  "above 5 Hz and 22 to 36 foot on/off changes per second. The only clear group difference is "
                  "saturation."),
], fig="repo:docs/phase1/figures/e026_gait_quality.png", layout="top", fig_h=330,
    src=[("summary data", "results/stage2/falls/e026_summary.json")])

slide(9, "Reading that figure without fooling yourself", [
    ("ul", ["Each bar is <b>one trained policy</b>. Compare colour groups, not single bars.",
            "Only surviving episodes are included for the gait measures, so frequent fallers are flattered.",
            "If two groups overlap (knee bend, vibration, chatter, cost of transport), there is no shown "
            "difference.",
            "Where they do not overlap (actions at the limit: ours 20 to 41% here, SB3 13 to 16%), there is a "
            "difference worth explaining."]),
    ("hypothesis", "The stiff jitter comes from the reward having no smoothness term. It is supported by published "
                   "work (CAPS) and by SB3 showing it too, but we never added such a term to test it."),
    ("key", "Why it matters next: a policy that depends on very fast commands may suffer when motors are slow. "
            "That is the question Phase 2 opened."),
], wide=True, src=[("fall and gait note", "docs/notes/2026-12-22_falls_and_gait_quality.md")])

slide(9, "What a fall looks like in gait terms", [
    "Top: all 17 commands (solid red or blue = at a limit). Below: knees and hips, joint speeds, foot contacts "
    "and torso height. The dashed line is where balance starts to go. Left: ours. Right: SB3.",
    "In our example the commands flip between limits while the knees barely bend. SB3's example locks most motors "
    "at one limit late in the fall. <b>Two single episodes</b>: examples, not statistics.",
], fig="repo:docs/phase1/figures/e026_fall_examples.png", split=0.3,
    src=[("fall figure script", "reports/fall_figures.py")])

check(9, [
    "A robot travels at 1.3 m/s with both feet off the ground 29% of the time. Why should you hesitate to call it "
    "“walking”, and what would you measure to decide?",
    "Right foot down 37%, left 42%. Is this a limp? What more would you need?",
    "A plot shows knee range 14° for one of our policies and 31° for one SB3 policy. Can you conclude SB3 bends "
    "its knees more?",
    "Why might two policies with identical survival and speed behave very differently with slower motors?",
], [
    "Walking keeps a foot down; flight suggests running or hopping. But raw contact chatters, so first filter out "
    "tiny bounces, then measure flight and double support over many cycles, episodes and policies.",
    "Not from one episode. Repeat over many episodes and check joint ranges and timing on each side.",
    "No. Other bars of each group overlap; two hand-picked bars are not a group difference.",
    "They may rely on very different command speeds; fast bang-bang control needs fast motors.",
])

# =================================================================== 10
slide(10, "The measures and what each one hides", [
    ("table", [["Measure", "Definition", "What it can hide"],
               ["survival", "share of episodes lasting 1,000 steps", "standing still scores 100%"],
               ["speed", "distance ÷ time the episode lasted", "a short lunge before a fall can look fast"],
               ["return", "sum of rewards", "mostly the upright bonus"],
               ["pass", "100% survival <i>and</i> at least 1 m/s", "one fall or 0.01 m/s flips it"],
               ["saturation", "share of commands near the limit", "depends on the threshold and the noise"],
               ["late window", "average over checkpoints from 1.5M to 3M", "says nothing about the last policy"],
               ["final checkpoint", "the policy at 3M", "may be a lucky or unlucky moment"]], [0.18, 0.42, 0.4]),
    ("key", "Report at least survival <b>and</b> speed, over several checkpoints, with the number of episodes."),
], wide=True, src=[("evaluate.py", "experiments/evaluate.py")])

slide(10, "Three kinds of seeds", [
    ("table", [["Kind", "What it fixes", "Which numbers", "Rule"],
               ["training seed", "network start values and all training randomness", "0, 1, 2",
                "one seed is one independent attempt"],
               ["development seed", "the start pose of a test episode", "1000–1009, 2000–2049, 5000–5049",
                "may be looked at as often as we like"],
               ["held-out (reserved) seed", "start poses nobody has tuned on", "100 drawn at random",
                "used once, at the end"]], [0.21, 0.31, 0.22, 0.26]),
    "Analogy: development seeds are practice questions, reserved seeds are the sealed exam. Once a decision has "
    "been made using a set of seeds, that set is practice material.",
    "Seeds 5000–5049 started as held-out and were reclassified as development seeds after use.",
    ("notshown", "New test seeds check new <i>start poses</i> for the <b>same</b> trained policies. They say "
                 "nothing about how a fourth training run would turn out."),
], wide=True, src=[("seed rules", "docs/VALIDATION_SEEDS.md"), ("validation_seeds.py", "experiments/validation_seeds.py")])

slide(10, "How to read a learning curve", [
    ("ol", ["<b>Axes first.</b> Horizontal is experience (steps), not time: our 3M steps took 1 h, SB3's 13 h.",
            "<b>What is one point?</b> Here: 10 episodes of one checkpoint, so only 0, 10, 20 … 100% are possible.",
            "<b>Smoothing.</b> Averaging 5 checkpoints hides single collapses.",
            "<b>Which simulator, which policy?</b> Noise-free or noisy; CPU or GPU.",
            "<b>How many training seeds?</b> Two or three lines cannot pin down an average.",
            "<b>Compare at the same step.</b> We once compared α at different steps and got “3 times lower”."]),
], fig="e_final", layout="top", fig_h=210, src=[LOG])

slide(10, "Is the critic right? Reading a value plot", [
    "Blue: what the critic predicts for the start state. Orange: the discounted reward the noise-free policy then "
    "collects.",
    ("ul", ["Both settle near 500 to 550, the “stay upright forever” value.",
            "The orange line jumps more: it is measured, and falls show up as dips."]),
    ("confirmed", "No runaway overestimation: the critic stays close to what happens."),
    ("notshown", "Good value estimates for the start state do not guarantee good ones in rare, falling states."),
], fig="e_critic", src=[("E025 evals", "runs/sac_jax_hum_lsmax0_mreg_s0/evals.csv")])

slide(10, "The final validation and its uncertainty", [
    "Final checkpoints were fixed beforehand, then tested once on 100 reserved starts, on both simulators.",
    ("table", [["Policy", "CPU", "MJX", "m/s"], ["ours s0", "100%", "99%", "1.20"], ["ours s1", "100%", "100%", "0.82"],
               ["ours s2", "96%", "97%", "1.19"], ["SB3 s0", "94%", "96%", "1.07"], ["SB3 s1", "100%", "100%", "1.46"]],
     [0.37, 0.21, 0.21, 0.21]),
    "A <b>95% confidence interval</b> is a range of true values reasonably consistent with what was counted. "
    "100 out of 100 still allows a true rate near 96%.",
    ("notshown", "Our bars overlap SB3's: this does not show ours is better. It shows the final policies are "
                 "comparable."),
], fig="e_validation", split=0.45, src=[("results", "docs/phase1/raw_data/final_validation_e030.csv")])

slide(10, "First look past Phase 1: slow motors (E028)", [
    "No training. Each finished policy was tested with its commands passed through a simple low-pass filter. "
    "<b>Bandwidth</b> is how fast a motor can follow commands; lower is slower.",
    ("got", "20 Hz: mostly fine. 10 Hz: ours at 256 humanoids all fall, SB3 survives 40 to 80%. 6 Hz and below: "
            "everyone falls."),
    ("confirmed", "These nominal policies have little margin for slow motors."),
    ("notshown", "20 starts, a preliminary filter at the control rate. Phase 2 redid this properly."),
], fig="e_bandwidth", src=[("bandwidth data", "docs/phase1/raw_data/bandwidth_e028.csv")])

check(10, [
    "Seed 2's final checkpoint scored 70% on 10 development starts and 96% on 100 reserved ones. Explain without "
    "saying the policy improved.",
    "A policy passes 100 of 100. A colleague says it never falls. Respond.",
    "Why would choosing the best checkpoint using the reserved seeds ruin them?",
    "Which would reduce uncertainty about our <i>recipe</i> more: 1,000 test episodes of one policy, or 3 more "
    "training seeds?",
], [
    "Ten episodes is a very coarse sample; each counts 10 points, so chance alone gives large swings.",
    "The data allow a true failure rate of a few percent, and only for starts like these, ideal motors and this "
    "simulator.",
    "The score would then include luck you selected for. They would be development seeds, no longer a sealed exam.",
    "More training seeds: the variation between runs is what 1,000 episodes of one policy cannot see.",
])

# =================================================================== 11
slide(11, "What Phase 1 established, and what it did not", [
    ("confirmed", "Our SAC can learn to walk on three of three seeds, about 13 times faster per run than SB3 on "
                  "the CPU."),
    ("confirmed", "Final policies survive 96 to 100% of 100 unseen starts, on both simulators."),
    ("confirmed", "Every SAC policy tested here, SB3 included, moves stiffly and jitters."),
], right_body=[
    ("notshown", "Why many humanoids make training less steady."),
    ("notshown", "That saturation <i>causes</i> falls in general."),
    ("notshown", "That either kept fix works on other tasks, or that the penalty helps on seeds 1 and 2 (no "
                 "cap-only comparison with penalty on those seeds)."),
    ("notshown", "Anything about a physical robot. This is simulation only."),
], src=[REPORT])

slide(11, "Open questions and ideas not yet tried", [
    ("table", [["Question", "A way to answer it"],
               ["Can we close the steadiness gap (about 85% against 95%)?",
                "layer normalisation, mean of critics, larger batches, n-step returns: one at a time"],
               ["Was P1 broken by near-constant inputs?", "normalise with a minimum spread"],
               ["Do the two partial fixes add up?", "32 humanoids plus the penalty"],
               ["Why does seed 1 walk slowly (0.8 m/s)?", "more seeds; inspect its gait"],
               ["Does a smoother gait survive slow motors better?",
                "add a smoothness term (changes the task: your decision)"],
               ["Is the foot tapping and left-right asymmetry general?",
                "filtered contact analysis over many episodes and seeds"]], [0.48, 0.52]),
    "None of these has been run. Phase 1 is deliberately frozen.",
], wide=True, src=[REPORT])

slide(11, "Final check: teach it back", [
    "Do these without the guide, out loud, as if to an interviewer.",
    ("ol", ["Draw the training loop and say what is stored, what is sampled and what is updated.",
            "Explain y, term by term, and why a fall changes it.",
            "Tell the story of E013 to E025 as question, test, result and what stayed uncertain.",
            "Take one figure from this guide and say one thing it shows and one thing it does not.",
            "Describe our robot's gait to someone who has never seen it, using stance, flight, knee angle and "
            "symmetry."]),
    ("key", "If one of these stalls, note which. That is the best list of topics for our next session."),
], wide=True)

# =================================================================== 12 (answers, built from the checks)
for _lesson, _answers in ANSWERS:
    slide(12, f"Answers to knowledge check {_lesson}", [("ol", _answers)], wide=True)
