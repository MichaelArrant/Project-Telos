"""The words of the Phase 4 study guide. Edit here, then rerun build_guide.py.

Same block types as the Phase 1 guide (see docs/phase1/study_guide/content.py).
"""

LESSONS = {
    0: ("Start here", "#17263a"),
    1: ("What counts as walking?", "#0f7a55"),
    2: ("Matched and held out", "#1f5fae"),
    3: ("Delay is not lag", "#4a3aa7"),
    4: ("Reading a verdict", "#b06a00"),
    5: ("Results", "#8a2f7a"),
    6: ("Conclusions and limits", "#17263a"),
    7: ("Answers", "#56616f"),
}

SLIDES, ANSWERS = [], []
REPORT = ("Phase 4 report", "docs/phase4/report/Phase4_Report.md")
PROTO = ("held-out protocol", "docs/phase4/HELD_OUT_PROTOCOL.md")
AUDIT = ("audit", "docs/phase4/PHASE4_AUDIT.md")
E3 = ("follow-up E3", "docs/phase3/FOLLOWUP_2026-12-24.md")
CSV = ("summary table", "results/phase4/held_out/summary.csv")


def slide(lesson, title, body=None, **kw):
    SLIDES.append(dict(lesson=lesson, title=title, body=body or [], **kw))


def check(lesson, questions, answers):
    slide(lesson, f"Knowledge check {lesson}: explain it in your own words",
          ["Answer aloud or on paper <b>before</b> opening the answers at the back.", ("ol", questions),
           "<font color='#566679'>Answers: Lesson 7, at the end of the guide.</font>"], wide=True)
    ANSWERS.append((lesson, answers))


# =================================================================== 0
slide(0, "The question Phase 4 asked", [
    "Phase 3 trained walkers whose motors changed speed from episode to episode (3 to 200 Hz). Phase 4 asked:",
    ("key", "<b>Is that training really better, by how much, at what cost, and does it help with problems the walker never "
            "practised?</b>"),
    "Read the Phase 3 guide first. This one assumes you know <b>bandwidth</b>, <b>training seed</b> and <b>start state</b>.",
    ("confirmed", "Headline: a clear gain against slow motors. Against faults of a different kind, delay and one slow joint "
                  "group, the gain depends on the training seed and the preset rule calls it inconclusive."),
], wide=True, src=[REPORT])

slide(0, "First, was Phase 4 already done?", [
    "Much of the comparison had been made by a Phase 3 follow-up, E3. So before running anything, every sentence of the "
    "original outline was compared with the saved files.",
    ("table", [["Requirement", "Finding"],
               ["matched budgets, matched evaluation, three or more seeds", "done"],
               ["untouched start states", "done"],
               ["<b>held-out actuator conditions</b>", "only partly: most test bandwidths lay inside the training range"],
               ["one report over all phases, narrated video", "missing"]], [0.55, 0.45]),
    ("why", "“We did something like that” is not the same as “the requirement is met”. The audit needed only saved files, no simulation."),
], wide=True, src=[AUDIT])

# =================================================================== 1
slide(1, "Survival is not walking", [
    "Early reports counted an episode as good if the robot was still up after 15 seconds. A robot that shuffles on the spot "
    "passes that test.",
    ("eq", r"\mathrm{walking\ success}=(\mathrm{survives\ 15\ s})\ \mathrm{AND}\ (\mathrm{average\ speed}\geq 1.0\ \mathrm{m/s})"),
    ("real", "3–200 Hz training seed 2, commands 12 ms late: it survives <b>100%</b> of episodes and walks at about 0.7 m/s. "
             "Walking success: <b>0%</b>."),
    ("key", "Both numbers are true. Which one you lead with decides what the reader believes."),
], wide=True, src=[REPORT, CSV])

slide(1, "The price of a hard threshold", [
    "A bar at 1.0 m/s is strict: 0.99 fails and 1.01 passes. A policy that walks near 1 m/s can lose all its success from a "
    "tiny slowdown.",
    ("real", "3–200 Hz seed 1 walks at 1.28 m/s with ideal motors and scores 67%. With a 3 ms delay its survival rises to 89%, "
             "yet its walking success falls to 23%."),
    ("why", "So every verdict is repeated with a 0.75 m/s bar, chosen in advance. If the verdict changes, the report says so."),
    ("key", "This is a <b>sensitivity check</b>: does the conclusion survive a reasonable change in a choice we made?"),
], wide=True, src=[PROTO, CSV])

check(1, ["A policy survives 95% and has 10% walking success. What does it probably do?",
          "Why choose the second speed bar before seeing results?"],
      ["It stays up but moves too slowly.", "Otherwise you could pick whichever bar gives the nicer answer."])

# =================================================================== 2
slide(2, "What “matched” means", [
    "To blame a difference on the training method, everything else must be equal.",
    ("table", [["Matched", "How it was checked"],
               ["training budget", "all 15 runs: 3,008,000 steps"],
               ["learning settings", "the 15 configuration files differ only in seed, bandwidth and logging"],
               ["test", "same start states, simulator and episode length"],
               ["seeds", "seed 0 is compared with seed 0, and so on, as pairs"]], [0.3, 0.7]),
    ("notshown", "That equal steps are the fairest budget. A harder task might deserve more training."),
], wide=True, src=[AUDIT])

slide(2, "Three meanings of “new”", [
    ("ol", ["<b>New start states.</b> Same task, new initial pose. Tests luck in the starting conditions.",
            "<b>New values.</b> For example 7 Hz when 6 and 8 Hz were tested. Still inside the training range.",
            "<b>New kinds of fault.</b> Delay, or one slow joint group. Nothing like it was practised."]),
    ("key", "Only the third says whether the policy learned something general. The audit found that it was the missing one."),
    ("why", "Phase 4's test uses kinds 1 and 3 together: 12 conditions, 15 policies, 100 fresh start states, 18,000 episodes, once."),
], wide=True, src=[AUDIT, PROTO])

check(2, ["Is testing at 5 Hz a held-out condition for a policy trained on 3–200 Hz?",
          "Why use the 100 start states only once?"],
      ["Barely. The exact value may be new but it lies inside the range the policy practised.",
       "After looking, any later choice could be influenced by them, and they stop being fresh."])

# =================================================================== 3
slide(3, "Two ways to be late", [
    ("ul", ["<b>Lag</b> (Phase 2): the motor starts at once but approaches the command gradually. Fast wiggles shrink.",
            "<b>Delay</b>: nothing happens for a while, then the full command arrives unchanged."]),
    "Both make the robot react late. The difference is in the size: delay keeps the full strength of fast commands.",
    ("real", "15 ms is exactly one policy step. With that delay each command acts while the policy is already choosing the next."),
], fig="p_delay", split=0.42, src=[("model.py", "experiments/phase5/model.py")])

slide(3, "How late is a lag?", [
    "A slow sine wave through a first-order lag comes out about τ later, with",
    ("eq", r"\tau=\frac{1}{2\pi f_c}"),
    ("table", [["Bandwidth", "τ"], ["20 Hz", "8 ms"], ["10 Hz", "16 ms"], ["6 Hz", "27 ms"], ["3 Hz", "53 ms"]], [0.5, 0.5]),
    ("hypothesis", "A policy trained down to 3 Hz has practised lateness far beyond 15 ms, so it should also handle a 15 ms delay."),
    ("got", "Partly. The lag also softens commands, and the policy may have come to rely on that."),
], wide=True, src=[("actuator.py", "experiments/phase2/actuator.py")])

check(3, ["What does a 9 ms delay do to a very fast wiggle, and what does a 6 Hz lag do to it?",
          "Which bandwidth has a τ of about 9 ms?"],
      ["The delay passes it at full size, 9 ms late. The lag shrinks it strongly.", "1/(2π × 0.009) ≈ 18 Hz."])

# =================================================================== 4
slide(4, "The rule, written before the run", [
    "Compare 3–200 Hz training with ideal-motor training, seed by seed.",
    ("table", [["Verdict", "Needs"],
               ["supported", "better in <b>all four</b> judged pairs <b>and</b> by at least <b>20 points</b> on average"],
               ["not supported", "the same, the other way round"], ["inconclusive", "anything else"]], [0.25, 0.75]),
    ("why", "Why 20? In Phase 2, cells of 50 episodes moved by up to about 15 points from noise alone."),
    ("why", "Why four pairs, not five? Ideal-motor seed 1 never reaches 1 m/s even without a fault. It has nothing to lose, so "
            "comparing losses with it would mean nothing. It is still shown."),
], wide=True, src=[PROTO])

slide(4, "What can four pairs prove?", [
    "Suppose training made no difference. Then each pair is a coin flip: plus or minus.",
    ("eq", r"P(\mathrm{all\ four\ same\ sign})=2\times\left(\frac{1}{2}\right)^4=0.125"),
    ("key", "Even a perfect 4 out of 4 cannot reach the usual 0.05. So no claim of statistical significance is made."),
    "Would 1,000 more start states help? No. They measure <i>these</i> four pairs more precisely. The missing evidence is more "
    "<b>training runs</b>.",
], wide=True, src=[PROTO])

check(4, ["How many training pairs would you need before a perfect score reaches p below 0.05?",
          "Differences are +50, +40, +60 and −5. Mean 36. Verdict?"],
      ["Six: 2 × (1/2)^6 = 0.031. Five gives 0.0625.", "Inconclusive. The mean is large but one pair is negative."])

# =================================================================== 5
slide(5, "The held-out result in one figure", [
    ("ul", ["<b>Left:</b> gray (ideal-motor training) falls to zero by 15 ms. Blue keeps some success to 21 ms, but look at the thin "
            "blue lines: three stay high, two drop at once.",
            "<b>Middle:</b> on survival alone the randomized policies look much better.",
            "<b>Right:</b> one slow group. The points of one colour spread from 0 to 100."]),
], fig="repo:docs/phase4/figures/p4_held_out.png", layout="top", fig_h=265, src=[REPORT])

slide(5, "Verdict 1: pure delay", [
    ("table", [["Seed", "Ideal-motor training", "Random 3–200 Hz", "Difference"],
               ["0", "24%", "91%", "+67"], ["2", "40%", "0%", "<b>−40</b>"], ["3", "21%", "76%", "+54"], ["4", "20%", "97%", "+76"],
               ["mean", "", "", "+39"]], [0.16, 0.3, 0.3, 0.24]),
    "Average of 9, 12 and 15 ms.",
    ("got", "Three large gains, one large loss: <b>inconclusive</b>. Seed 2 survives but slows to between 0.57 and 0.79 m/s."),
    ("key", "The mean of +39 is a poor summary. No seed behaves like the mean."),
], wide=True, src=[REPORT])

slide(5, "Verdict 2: one slow joint group", [
    ("table", [["Seed", "Ideal-motor training", "Random 3–200 Hz", "Difference"],
               ["0", "47%", "77%", "+31"], ["2", "62%", "63%", "+2"], ["3", "23%", "73%", "+50"], ["4", "57%", "49%", "<b>−9</b>"],
               ["mean", "", "", "+18"]], [0.16, 0.3, 0.3, 0.24]),
    "Average of hips, knees, abdomen and arms, each alone at 6 Hz.",
    ("got", "The mean is 18, the rule asked for 20, and one pair is negative: <b>inconclusive</b>."),
    ("why", "Close to the mark is not the mark. If 18 were accepted now, the next study could accept 15."),
], wide=True, src=[REPORT])

slide(5, "The weak spot moves", [
    "Ideal-motor walkers share a weak spot: slow hips stop all five. Each 3–200 Hz walker has its own:",
    ("table", [["3–200 Hz seed", "Worst single group at 6 Hz", "Success then", "All joints at 6 Hz (E3)"],
               ["0", "knees", "13%", "91%"], ["1", "abdomen", "3%", "68%"], ["2", "hips", "0%", "0%"], ["3", "hips", "6%", "88%"],
               ["4", "knees", "0%", "96%"]], [0.2, 0.32, 0.2, 0.28]),
    ("confirmed", "Four of five do far better with <i>every</i> joint slow than with <i>one</i> group slow. The last column uses other start states."),
    ("hypothesis", "They always practised with equal bandwidth everywhere, so unequal joints are strange to them. Phase 5 tests the effect; "
                   "the reason stays open."),
], wide=True, src=[CSV, E3])

check(5, ["Average survival at 15 ms is 65% for 3–200 Hz and 21% for ideal-motor training. Why is that not the headline?",
          "Why does the table above not prove <i>why</i> one slow group hurts?"],
      ["Survival alone counts shufflers. By walking success, one of the four judged pairs goes the other way.",
       "It shows that it hurts. Practice with equal joints, timing, or each policy's own gait could all be the cause."])

# =================================================================== 6
slide(6, "Answer to the project's main question", [
    "<i>Can training under actuator limits improve robustness without giving up much normal performance?</i>",
    ("confirmed", "Yes for the limit it practised. At 4–8 Hz, four of five 3–200 Hz policies reach 54 to 81% walking success; all "
                  "ideal-motor policies score 0%."),
    ("got", "Partly for new faults: large gains for some training seeds, losses for others."),
    ("got", "The cost is real but moderate: 89% against 96% walking success with ideal motors."),
], right_body=[
    ("notshown", "That a new training run would be robust. Seed 2 is not, by walking success."),
    ("notshown", "Statistical significance."),
    ("notshown", "Anything about real robots, other algorithms or other rewards."),
], src=[REPORT, E3])

slide(6, "Teach it back", [
    ("ol", ["Explain the difference between survival and walking success with one number from this guide.",
            "Name the three meanings of “new” and say which one Phase 4 added.",
            "Give the verdict on delay, and why the average alone would mislead.",
            "Explain why more start states would not settle it.",
            "Say what the project can now claim, and one thing it cannot."]),
    ("key", "Note which one stalls. That is where to go back."),
], wide=True)

for _lesson, _answers in ANSWERS:
    slide(7, f"Answers to knowledge check {_lesson}", [("ol", _answers)], wide=True)
