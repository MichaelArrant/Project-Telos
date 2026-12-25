"""The words of the Phase 3 study guide. Edit here, then rerun build_guide.py.

Same block types as the Phase 1 guide (see docs/phase1/study_guide/content.py).
"""

LESSONS = {
    0: ("Start here", "#17263a"),
    1: ("The question and the pass marks", "#0f7a55"),
    2: ("Training with slow motors", "#1f5fae"),
    3: ("Round 1: one fixed bandwidth", "#b06a00"),
    4: ("Randomizing the motors", "#4a3aa7"),
    5: ("Rounds 2 and 3", "#8a2f7a"),
    6: ("Delay and joint groups", "#56616f"),
    7: ("The one-time test on fresh starts", "#0f7a55"),
    8: ("Engineering problems", "#b3372f"),
    9: ("Conclusions and limits", "#17263a"),
    10: ("Answers", "#56616f"),
}

SLIDES, ANSWERS = [], []
LOG = ("experiment log", "docs/EXPERIMENT_LOG.md")
REPORT = ("Phase 3 report", "docs/phase3/report/Phase3_Report.md")
PLAN = ("Phase 3 plan", "docs/phase3/PLAN.md")
ENV = ("telos_humanoid_mjx.py", "experiments/mjx/telos_humanoid_mjx.py")
VAL = ("validation protocol", "docs/phase3/VALIDATION_P3.md")


def slide(lesson, title, body=None, **kw):
    SLIDES.append(dict(lesson=lesson, title=title, body=body or [], **kw))


def check(lesson, questions, answers):
    slide(lesson, f"Knowledge check {lesson}: explain it in your own words",
          ["Answer aloud or on paper <b>before</b> opening the answers at the back.", ("ol", questions),
           "<font color='#566679'>Answers: Lesson 10, at the end of the guide.</font>"], wide=True)
    ANSWERS.append((lesson, answers))


# =================================================================== 0
slide(0, "The question Phase 3 asked", [
    "Phase 2 showed that walkers trained with instant motors fall when motors are slow. Phase 3 asked:",
    ("key", "<b>If a policy practises with slow motors during training, does it cope better, and what does that "
            "cost when motors are fast?</b>"),
    "Read Phase 2 first. This guide assumes you know <b>bandwidth</b> (f<sub>c</sub>: higher is faster) and "
    "<b>f<sub>c50</sub></b> (the bandwidth where half the episodes survive: <b>lower is better</b>).",
    ("confirmed", "Headline: randomized training moves the breaking point from about 9–15 Hz down to about "
                  "3–7 Hz. No method met the cost criterion on all three training seeds."),
], wide=True, src=[REPORT])

slide(0, "The whole phase on one page", [
    "Three rounds of training, then one final test. Note that rounds 2 and 3 were chosen <i>after</i> seeing "
    "earlier results. That matters for how strongly they can be read (Lesson 9).",
], fig="d_stages", layout="top", fig_h=190, src=[PLAN, LOG])

slide(0, "Words you will meet", [
    ("table", [["Word", "Plain meaning"],
               ["nominal or ideal motors", "torque appears instantly, as in Phase 1"],
               ["training under a constraint", "the policy learns while motors lag"],
               ["dynamics randomization", "each episode gets different physics, here a different bandwidth"],
               ["robustness", "still working when conditions differ from what you wanted them to be"],
               ["nominal cost", "what you give up with ideal motors to gain robustness"],
               ["training seed", "one complete independent training run"],
               ["development starts", "start states we may look at repeatedly while deciding things"],
               ["fresh (held-out) starts", "start states never used before, for one final test"]], [0.32, 0.68]),
], wide=True, src=[PLAN])

# =================================================================== 1
slide(1, "Where Phase 2 left us", [
    ("table", [["Phase 2 result", "Why it shapes Phase 3"],
               ["reference policy: f_c50 about 10.4 Hz", "the number to beat"],
               ["between training seeds: 9.1 to 14.9 Hz", "one run proves little"],
               ["falls preceded by saturation", "keep recording it"],
               ["near-threshold outcomes are noisy", "only large differences count"]], [0.5, 0.5]),
    "Two hypotheses were written in the project outline:",
    ("ul", ["<b>H2:</b> practising with limited motors improves robustness, and how much may depend on how harsh "
            "the practice is.",
            "<b>H3:</b> robustness may cost performance with ideal motors. Measure it; do not assume it is zero."]),
], wide=True, src=[PLAN])

slide(1, "The pass marks, written before training", [
    ("table", [["Mark", "Question", "Rule"],
               ["A1 learnable", "can it walk at the bandwidth it trained with?", "survival at least 80% there"],
               ["A2 robust", "does it tolerate slower motors than the reference?",
                "f_c50 lower than ours s0 by more than both intervals"],
               ["A3 cost", "is it still good with ideal motors?", "survival at least 95% and speed at least 1.0 m/s"],
               ["A4 honesty", "is seed spread shown?", "report every training seed"]], [0.18, 0.42, 0.4]),
    ("key", "Also fixed: nothing is a claim unless A2 holds for at least two training seeds. One seed is a pilot."),
    ("why", "If you choose the pass mark after seeing the result, any result can pass."),
], wide=True, src=[PLAN])

slide(1, "A mistake in the pass mark itself", [
    "A2 was first written as “f<sub>c50</sub> <b>exceeds</b> the reference”.",
    ("got", "That is backwards. A lower f_c50 means the policy survives slower motors. As written, the worse a "
            "policy was, the more “robust” it would have been judged."),
    ("why", "It was corrected in a dated amendment, leaving the original text visible."),
    ("key", "Before trusting a metric, say out loud which direction is good."),
], wide=True, src=[PLAN])

check(1, [
    "A policy has f_c50 = 4 Hz and the reference has 10 Hz. Which tolerates slower motors?",
    "A new policy passes A2 but survives only 40% with ideal motors. How should it be described?",
    "Why require two training seeds before claiming anything?",
], [
    "The new policy, 4 Hz.",
    "A trade-off: robust to slow motors at a large nominal cost. It fails A3.",
    "Seeds of the same recipe differ a lot, so one good run may be luck.",
])

# =================================================================== 2
slide(2, "What changes in training, and what does not", [
    ("table", [["Same as Phase 1", "Different"],
               ["SAC, networks, settings, 3M steps", "motors lag inside the training simulator"],
               ["256 humanoids in parallel on the GPU", "each humanoid keeps its own motor state"],
               ["reward, computed from the command", "the bandwidth can differ between episodes"],
               ["348-number observation, 17 commands", "in round 3, a share of robots keeps ideal motors"]], [0.5, 0.5]),
    ("key", "Only the world changed. Because the learning method is identical, differences can be attributed to "
            "what the policy practised in."),
    ("why", "Training starts from scratch, not from the Phase 1 walker."),
], wide=True, src=[("train.py", "src/telos_sac/train.py"), ENV])

slide(2, "The training loop with slow motors", [
    "At the start of each episode a bandwidth is chosen for that humanoid and kept until it resets.",
    "The policy is <b>not told</b> the bandwidth. It must produce commands that work without knowing it.",
], fig="d_train", layout="top", fig_h=215, src=[ENV])

slide(2, "Can the policy sense the lag at all?", [
    "It is not given f<sub>c</sub>, but one of the observation blocks is <b>the torque each motor is actually "
    "applying</b> (17 numbers, from the latest physics step).",
    "So the policy can compare what it asked with what it got, one moment later.",
    ("hypothesis", "Policies trained under randomization may use this to sense how sluggish their motors are and "
                   "adapt their commands."),
    ("notshown", "No experiment removed that input to check whether it is used."),
    "A problem where something important is hidden from the policy is called <b>partially observable</b>. Here "
    "the hidden thing is f<sub>c</sub>.",
], wide=True, src=[ENV])

slide(2, "The same filter, now on the GPU", [
    ("code", "for each of 5 physics steps:\n    applied = action + (a - action) * g     # interval mean (Phase 2)\n"
             "    a       = a + alpha * (action - a)      # new motor state\n"
             "    d       = mjx.step(model, d with ctrl=applied)\n\n"
             "reward uses `action` (the command), not `applied`"),
    "α and g are computed from f<sub>c</sub> at reset and carried with each humanoid.",
    ("confirmed", "The GPU filter matched the closed-form solution to within 1.5 in 100 million in a unit check."),
    ("why", "With no filter requested, the old code path is used unchanged, so Phase 1 behaviour cannot drift."),
], wide=True, src=[ENV, ("mjx_filter_unit.py", "experiments/phase2/mjx_filter_unit.py")])

check(2, [
    "Why is it useful that SAC itself was not changed?",
    "Where could the policy get information about its motors' speed?",
    "Why must the reward use the command and not the filtered value?",
], [
    "A difference in behaviour can then be traced to the training world, not the learning method.",
    "From the applied-torque block of the observation, compared with what it commanded.",
    "So that slow motors do not silently change what is being rewarded (the Phase 2 bug).",
])

# =================================================================== 3
slide(3, "Round 1: practise at exactly one bandwidth", [
    ("why", "The simplest question first: can walking be learned at all with a given slow motor?"),
    "A natural first guess (ours to test, not a written prediction): a policy that can walk with 6 Hz motors will "
    "cope with anything faster, since faster motors sound easier.",
    ("table", [["Trained at", "Survival where trained", "Speed", "f_c50", "Survival, ideal motors"],
               ["10 Hz", "72% (A1 fail)", "–", "8.7 Hz", "1%"],
               ["6 Hz", "100% (A1 pass)", "1.61 m/s", "3.7 Hz", "0%"],
               ["3 Hz", "91% (A1 pass)", "0.28 m/s", "below 2", "0%"]], [0.18, 0.24, 0.16, 0.16, 0.26]),
    "One training seed each, 100 development starts where run. On the predeclared 50 starts: 68%, 100%, 94%.",
], wide=True, src=[LOG])

slide(3, "What happened: a band, not a threshold", [
    "Each fixed-bandwidth policy works in a <b>band around what it practised</b> and fails on <b>both</b> sides.",
    ("ul", ["Trained at 10 Hz (blue): best near 15 Hz, nearly nothing with ideal motors.",
            "Trained at 6 Hz (orange): best 5 to 10 Hz.",
            "Trained at 3 Hz (green): wide but very slow walking."]),
    ("confirmed", "Faster motors were <b>not</b> easier for these policies. The natural guess was wrong."),
    ("hypothesis", "Each policy learned commands tuned to the delay it had. Without that delay, the same commands "
                   "arrive too strongly and too early."),
], fig="repo:docs/phase3/figures/p3_round1_curves.png", layout="top", fig_h=230, src=[LOG])

slide(3, "A result that looked impossible, checked", [
    "“Trained at 6 Hz, survives 0% with ideal motors” is odd enough to suspect a bug in the evaluation code.",
    ("why", "Check it on a second, independent simulator before believing it."),
    ("got", "The same policy with ideal motors on the GPU simulator also survived 0%."),
    ("confirmed", "The collapse with fast motors is a property of the policy, not of one evaluator."),
], wide=True, src=[LOG, ("check result", "results/phase3/mjx_check/p3_fc6_s0_nominal.json")])

slide(3, "Survival can mislead: the 3 Hz walker", [
    "The policy trained at 3 Hz survives 91% of the time. But it moves at 0.28 m/s, about a quarter of the "
    "reference speed.",
    "The reward pays 5 per step just for staying upright (Phase 1, Lesson 3). With very slow motors, shuffling "
    "carefully collects most of the reward.",
    ("key", "Always read survival and speed together."),
    ("notshown", "That walking at 3 Hz is impossible. This is one training run with one reward."),
], wide=True, src=[LOG, REPORT])

check(3, [
    "Why did the fixed-bandwidth policies fail with ideal motors? Say which part is measured and which is a guess.",
    "A robot team only tests at the bandwidth they trained on. What could they miss?",
    "Why does a survival of 91% not show the 3 Hz policy walks well?",
], [
    "Measured: they fail there, on two simulators. Guess: their commands are tuned to the lag.",
    "That the policy fails when the real motors are faster or slower than assumed.",
    "Its speed is 0.28 m/s; it shuffles. Survival only says it did not fall.",
])

# =================================================================== 4
slide(4, "The idea of randomization", [
    "If one bandwidth gives a narrow policy, show it many. Each episode draws its own f<sub>c</sub>.",
    ("key", "A policy cannot specialise for one motor if it never knows which motor it will get."),
    ("expected", "A wide working band, possibly at the price of being less good at any single bandwidth."),
    "This technique is called <b>dynamics randomization</b> and is common in sim-to-real robotics. We randomize "
    "one thing only: motor bandwidth.",
], wide=True, src=[PLAN])

slide(4, "Log-uniform: equal weight per doubling", [
    "f<sub>c</sub> is drawn so that each <i>doubling</i> gets the same share: 3–6 Hz as often as 100–200 Hz.",
    ("eq", r"f_c=\exp\left(\ln f_{lo}+r\,(\ln f_{hi}-\ln f_{lo})\right),\qquad r\sim U(0,1)"),
    "r is a random number between 0 and 1.",
    ("real", "For 3–200 Hz, r = 0.5 gives f<sub>c</sub> = √(3 × 200) ≈ 24 Hz, not the ordinary middle of 101 Hz."),
    ("why", "3 Hz and 6 Hz behave very differently; 150 Hz and 153 Hz do not. Equal steps in hertz would spend "
            "almost every episode on motors that are all practically ideal."),
], fig="p_loguniform", split=0.45, src=[ENV])

slide(4, "A numerical example", [
    "What share of episodes is slower than 10 Hz?",
    ("eq", r"P(f_c<10)=\dfrac{\ln(10/3)}{\ln(f_{hi}/3)}"),
    ("table", [["Range", "Slower than 10 Hz", "Faster than 30 Hz"],
               ["3–30 Hz", "1.204 / 2.303 = 52%", "0%"], ["3–200 Hz", "1.204 / 4.200 = 29%", "45%"]],
     [0.2, 0.45, 0.35]),
    ("key", "Widening the range is not free: the policy now spends less of its practice on the slow motors."),
], wide=True, src=[ENV])

check(4, [
    "With r = 0 and r = 1, what bandwidths come out?",
    "For 3–30 Hz, what does r = 0.5 give?",
    "Why might a policy trained on 3–200 Hz have less practice with slow motors than one trained on 3–30 Hz?",
], [
    "The lowest and highest ends of the range.",
    "√(3 × 30) ≈ 9.5 Hz.",
    "The same number of episodes is spread over a wider range, so a smaller share is slow.",
])

# =================================================================== 5
slide(5, "Round 1's randomized pilot: 3–30 Hz", [
    ("got", "Seed 0: f_c50 improved from 10.7 to 7.2 Hz, but survival with ideal motors fell to 49%."),
    "Better with slow motors, much worse with fast ones. Motors faster than 30 Hz were never practised.",
    ("why", "That observation led to round 2: include near-ideal motors in practice by widening the range to "
            "3–200 Hz. At 200 Hz a motor passes 98% of a command within one physics step."),
    ("notshown", "Round 2's design was chosen after seeing round 1. It is a follow-up, and is labelled as one."),
], wide=True, src=[PLAN, LOG])

slide(5, "Round 2: results on development starts", [
    ("table", [["Trained with", "f_c50, Hz (seeds)", "Ideal-motor survival (seeds)"],
               ["random 3–200 Hz", "3.8, 2.9, 2.9", "98, 86, 93%"],
               ["random 3–30 Hz", "7.2, 2.8, 3.9", "49, 92, 50%"], ["fixed 6 Hz", "3.7, 2.9", "0, 0%"],
               ["ideal (reference)", "10.7, 9.4, 15.0", "100, 100, 97%"]], [0.3, 0.35, 0.35]),
    ("confirmed", "All three 3–200 Hz seeds tolerate far slower motors than the reference."),
    ("got", "The second fixed 6 Hz run survived only 69% at 6 Hz, below the 80% learnability mark that the first "
            "run had passed."),
    ("got", "The cost mark A3 (95% survival) was met by only one of the three."),
], wide=True, src=[LOG])

slide(5, "Round 2 in one picture", [
    "Thick lines are averages over seeds; thin lines are single runs.",
    ("ul", ["Look at the thin purple lines: the three 3–30 Hz runs differ greatly.",
            "The thick orange line (fixed 6 Hz) hides two runs that behave differently from each other."]),
    ("key", "One seed would have misled. An average alone can mislead too."),
], fig="repo:docs/phase3/figures/p3_round2_curves.png", layout="top", fig_h=250, src=[LOG])

slide(5, "Round 3: reserve a quarter for ideal motors", [
    ("why", "Ideal-motor survival was still below 95% for two of three seeds. Give ideal motors a guaranteed "
            "share of practice: 25% of episodes, the rest 3–200 Hz."),
    ("got", "Development starts: ideal survival 100, 100, 98%. f_c50 3.2, 6.2, 3.9 Hz."),
    ("got", "Odd result: seed 1 survives but walks at only 0.6 m/s and tolerates slow motors least. The cause was "
            "not investigated."),
    ("notshown", "The 25% share was a single choice. Other shares were not tried."),
], wide=True, src=[PLAN, LOG])

check(5, [
    "Why does a policy trained on 3–30 Hz struggle with ideal motors?",
    "Averaged over seeds, a method scores 80%. Give two very different situations that produce this.",
    "Round 3 exists because round 2 fell short. Why does that history matter when judging round 3?",
], [
    "It never practised with motors faster than 30 Hz.",
    "All three runs near 80%, or two at 100% and one at 40%.",
    "Choosing the next method from results gives more chances to get a good number; treat it as exploratory "
    "until repeated.",
])

# =================================================================== 6
slide(6, "A test they never practised: pure delay", [
    "Delay is not lag: the command arrives whole, only later. None of these policies trained with delay.",
    ("table", [["Trained with", "Survival with 15 ms delay, by seed"],
               ["random 3–200 Hz", "82, 46, 84%"], ["random 3–30 Hz", "16, 60, 48%"],
               ["ideal motors", "42, 26, 12%"], ["any fixed bandwidth", "0 to 8%"]], [0.4, 0.6]),
    "All fail at 30 ms.",
    ("got", "After round 1 the log said filter training did not buy delay tolerance. Round 2 showed that was only "
            "true of the round-1 policies, and the statement was narrowed."),
    ("notshown", "A reliable size of the benefit: the seeds differ by almost a factor of two."),
], wide=True, src=[LOG, ("round 2 delay data", "results/phase3/extensions/round2_delay_groups.json")])

slide(6, "Which joints? A test that could not be read", [
    "Phase 2 slowed one joint group at a time and found the hips critical. Repeating it here had a trap.",
    "The test keeps the other groups <b>ideal</b>. For a policy that already fails with ideal motors, every cell "
    "fails for that reason, whatever the slowed group.",
    ("got", "For the 3–200 Hz policies, no group was consistently critical; which one hurt differed by seed."),
    ("key", "A test can be valid for one policy and meaningless for another. This is called a <b>confound</b>."),
    "The round-3 policies were not delay or joint tested: they finished after the instruction to add no new "
    "experiments.",
], wide=True, src=[LOG])

check(6, [
    "What makes the joint-group test uninterpretable for a fixed 6 Hz policy?",
    "Randomized policies handle 15 ms delay better on some seeds. Can you say randomized bandwidth teaches delay "
    "tolerance?",
], [
    "It already fails when the other motors are ideal, so the test cannot isolate the slowed group.",
    "Only that it helped some seeds on this test; the spread is large and delay was never varied in training.",
])

# =================================================================== 7
slide(7, "Why a separate final test", [
    "Every decision so far (rounds, ranges, the 25%) was made while looking at the same development starts. The "
    "results could be partly tuned to them.",
    ("ol", ["Draw 100 start states never used before.",
            "Write down the policies, bandwidths, pass marks and analysis, and commit that file.",
            "Only then run: 12 policies × 13 bandwidths × 100 starts = 15,600 episodes.",
            "Run once. No retraining or reselection afterwards."]),
    ("why", "The commit history proves the rules came before the results."),
    ("notshown", "Fresh starts check the same trained policies. They do not replace more training seeds."),
], wide=True, src=[VAL, LOG])

slide(7, "The final curves", [
    ("ol", ["<b>Reference</b> (gray): falls off between 20 and 6 Hz.",
            "<b>Randomized</b>: the cliff has moved to about 3–7 Hz.",
            "<b>3–30 Hz</b> (purple) drops again with ideal motors.",
            "At <b>2 Hz</b> nobody survives."]),
    ("confirmed", "All nine randomized runs beat the reference on A2."),
], fig="e_final", split=0.27, src=[REPORT, ("episodes", "docs/phase3/raw_data/validation_episodes.csv")])

slide(7, "Breaking point, run by run", [
    "Each dot is one training run; the bar is the bootstrap interval over start states.",
    "Note two things:",
    ("ul", ["every randomized dot is left of the reference seed 0;",
            "within a method, seeds are far further apart than their bars."]),
    ("notshown", "A ranking between 3–200 Hz with and without the ideal share. Their seeds overlap."),
], fig="e_fc50", split=0.36, src=[("summary", "docs/phase3/raw_data/validation_summary.csv")])

slide(7, "What it cost with ideal motors", [
    "Each mark is one run, tested with ideal motors. To pass A3 a mark must be in the top right: at least 95% "
    "survival <b>and</b> at least 1.0 m/s.",
    ("table", [["Method", "Seeds passing A3"], ["3–30 Hz", "0 of 3"], ["3–200 Hz", "2 of 3"],
               ["3–200 Hz + 25% ideal", "2 of 3"]], [0.66, 0.34]),
    ("got", "No method passed on all three seeds."),
    ("notshown", "The speed bar is strict: one ideal-motor reference seed itself walks at 0.81 m/s."),
], fig="e_cost", split=0.42, src=[REPORT])

slide(7, "Added later: two more training seeds", [
    "After this guide was first written, seeds 3 and 4 were trained for three methods and every policy was tested "
    "once on 100 new start states.",
    ("table", [["Method", "f_c50 (Hz), new seeds", "Combined success 4–8 Hz", "Ideal-motor survival"],
               ["ideal motors", "13.6, 18.4", "0, 0%", "94, 96%"],
               ["random 3–200 Hz", "3.5, 4.1", "81, 80%", "86, 100%"],
               ["3–200 Hz + 25% ideal", "5.0, 3.5", "0, 8%", "97, 77%"]], [0.31, 0.25, 0.23, 0.21]),
    "Combined success means the run survived 15 s <b>and</b> averaged at least 1 m/s.",
    ("confirmed", "Randomized training again survived far slower motors than ideal-motor training."),
    ("got", "The 25% share did not reliably protect ideal-motor survival, and its new seeds walk at about 0.7 to 1.0 m/s "
            "under lag."),
    ("notshown", "Statistical significance at 0.05: with five seed pairs the smallest possible p is 0.0625."),
], wide=True, src=[("follow-up", "docs/phase3/FOLLOWUP_2026-12-24.md")])

slide(7, "Did the development results hold up?", [
    "f<sub>c50</sub> matched the development results to within 0.45 Hz. Survival matched within 10 points in 154 "
    "of 156 cells; the largest miss was 22 points (31% fresh, 53% development).",
    ("confirmed", "Choosing methods on the development starts did not noticeably inflate the numbers for these "
                  "policies."),
    ("notshown", "That a new training run of the same method would do as well. That needs new training seeds."),
], wide=True, src=[REPORT, LOG])

check(7, [
    "Why commit the protocol file before running?",
    "Method X: seeds pass A3, pass, fail. Under the written rule, does the method pass?",
    "Fresh results match development results. What kind of uncertainty is still untouched?",
    "Randomized f_c50 values are 2.7 to 7.2 Hz. The weakest reference-beating margin is against which reference "
    "value, and why is that a generous or strict choice?",
], [
    "So the pass marks and analysis cannot be adjusted to fit the results.",
    "No. A method passes only if all three seeds do.",
    "Training-run variation.",
    "Against ours s0 (10.6 Hz), as written in the plan. Another reference seed reached 9.1 Hz; 7.2 is still below "
    "it, but by less, so the choice of reference seed affects how large the gain looks.",
])

# =================================================================== 8
slide(8, "Problems that cost time or could have misled", [
    ("table", [["Problem", "Effect", "What was done"],
               ["pass mark A2 written backwards", "would have judged robustness reversed", "dated correction"],
               ["episode-selection code tied to Phase 2 names", "silently selected zero cells", "own copy for Phase 3"],
               ["3–30 Hz never saw fast motors", "about 50% with ideal motors", "3–200 Hz variant"],
               ["a path rewritten when calling into Linux", "keep-awake helper exited", "path conversion off"],
               ["some analysis run as one-off code", "not reproducible", "saved as scripts and rerun"]],
     [0.4, 0.33, 0.27]),
    ("key", "“Silently selected zero” is the dangerous kind: nothing crashed."),
], wide=True, src=[REPORT, LOG])

slide(8, "Running unattended", [
    ("table", [["What happened", "Cost"],
               ["assistant session dropped about 2 AM (cause unknown)", "GPU idle 7:45 to 11:24 AM"],
               ["second drop; the automatic evaluator stopped with it", "results waited until 10 PM"],
               ["Task Manager showed the GPU at 1%", "looked idle while training; it does not show Linux compute"],
               ["runs took 1.5–1.7 h, not the planned 1 h", "in-training evaluation is about 40% of the time"]],
     [0.55, 0.45]),
    ("confirmed", "Training jobs detached from the assistant all finished despite the drops."),
    ("why", "The later evaluator was made to run on its own in the same way."),
    "The work also ran largely without review for about a day, so more follow-ups were launched than one review "
    "would have allowed.",
], wide=True, src=[REPORT, LOG])

check(8, [
    "Why is a bug that returns an empty result worse than one that crashes?",
    "What should be independent of the assistant session on a long run, and why?",
], [
    "A crash gets noticed; an empty result can be read as a real finding.",
    "Training and evaluation jobs, so a dropped session does not lose or delay work.",
])

# =================================================================== 9
slide(9, "What Phase 3 established, and what it did not", [
    ("confirmed", "Walking can be learned with 6 Hz motors: one run survived 100% there; a second run managed only "
                  "69%."),
    ("confirmed", "Randomized training moves the breaking point from about 9–15 Hz to about 3–7 Hz (9 of 9 "
                  "runs beat the reference)."),
    ("confirmed", "Training at one bandwidth gives a policy that fails with much faster motors."),
], right_body=[
    ("notshown", "That any method keeps ideal-motor performance reliably."),
    ("notshown", "Which randomized method is best."),
    ("notshown", "That the benefit holds for other algorithms than SAC, other rewards, or real motors."),
    ("notshown", "Why seeds differ so much."),
], src=[REPORT])

slide(9, "Planned, or found along the way?", [
    "Results deserve different trust depending on when the design was fixed.",
    ("table", [["Item", "Fixed when?"],
               ["pass marks A1–A4; fixed and 3–30 Hz training", "before any Phase 3 training"],
               ["3–200 Hz range", "after seeing round 1"], ["25% ideal share", "after seeing round 2"],
               ["final test on 100 fresh starts", "before those starts were run"]], [0.55, 0.45]),
    ("key", "Planned results are <b>confirmatory</b>. Ones chosen after looking are <b>exploratory</b>: worth "
            "repeating before relying on them."),
    "If you try many designs and report the best one, some of its advantage is luck.",
], wide=True, src=[PLAN, VAL])

slide(9, "Limits you should be able to state", [
    ("ul", ["Three training runs per randomized method, few for how much they differ.",
            "One actuator model: a first-order lag with no torque-speed limit.",
            "One randomized property: bandwidth. No mass, friction or sensor noise changes.",
            "One reward, with no smoothness term. One robot without ankle motors.",
            "Simulation only. Nothing here is evidence of hardware performance or safety."]),
], wide=True, src=[REPORT])

slide(9, "Open questions, and where Phase 4 would start", [
    ("table", [["Open question", "A way to answer it (not approved)"],
               ["Is the benefit real for new training runs?", "more training seeds of one chosen method"],
               ["Does it hold for PPO as well?", "a matched PPO comparison (see the algorithm review)"],
               ["Is the applied-torque input what allows adapting?", "train with that block removed"],
               ["Why does one seed walk slowly?", "inspect its gait and training curve"],
               ["Why is the 6 Hz walker faster than the ideal one?", "compare gaits"]], [0.52, 0.48]),
    "Phase 4 (evaluating robustness against nominal performance on held-out conditions, with matched budgets) is "
    "<b>not started</b>. It waits for your review.",
], wide=True, src=[("algorithm review", "docs/notes/2026-12-24_algorithm_review.md"), REPORT])

slide(9, "Final check: teach it back", [
    "Do these without the guide, as if to a sceptical interviewer.",
    ("ol", ["State the question, the method and the pass marks.",
            "Explain why training at one bandwidth failed, separating measurement from guess.",
            "Explain log-uniform sampling with one number.",
            "Show the final curves and name what they do not prove.",
            "Say which results were planned and which were follow-ups."]),
    ("key", "Note which one stalls. That is where to go back."),
], wide=True)

for _lesson, _answers in ANSWERS:
    slide(10, f"Answers to knowledge check {_lesson}", [("ol", _answers)], wide=True)
