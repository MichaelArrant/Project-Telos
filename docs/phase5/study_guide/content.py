"""The words of the Phase 5 study guide. Edit here, then rerun build_guide.py.

Same block types as the Phase 1 guide (see docs/phase1/study_guide/content.py).
"""

LESSONS = {
    0: ("Start here", "#17263a"),
    1: ("Why joints differ", "#0f7a55"),
    2: ("Slowing joints in combinations", "#1f5fae"),
    3: ("Lever arms: from force to torque", "#4a3aa7"),
    4: ("Force and speed", "#b06a00"),
    5: ("Three knees, fairly compared", "#8a2f7a"),
    6: ("Checking the model before using it", "#b3372f"),
    7: ("Results: joint bandwidth (5A)", "#1f5fae"),
    8: ("Results: knees (5B)", "#4a3aa7"),
    9: ("The one-time final test (5C)", "#0f7a55"),
    10: ("Conclusions and limits", "#17263a"),
    11: ("Answers", "#56616f"),
}

SLIDES, ANSWERS = [], []
LOG = ("experiment log", "docs/EXPERIMENT_LOG.md")
PROTO = ("Phase 5 protocol", "docs/phase5/PROTOCOL.md")
MODEL = ("model.py", "experiments/phase5/model.py")
VERIFY = ("verify.py", "experiments/phase5/verify.py")
CHECKS = ("check results", "results/phase5/verification/verification.json")


def slide(lesson, title, body=None, **kw):
    SLIDES.append(dict(lesson=lesson, title=title, body=body or [], **kw))


def check(lesson, questions, answers):
    slide(lesson, f"Knowledge check {lesson}: explain it in your own words",
          ["Answer aloud or on paper <b>before</b> opening the answers at the back.", ("ol", questions),
           "<font color='#566679'>Answers: Lesson 11, at the end of the guide.</font>"], wide=True)
    ANSWERS.append((lesson, answers))


# =================================================================== 0
slide(0, "The question Phase 5 asked", [
    "Phases 2 to 4 gave every joint the same simple motor: a lag. Real humanoids mix different actuators, and those "
    "actuators also run out of force and speed. Phase 5 asked:",
    ("key", "<b>Do walkers trained with simple motors still walk when joints have different speeds and the knees have "
            "real mechanical limits?</b>"),
    "No new policy was trained. The same 15 frozen policies from Phases 1 and 3 were tested in new worlds.",
    ("why", "If a policy only works with the motor model it practised on, that is worth knowing before anyone trusts a "
            "simulated result."),
], wide=True, src=[PROTO])

slide(0, "Words you will meet", [
    ("table", [["Word", "Plain meaning"],
               ["heterogeneous bandwidth", "different joints respond at different speeds"],
               ["rotary actuator", "a motor and gearbox that turn the joint directly"],
               ["linear actuator", "a rod that gets longer or shorter and pushes the joint through a crank"],
               ["lever arm r", "how many metres of rod travel one radian of knee motion needs; also torque per newton"],
               ["no-load speed", "the speed at which an actuator has no driving force left"],
               ["braking", "the actuator pushes against the motion and absorbs energy"],
               ["combined walking success", "survives 15 s <b>and</b> averages at least 1 m/s. The main measure here"],
               ["evaluable seed", "a policy that walks at 1 m/s with ideal motors, so it has something to lose"]], [0.27, 0.73]),
], wide=True, src=[PROTO])

# =================================================================== 1
slide(1, "One robot, several kinds of motor", [
    "Published humanoids use different drives in different places. Two examples used as sources here:",
    ("ul", ["The <b>BHR8-J1</b> knee paper drives the knee with a linear actuator and a 47 mm crank.",
            "The <b>Unitree G1</b> has rotary knees rated at 90 to 120 Nm."]),
    ("key", "Linear does not mean slow. One testbed's authors state 70 Hz force bandwidth for a linear drive; one low-cost "
            "rotary unit measured about 5 Hz without a force sensor. We never gave a knee a lower bandwidth or speed "
            "because it was linear."),
    "Tesla Optimus motivated the question. Its circulated force and torque numbers come from secondary sources, so none "
    "are used, and nothing here claims to reproduce it.",
], wide=True, src=[PROTO])

slide(1, "Three parts, each adding one thing", [
    ("table", [["Part", "What changes", "Size"],
               ["5A", "how fast each joint group follows its command", "73 conditions"],
               ["5B", "how much torque the knees can give, depending on speed and angle", "80 conditions"],
               ["5C", "the most telling conditions, once, on start states never used before", "12 conditions"]], [0.1, 0.66, 0.24]),
    "Each condition runs 15 policies. 5A and 5B use 50 start states per policy, 5C uses 100.",
    ("why", "Change one factor at a time first. If everything changed at once, a failure could not be traced to a cause."),
], wide=True, src=[PROTO])

check(1, ["Why was no policy trained in this phase?", "A friend says linear actuators are slower than rotary ones. What do you answer?"],
      ["The question is whether existing policies generalize. Training new ones would answer a different question and need separate approval.",
       "Not in general. Published linear and rotary units overlap; the design matters, not the category."])

# =================================================================== 2
slide(2, "Four groups, sixteen combinations", [
    "The 17 motors form four groups: hips (6), knees (2), abdomen (3), arms (6). Each group is either ideal or slow.",
    ("eq", r"2\times2\times2\times2=16\ \mathrm{combinations}"),
    "That covers no group slow, each alone, every pair, every triple, and all four. It was done at 10 Hz and at 6 Hz.",
    ("key", "Testing groups only one at a time would miss <b>interactions</b>: two harmless changes can hurt together, and "
            "one change can hide another."),
], wide=True, src=[PROTO, ("cells.py", "experiments/phase5/cells.py")])

slide(2, "Sharing the blame: the Shapley share", [
    "Say all joints slow costs 80 points of success. How much is due to the hips? It depends on what is already slow, so "
    "average over every order of adding the groups.",
    ("example", "Two groups. Hips alone lose 50, knees alone lose 10, both lose 80.<br/>"
                "Hips first: hips add 50. Knees first: hips add 80 − 10 = 70. Average: <b>60</b>.<br/>"
                "Knees first: 10. Hips first: knees add 80 − 50 = 30. Average: <b>20</b>. Together 80."),
    ("eq", r"\phi_g=\frac{1}{4!}\sum_{\mathrm{orders}}\left[\mathrm{loss}(\mathrm{before}+g)-\mathrm{loss}(\mathrm{before})\right]"),
    ("key", "The shares always add up to the total loss. A negative share means that slowing this group <i>helped</i> on average."),
], wide=True, src=[PROTO, ("analyze.py", "experiments/phase5/analyze.py")])

slide(2, "Why one slow group could be worse than all slow", [
    "It sounds impossible: how could slowing <i>fewer</i> joints be worse?",
    ("hypothesis", "A policy trained with one bandwidth shared by all joints may rely on them moving in step. Slowing only "
                   "one group breaks that timing."),
    "Saved Phase 3 data hinted at it for some 3–200 Hz policies. But the worst of eight cells had been picked after "
    "looking, which makes any effect look bigger than it is.",
    ("why", "So the idea was written down as a hypothesis and tested on start states nobody had used."),
], wide=True, src=[PROTO])

check(2, ["Hips alone lose 30, knees alone lose 20, both lose 30. What are the two shares?",
          "Why is picking the worst cell and then reporting it misleading?"],
      ["Hips: average of 30 and 30 − 20 = 10, so 20. Knees: average of 20 and 30 − 30 = 0, so 10. Together 30.",
       "Some of its badness is chance. A fresh test of the chosen cell removes that part."])

# =================================================================== 3
slide(3, "A rod, a crank and a knee", [
    "The linear actuator joins two pivots. One sits on the thigh, d = 259 mm from the knee. The other sits on a crank, "
    "b = 47 mm from the knee, that turns with the shin.",
    ("eq", r"L(\theta)=\sqrt{b^2+d^2-2bd\cos(\varphi_0+\theta)}"),
    "This is the law of cosines: two sides and the angle between them give the third side. θ is knee flexion and "
    "φ<sub>0</sub> = 27° is the angle when the leg is straight.",
    ("real", "Straight leg: L = 218.2 mm. At 90° of flexion: L = 283.5 mm. The rod gets longer as the knee bends."),
], fig="d_crank", split=0.5, src=[MODEL, PROTO])

slide(3, "The lever arm does two jobs", [
    "Differentiate the length with respect to the angle:",
    ("eq", r"r(\theta)=\frac{dL}{d\theta}=\frac{b\,d\,\sin(\varphi_0+\theta)}{L(\theta)}"),
    ("ul", ["<b>Speed:</b> rod speed = r × knee speed.", "<b>Torque:</b> knee torque = r × rod force."]),
    ("key", "The same r appears in both, because power in equals power out: F·v = τ·ω."),
    ("real", "Nearly straight (0.7°): r = 25.9 mm. Best angle (52.5°): r = 47 mm. The same force gives only 55% of the "
             "torque when the leg is nearly straight."),
], fig="p_arm", split=0.5, src=[MODEL])

slide(3, "Signs, where most mistakes hide", [
    "MuJoCo counts knee angle q as positive when the shin swings <b>forward</b> (extension). Flexion is θ = −q.",
    ("eq", r"J=\frac{dL}{dq}=-r,\qquad v=J\dot q,\qquad \tau=JF,\qquad \tau\dot q=Fv"),
    ("real", "The knee extends at 10 rad/s with r = 26 mm, so the rod <i>shortens</i> at 0.26 m/s. To push the shin forward "
             "the rod must <i>pull</i>: with F = −1000 N, τ = (−0.026)(−1000) = +26 Nm."),
    ("why", "A wrong sign would swap driving and braking and still produce a simulation that runs. So the signs were tested "
            "against MuJoCo's own tendon actuator."),
], wide=True, src=[PROTO, VERIFY])

check(3, ["Where is the lever arm longest, and what does that do to torque and to knee speed for the same rod?",
          "Why must the same r appear in the speed and the torque relation?"],
      ["At 52.5° of flexion. Torque per newton is highest there, and the knee is slowest for a given rod speed.",
       "Energy: a massless linkage cannot create power, so F·v must equal τ·ω."])

# =================================================================== 4
slide(4, "An actuator cannot be strong and fast at once", [
    "At low speed the actuator gives full force. Above a corner speed the driving force falls in a straight line, and at the "
    "no-load speed v<sub>0</sub> it is zero.",
    ("eq", r"F_{\max}(v)=F_0\cdot\mathrm{clip}\!\left(\frac{1-v/v_0}{1-\kappa},\,0,\,1\right),\qquad \kappa=0.38"),
    ("real", "Rotary knee, 80 Nm, no-load speed 25 rad/s. Corner at 0.38 × 25 = 9.5 rad/s. At 15 rad/s: "
             "(1 − 0.6)/0.62 = 0.645, so 51.6 Nm are left."),
    "κ is an assumption borrowed from numbers fitted to a quadruped robot, not a measurement of a humanoid knee.",
], wide=True, src=[PROTO, MODEL])

slide(4, "Driving and braking are different", [
    "The limit applies only when the actuator drives the motion. When it pushes <i>against</i> the motion it can use full force.",
    ("table", [["Force", "Rod moves", "Doing", "Limit"],
               ["pushes (+)", "longer (+)", "driving", "falls with speed"], ["pushes (+)", "shorter (−)", "braking", "full"],
               ["pulls (−)", "shorter (−)", "driving", "falls with speed"], ["pulls (−)", "longer (+)", "braking", "full"]], [0.22, 0.24, 0.22, 0.32]),
    ("got", "The first proposal had one formula for both directions while its text said braking keeps full force. The review "
            "caught the contradiction. The model now has a separate upper and lower limit."),
    ("why", "Walking brakes the knee at every landing. The first formula would have removed that ability at high speed."),
], wide=True, src=[PROTO])

check(4, ["The rotary knee above turns at 20 rad/s while driving. How much torque is left?", "And while braking at 20 rad/s?"],
      ["(1 − 0.8)/0.62 = 0.323, times 80 Nm = 25.8 Nm.", "All 80 Nm."])

# =================================================================== 5
slide(5, "What makes a comparison fair?", [
    "A rotary knee has a constant lever arm; a crank does not. Matching them at one angle makes them differ at all others. "
    "So the angle you choose can decide who wins.",
    ("table", [["Knee", "Matched where", "Force", "Rod speed", "Torque at 0.7°"],
               ["rotary", "reference", "1,702 N", "1.18 m/s", "80 Nm"],
               ["linear, peak-matched", "best angle, 52.5°", "1,702 N", "1.18 m/s", "44 Nm"],
               ["linear, walking-matched", "walking angle, 0.7°", "3,085 N", "0.65 m/s", "80 Nm"]], [0.27, 0.22, 0.15, 0.17, 0.19]),
    ("key", "Force × speed is the same for all three. Peak-matched differs from rotary only in lever-arm shape. "
            "Walking-matched differs from peak-matched only in gearing."),
    "Rod speeds are for a 25 rad/s no-load knee speed.",
], wide=True, src=[PROTO, CHECKS])

slide(5, "What each knee can do", [
    ("ol", ["Left: at low speed the peak-matched knee (red) is weak when straight; the walking-matched knee (green) equals the "
            "rotary there and has torque to spare when bent.",
            "Middle: nearly straight, green and black coincide. Red is weaker but keeps its torque to higher speeds.",
            "Right: bent, red and black coincide. Green is strong but runs out of speed early."]),
    ("key", "Gearing trades force for speed. It never gives both."),
], fig="repo:docs/phase5/figures/p5b_model.png", layout="top", fig_h=235, src=[MODEL])

check(5, ["Why not simply compare a rotary and a linear knee with equal maximum torque?",
          "If a policy walks on bent knees instead, which linear knee would suit it better?"],
      ["Equal at which angle? Maximum torque occurs at 52.5°, where these policies seldom walk. The choice hides an assumption.",
       "It depends on speed. When bent, peak-matched equals the rotary knee; walking-matched has more torque but less speed."])

# =================================================================== 6
slide(6, "Ten checks before any result", [
    ("table", [["", "Check", "Outcome"],
               ["V1, V2", "effects off, one bandwidth, one slow group, a delay: same as the older code, to the last bit", "pass"],
               ["V3, V4", "length, lever arm, signs and power against MuJoCo's own tendon", "pass"],
               ["V5, V6", "force-speed limit on a million random states, against a second version written separately; matching rules", "pass"],
               ["V7", "in a full episode: torque inside its limits, observation and reward correct, nothing carried over", "pass, after a logging fix"],
               ["V8", "added inertia equals mass × r²", "pass, after a real fix"],
               ["V9", "a 10 times finer time step gives the same knee angle within 0.001 rad", "<b>fail</b>"],
               ["V10", "the limit does not make the torque chatter", "pass"]], [0.1, 0.67, 0.23]),
    ("why", "V5 uses a second version written from the words “driving” and “braking”, not from the formula. Two routes to the "
            "same number make a shared mistake less likely."),
], wide=True, src=[VERIFY, CHECKS])

slide(6, "The check that failed", [
    ("got", "About 23% of policy steps differed by more than 0.001 rad, by up to 0.018 rad."),
    "First question: is it our model? Run the same check on the <b>original</b> humanoid.",
    ("got", "It fails too: 23% of steps, up to 0.014 rad. Feet hit the ground and knees hit their stops so fast that "
            "3 ms steps cannot follow exactly."),
    "Second question: does our model add anything? With fine physics on both sides, holding the knee limit for 3 ms changed "
    "the angle by up to 0.011 rad. So yes, some.",
    ("key", "Third question, the one that matters: does it change who walks? Over 900 test episodes the average per knee type "
            "moved by 4 points or less."),
    ("why", "The pass mark was not moved after the fact. The check stays failed and is reported as a limitation."),
], wide=True, src=[("diagnosis", "results/phase5/verification/v9_diagnosis.json"), PROTO])

slide(6, "Two small bugs the checks caught", [
    ("table", [["Symptom", "Cause", "Fix"],
               ["V8: inertia wrong by 0.0000002 kg m²", "MuJoCo's file export rounds to 6 digits", "edit the original file's text instead"],
               ["V7: observed torque differs from logged torque by 0.0000012 Nm", "0.4 stored in 32 bits is slightly above 0.4; MuJoCo clips it, our log did not", "log the clipped value"]],
     [0.36, 0.38, 0.26]),
    "Neither would have changed a result. Finding them shows that the checks are sharp enough to notice.",
    ("key", "Set tolerances near the limit of the arithmetic where the answer should be exact. A loose tolerance hides small "
            "bugs, and small bugs often have large relatives."),
], wide=True, src=[LOG, VERIFY])

slide(6, "Does the time step change the conclusions?", [
    "Before the sweeps, 20,800 extra episodes answered one narrow question: is the <b>loss</b> caused by a fault the same at "
    "3 ms and at 0.3 ms? The tolerance of 5 points was fixed first.",
    ("real", "Abdomen at 6 Hz loses 39.9 points at 3 ms and 41.7 at 0.3 ms. Change: +1.8."),
    ("got", "All seven conditions stay within −0.1 to +3.6 points. Both studies may use 3 ms."),
    ("notshown", "That single episodes match. 10 to 23% of them end differently, even with the original humanoid."),
    ("key", "3 ms slightly understates losses, most for the walking-matched knee. Small gaps between the two linear knees are ties."),
], fig="repo:docs/phase5/figures/p5_timestep.png", layout="top", fig_h=190, src=[("time-step check", "docs/phase5/TIMESTEP_CHECK.md")])

check(6, ["A check fails. Name the first two things to find out before touching the pass mark.",
          "Why run the check on the original humanoid too?"],
      ["Whether the thing under test causes the failure at all, and whether the failure affects the results you care about.",
       "It is the control. Without it you would blame the new model for something the simulator already does."])

# =================================================================== 7
R5A = ("5A results", "results/phase5/5a/summary.csv")
slide(7, "Every combination, every policy", [
    ("ol", ["Each cell is one policy: 50 episodes. Dark blue means it nearly always walks.",
            "Ideal motors (left block): the rows with slow hips are nearly white.",
            "3–200 Hz (middle block): no single row is white for all five seeds."]),
], fig="repo:docs/phase5/figures/p5a_combinations.png", layout="top", fig_h=300, src=[R5A])

slide(7, "Ideal-motor walkers live on fast hips", [
    ("got", "Hips alone at 10 Hz: 0, 2, 2 and 0% walking success. Knees alone: 84, 94, 70 and 98%. Arms alone: 96% or more."),
    ("confirmed", "H1 supported. The hips have the largest Shapley share, 59.8 to 86.5 points, in all four judged policies."),
    ("got", "By axis it is hip <b>flexion</b>, the forward swing of the leg: 14% when it alone is at 10 Hz. Sideways 84%, twist 96%."),
    ("hypothesis", "A plausible reading: flexion places the next foot, and a late foot means a fall. The test shows that it matters, not why."),
], fig="repo:docs/phase5/figures/p5a_shares.png", layout="top", fig_h=185, src=[R5A])

slide(7, "Less slow is not always better", [
    ("got", "3–200 Hz policies with only the hips at 6 Hz: 25% on average. With <i>every</i> joint at 6 Hz: 70%."),
    ("real", "Seed 4: knees alone at 6 Hz gives 0%. All joints at 6 Hz gives 98%."),
    ("hypothesis", "In training all joints always shared one bandwidth. Unequal joints are a situation these policies never met."),
    ("notshown", "Whether that is the cause. A policy trained with unequal joints would be needed, and none was."),
], fig="repo:docs/phase5/figures/p5a_one_group.png", layout="top", fig_h=215, src=[R5A])

check(7, ["Why can a Shapley share be negative, and what did the hips' −44 points for 3–200 Hz seed 1 at 10 Hz mean?",
          "Arms at 4 Hz still give 92 to 98%. Does that prove arms are useless for walking?"],
      ["A share is the average change from adding that group. Here, slowing the hips on top of other slow joints restored success: "
       "abdomen alone gives 6%, abdomen and hips together 86%.",
       "No. It shows that <i>slow</i> arms are good enough. The arms still move and still have full torque."])

# =================================================================== 8
R5B = ("5B results", "results/phase5/5b/summary.csv")
slide(8, "Three knees, three torques, six speeds", [
    ("ol", ["Top row, ideal-motor training: at full torque every knee works. At half torque green (walking-matched) leads and red (peak-matched) trails.",
            "Middle row, 3–200 Hz: red is lowest almost everywhere.",
            "Bottom row, 25% ideal: speed limits hurt a lot, whichever knee."]),
], fig="repo:docs/phase5/figures/p5b_knees.png", layout="top", fig_h=335, src=[R5B])

slide(8, "Not “rotary or linear”, but “matched where?”", [
    ("table", [["Average walking success", "Rotary", "Linear, peak-matched", "Linear, walking-matched"],
               ["ideal-motor training, 100% torque", "96%", "93%", "96%"], ["ideal-motor training, 50% torque", "83%", "64%", "91%"],
               ["3–200 Hz training, 100% torque", "84%", "74%", "81%"], ["3–200 Hz training, 50% torque", "65%", "27%", "68%"]], [0.4, 0.15, 0.22, 0.23]),
    ("real", "These policies walk with nearly straight knees: median angle below 2° for most. There the peak-matched knee has 55% of the "
             "rotary torque and the walking-matched knee has all of it."),
    ("key", "The same kind of linear actuator is the best or the worst knee, depending on gearing. Neither type is better in itself."),
    "Averages are over the six speed limits, and judged training seeds only.",
], wide=True, src=[R5B])

slide(8, "A result that was too bad to be true", [
    ("got", "With 20 kg of added actuator inertia, both linear knees failed 100% of the time, for all 15 policies. The rotary knee walked."),
    "Suspicious: near a straight leg the linear knees add <i>less</i> inertia than the rotary one.",
    "The motion was right. The <b>observation</b> was wrong: MuJoCo reported the actuator's inertia force as an outside push, and the policy "
    "read it as ground contact, hundreds of newtons with both feet in the air.",
    ("confirmed", "Same physics, contact forces corrected: the policy walks the full 1,000 steps again, instead of 61 to 127."),
    ("key", "The check V8 tested the motion, not what the policy sees. A new check, V11, does. The four conditions were repeated and the "
            "faulty files kept, marked invalid."),
], wide=True, src=[PROTO, LOG])

check(8, ["Peak-matched and walking-matched share a force-speed power scale. Why does one do so much better at half torque?",
          "What made the 0% results suspicious before any debugging?"],
      ["Walking happens on nearly straight legs, where the peak-matched knee has only 55% of the torque. Walking-matched trades speed for force there.",
       "All 15 policies failed, though the change was smaller than one they had survived. Results that are too clean often come from the setup."])

# =================================================================== 9
R5C = ("5C results", "results/phase5/5c/summary.json")
slide(9, "One shot, on fresh start states", [
    "The protocol fixed knee and control settings. 5A selected joint groups by a preset rule. Twelve conditions were committed before 100 fresh start "
    "states nobody had touched were used once.",
    ("ol", ["Left: slow hips are bad for almost every policy, even when all other joints are fast.",
            "Middle: at full torque the knee drive alone matters little, except for a few seeds.",
            "Right: with all joints finite, blue is higher on average but its seeds spread from 8 to 100%."]),
], fig="repo:docs/phase5/figures/p5c_final.png", layout="top", fig_h=215, src=[R5C, PROTO])

slide(9, "Four hypotheses, four verdicts", [
    ("table", [["Claim", "Needed", "Found", "Verdict"],
               ["H1 hips matter most (ideal-motor training)", "all 4 seeds", "59.8 to 86.5 points in all 4", "<b>supported</b>"],
               ["H2 one slow group worse than all slow, 10 Hz", "20 points in 4 of 5 seeds", "11 / 79 / 0 / 50 / 55", "<b>inconclusive</b>"],
               ["H3 peak-matched costly, walking-matched cheap", "20 and below 10, all 4", "peak 0 / 11 / 3 / −1", "<b>inconclusive</b>"],
               ["H4 3–200 Hz wins in combined systems", "all 4 pairs, 20 on average, 2 of 3 systems", "+24, +15, +25 on average; each has a losing pair", "<b>inconclusive</b>"]],
     [0.34, 0.25, 0.25, 0.16]),
    ("real", "H2: seeds 1, 3 and 4 pass 20 points. Three of five, four needed. At 6 Hz four pass, and that test was named secondary beforehand."),
    ("key", "Inconclusive is not “false”. It means that this evidence, under this rule, does not decide it."),
], wide=True, src=[R5C])

slide(9, "Two ways a verdict can wobble", [
    ("got", "<b>The bar.</b> At 0.75 m/s instead of 1.0 m/s, H4 becomes supported. Seed 2 stays upright but walks a little too slowly."),
    ("got", "<b>The seed.</b> For the peak-matched system the four differences are +3, +61, +53 and −58. The mean, +15, describes none of them."),
    ("why", "The main bar was fixed in advance, so the main verdict stands. The other one is reported as sensitivity."),
    ("real", "Retraining trigger: a loss of 20 points in 4 of 5 seeds. Unequal joint groups meet it, combined systems do not. "
             "Meeting it only allows a request. It starts nothing."),
], wide=True, src=[R5C, PROTO])

check(9, ["Why commit the chosen conditions before opening the fresh start states?",
          "Seed 2 of 3–200 Hz training scores 0% with all joints at 10 Hz. What does that do to H2?"],
      ["Otherwise the choice could be adjusted to the results, and the fresh states would no longer be fresh.",
       "It cannot show “worse than all slow”, since nothing is below 0%. H2 then needs all four other seeds."])

# =================================================================== 10
slide(10, "What Phase 5 can and cannot say", [
    ("confirmed", "In this simulation, ideal-motor walkers need fast hips more than any other joint. Arm-only lag had little effect in the tested settings."),
    ("got", "One slow joint group can hurt a 3–200 Hz policy far more than slowing everything. Clear at 6 Hz, short of the preset rule at 10 Hz."),
    ("got", "A linear knee can equal a rotary one if it is geared for the angles the leg uses."),
], right_body=[
    ("notshown", "Why unequal joints hurt. Training with unequal joints would test it."),
    ("notshown", "Anything about Tesla's or any other company's robot."),
    ("notshown", "That these rankings hold for walkers with bent knees, other algorithms or real hardware."),
], src=[("Phase 5 report", "docs/phase5/report/Phase5_Report.md")])

slide(10, "Teach it back", [
    ("ol", ["Draw the crank linkage and mark where the lever arm is longest and where these policies walk.",
            "Explain driving and braking, and why the limit treats them differently.",
            "Explain, with two numbers, why “linear or rotary?” is the wrong question.",
            "Give the four verdicts, and for one of them say what would have changed it.",
            "Tell the story of the 0% result: symptom, cause, fix, new check."]),
    ("key", "Note which one stalls. That is where to go back."),
], wide=True)

for _lesson, _answers in ANSWERS:
    slide(11, f"Answers to knowledge check {_lesson}", [("ol", _answers)], wide=True)
