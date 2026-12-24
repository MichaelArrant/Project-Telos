"""The words of the Phase 2 study guide. Edit here, then rerun build_guide.py.

Same block types as the Phase 1 guide (see docs/phase1/study_guide/content.py).
"""

LESSONS = {
    0: ("Start here", "#17263a"),
    1: ("Motors are not instant", "#0f7a55"),
    2: ("The lag model, from zero", "#b3372f"),
    3: ("Bandwidth, size and lateness", "#1f5fae"),
    4: ("Putting it inside the simulator", "#4a3aa7"),
    5: ("Checking that the model is right", "#8a2f7a"),
    6: ("Designing the experiment", "#56616f"),
    7: ("What happened to walking", "#1f5fae"),
    8: ("Why the robot falls", "#b06a00"),
    9: ("Delay and single joint groups", "#0f7a55"),
    10: ("Limits and lessons", "#17263a"),
    11: ("Answers", "#56616f"),
}

SLIDES, ANSWERS = [], []
LOG = ("experiment log", "docs/EXPERIMENT_LOG.md")
REPORT = ("Phase 2 report", "docs/phase2/report/Phase2_Report.md")
ACT = ("actuator.py", "experiments/phase2/actuator.py")
VER = ("verify_actuator.py", "experiments/phase2/verify_actuator.py")
SWEEP = ("sweep.py", "experiments/phase2/sweep.py")
AN = ("analyze_sweep.py", "experiments/phase2/analyze_sweep.py")
PROTO = ("sweep protocol", "docs/phase2/STAGE2B_PROTOCOL.md")


def slide(lesson, title, body=None, **kw):
    SLIDES.append(dict(lesson=lesson, title=title, body=body or [], **kw))


def check(lesson, questions, answers):
    slide(lesson, f"Knowledge check {lesson}: explain it in your own words",
          ["Answer aloud or on paper <b>before</b> opening the answers at the back.", ("ol", questions),
           "<font color='#566679'>Answers: Lesson 11, at the end of the guide.</font>"], wide=True)
    ANSWERS.append((lesson, answers))


# =================================================================== 0
slide(0, "The question Phase 2 asked", [
    "Phase 1 built walkers whose motors obey <b>instantly</b>. No real motor does. Phase 2 asked:",
    ("key", "Take a walking policy that only ever knew instant motors. Make the motors respond more slowly. "
            "<b>When does walking break, and what happens just before it does?</b>"),
    "Nothing was trained in Phase 2. The six policies were frozen, and only the motors changed. This is called a "
    "<b>zero-shot</b> test: the policy meets the new condition for the first time, with no practice.",
    ("confirmed", "Headline: every policy keeps most of its survival down to about 20 Hz and fails by 6 Hz."),
], wide=True, src=[REPORT])

slide(0, "The plan of Phase 2 on one page", [
    ("table", [["Stage", "Question", "What was done"],
               ["2A", "Is our slow-motor model correct?", "built it, then tested it against 3 references"],
               ["2B", "How does walking degrade as motors slow?", "6 policies × 13 speeds, 5,650 episodes"],
               ["2C", "What happens before a fall?", "re-ran the breaking-point cells with full recordings"],
               ["extra", "Is pure delay different? Which joints matter?", "4,800 more episodes"]],
     [0.1, 0.42, 0.48]),
    "The order matters. If the model were wrong, every later number would be wrong too.",
], wide=True, src=[REPORT, LOG])

slide(0, "Symbols you will meet", [
    ("table", [["Symbol", "Read it as", "Meaning"],
               ["u", "command", "what the policy asks a motor for, between −0.4 and 0.4"],
               ["a", "activation", "what the motor is actually doing now (in Phase 1, a meant the policy's action)"],
               ["ȧ or da/dt", "a-dot", "how fast a is changing, per second"],
               ["τ", "tau", "the motor's time constant in seconds: bigger means slower"],
               ["f_c", "cut-off frequency", "the motor's <b>bandwidth</b> in hertz: bigger means faster"],
               ["h", "time step", "one physics step, 0.003 s"],
               ["α, g", "alpha, g", "two numbers computed from τ and h, used inside the simulator"],
               ["f_c50", "half-way bandwidth", "the bandwidth at which only 50% of episodes survive"],
               ["Hz", "hertz", "times per second"]], [0.14, 0.2, 0.66]),
    ("notshown", "Two letters change meaning. Here τ is a motor's time constant (in SAC it was the target-network "
                 "rate) and α is a filter fraction (in SAC it was the temperature)."),
], wide=True, src=[ACT])

# =================================================================== 1
slide(1, "What an actuator is", [
    "An <b>actuator</b> is a motor that turns a command into <b>torque</b> (a twisting force at a joint). "
    "Humanoid-v5 has 17 of them. Each command is multiplied by a fixed <b>gear</b> number:",
    ("eq", r"\mathrm{torque}=\mathrm{gear}\times \mathrm{command}"),
    ("table", [["Joint group", "Motors", "Gear", "Largest torque"],
               ["hips (forward swing)", "2", "300", "120 N·m"], ["knees", "2", "200", "80 N·m"],
               ["hips (other), abdomen", "7", "100", "40 N·m"], ["arms", "6", "25", "10 N·m"]],
     [0.4, 0.18, 0.18, 0.24]),
    ("example", "A command of 0.2 to a knee asks for 200 × 0.2 = 40 N·m, half of what the knee can give."),
], wide=True, src=[ACT])

slide(1, "Ideal motors and real motors", [
    "In Phase 1 the torque appears the instant the command is sent, at full size. We call that an <b>ideal</b> or "
    "<b>nominal</b> actuator.",
    "A real motor takes time: current has to build up, gears and drive electronics respond, and messages travel "
    "with a delay. So the torque <i>chases</i> the command.",
    ("key", "Phase 2 changes exactly one thing: the box between the command and the joint."),
    ("notshown", "Our lag is one simple model of this. It has no torque-speed limit, no backlash, no heating. "
                 "It is not a model of any particular real motor."),
], fig="d_chain", layout="top", fig_h=170, src=[ACT])

slide(1, "Why this could matter for our walkers", [
    "Phase 1 found that our policies change their commands violently: much of the command energy is above 5 Hz, "
    "and many commands sit at the ±0.4 limit.",
    "A walker like that relies on its motors doing <i>exactly</i> what was asked, <i>right now</i>. The picture "
    "shows the recorded commands (gray) and delivered torque (blue) for our reference policy at four bandwidths.",
    "Look down the left column: the slower the motor, the further blue trails behind gray.",
], fig="repo:docs/phase2/figures/p2_oscilloscope_policy.png", split=0.34,
    src=[("media script", "experiments/phase2/phase2_media.py")])

check(1, [
    "A shoulder motor has gear 25. What torque does a command of −0.4 ask for?",
    "What exactly differs between a Phase 1 episode and a Phase 2 episode?",
    "Why is it called a zero-shot test, and why would a failure in it not prove that slow motors are impossible to "
    "walk with?",
], [
    "25 × (−0.4) = −10 N·m.",
    "Only the path from command to torque. Same policy, body, reward and start states.",
    "The policy never trained with lag. A policy that had practised with it might cope; that is Phase 3's question.",
])

# =================================================================== 2
slide(2, "The idea: close part of the gap every moment", [
    "The <b>first-order lag</b> is the simplest model of something that cannot respond instantly: a heating room, "
    "a filling tank, a motor.",
    ("key", "The motor moves toward the command. The further away it is, the faster it moves."),
    ("eq", r"\tau\,\dfrac{da}{dt}=u-a"),
    ("table", [["Term", "Meaning"], ["u − a", "the gap: what was asked minus what is being delivered"],
               ["da/dt", "how fast the delivered value is changing"],
               ["τ", "how sluggish the motor is, in seconds"]], [0.18, 0.82]),
    ("example", "u = 1, a = 0.2, τ = 0.02 s: the gap is 0.8, so a is rising at 0.8 / 0.02 = 40 per second. When a "
                "reaches 0.6 the gap is 0.4 and the rise slows to 20 per second."),
], wide=True, src=[ACT])

slide(2, "Solving it: an exponential approach", [
    "If the command jumps to a new value and stays there, the solution is:",
    ("eq", r"a(t)=u+\left(a_0-u\right)e^{-t/\tau}"),
    "a<sub>0</sub> is where the motor was at t = 0, and e ≈ 2.718. The factor e<sup>−t/τ</sup> is the share of the "
    "old gap still left.",
    ("table", [["Time passed", "Gap left", "Reached"], ["1 τ", "37%", "63%"], ["2 τ", "14%", "86%"],
               ["3 τ", "5%", "95%"]], [0.4, 0.3, 0.3]),
    "It never arrives exactly. It gets closer and closer.",
], fig="p_step", split=0.42, src=[ACT])

slide(2, "Bandwidth: the same motor described as a speed", [
    "Engineers usually quote <b>bandwidth</b> f<sub>c</sub> in hertz instead of τ. The two carry the same "
    "information:",
    ("eq", r"\tau=\dfrac{1}{2\pi f_c}"),
    ("table", [["f_c", "τ", "Reached after 15 ms"], ["40 Hz", "4.0 ms", "98%"], ["20 Hz", "8.0 ms", "85%"],
               ["10 Hz", "15.9 ms", "61%"], ["6 Hz", "26.5 ms", "43%"], ["3 Hz", "53 ms", "25%"]],
     [0.28, 0.28, 0.44]),
    ("example", "10 Hz: τ = 1 / (2 × 3.14159 × 10) = 0.0159 s. After one decision interval, "
                "1 − e<super>−15/15.9</super> = 61% of the change has happened."),
], fig="p_taus", split=0.45)

slide(2, "What this does to a fast-changing command", [
    "Our policies often flip a command from one limit to the other every few decisions.",
    ("ul", ["At <b>20 Hz</b> the motor nearly reaches each command before the next one. Walking mostly survives.",
            "At <b>3 Hz</b> it has barely started moving when the command reverses. The motor delivers small, "
            "late torques that look little like what was asked."]),
    ("key", "The policy is not told. It keeps issuing commands as if its motors were instant."),
], fig="p_bang", split=0.42)

check(2, [
    "In τ da/dt = u − a, what is da/dt when a already equals u?",
    "A motor has τ = 30 ms. About how much of a step has it delivered after 30 ms? After 90 ms?",
    "Which is the slower motor: 6 Hz or 20 Hz? Give its τ.",
], [
    "Zero. No gap, no change.",
    "63% after one τ; about 95% after three.",
    "6 Hz, τ = 1/(2π × 6) ≈ 26.5 ms (20 Hz is about 8 ms).",
])

# =================================================================== 3
slide(3, "Wiggling commands: smaller and later", [
    "Feed the motor a smooth wave instead of a jump. Out comes a wave of the same frequency, but <b>smaller</b> "
    "and <b>later</b>. The faster the wiggle, the worse both get.",
    ("eq", r"\mathrm{size}=\dfrac{1}{\sqrt{1+(f/f_c)^2}},\qquad \mathrm{lateness}=\arctan(f/f_c)"),
    "f is how fast the command wiggles, f<sub>c</sub> is the motor's bandwidth. Lateness is an angle: 360° would "
    "be one whole wiggle.",
    ("key", "At f = f<sub>c</sub> the size is 71% and the lateness is 45°. That is what “cut-off frequency” means."),
], fig="p_sine", split=0.45, src=[ACT])

slide(3, "A worked example, and decibels", [
    "A 6 Hz motor is asked to follow an 18 Hz wiggle: f/f<sub>c</sub> = 3.",
    ("eq", r"\mathrm{size}=\dfrac{1}{\sqrt{1+9}}=0.32,\qquad \mathrm{lateness}=\arctan 3=72^\circ"),
    "Only a third of the wiggle gets through. The push arrives when the body has already moved on.",
    "Plots often show size in <b>decibels</b> (dB), a logarithmic scale:",
    ("eq", r"\mathrm{dB}=20\log_{10}(\mathrm{size})"),
    ("table", [["Size", "dB"], ["100%", "0"], ["71%", "−3"], ["32%", "−10"], ["10%", "−20"]], [0.5, 0.5]),
    "So the “−3 dB point” is just another name for the cut-off frequency.",
], wide=True)

slide(3, "Reading the measured response (Bode plot)", [
    ("ol", ["<b>Top:</b> size in dB against wiggle frequency. <b>Bottom:</b> lateness, drawn negative.",
            "Dots are <b>measured</b> in our simulator; thin lines are the theory for our 3 ms model.",
            "Every phase curve crosses −45° exactly at its own f<sub>c</sub>.",
            "Dashed: the earlier rough model (E028), which drifts from the truth."]),
    ("confirmed", "The filter inside the simulator does what the theory says."),
], fig="repo:docs/phase2/figures/p2_bode.png", split=0.36, src=[VER, ACT])

slide(3, "Sampling: the fastest wiggle a clock can carry", [
    "A clock that ticks N times per second can only describe wiggles up to N/2 per second. That limit is the "
    "<b>Nyquist frequency</b>.",
    ("table", [["Clock", "Ticks per second", "Nyquist limit"], ["physics", "333", "167 Hz"],
               ["policy decisions", "66.7", "33 Hz"]], [0.4, 0.3, 0.3]),
    "So the policy cannot command anything faster than 33 Hz. A 40 Hz motor mostly just rounds off the corners of "
    "the 15 ms command steps.",
    ("notshown", "Averaging over 3 ms makes our simulated −3 dB point sit up to 8% below f<sub>c</sub> at 40 Hz "
                 "(within 1% for 12 Hz and slower). Reported, not hidden."),
], wide=True, src=[REPORT])

check(3, [
    "A command wiggles at 10 Hz into a 10 Hz motor. What size and lateness come out?",
    "Why does a slow motor hurt a jittery walker more than a smooth one?",
    "Why is testing a 100 Hz motor here not very informative?",
], [
    "71% of the size, 45° late.",
    "Jitter is fast wiggling, which is exactly what gets shrunk and delayed most.",
    "The policy cannot command anything above 33 Hz, so a 100 Hz motor is nearly ideal for it.",
])

# =================================================================== 4
slide(4, "Where the filter sits", [
    "The policy picks u once, and it is held for 5 physics steps. The motor keeps moving during those steps, so "
    "the filter must run at the <b>physics</b> rate, not the policy rate.",
    ("table", [["Choice", "Why"],
               ["run the filter every 3 ms", "the motor changes noticeably within 15 ms"],
               ["start each episode at a = 0", "motors at rest; fixed before the experiments"],
               ["apply before the gear", "same transmission as before, no new torque limit"],
               ["f_c = ideal uses the old code path", "nominal results stay bit for bit identical"]], [0.42, 0.58]),
], fig="d_loop5", layout="top", fig_h=175, src=[ACT])

slide(4, "The update rule used in code", [
    "Because u is constant during a physics step, the solution can be applied exactly, with no approximation:",
    ("eq", r"a_{k+1}=a_k+\alpha\,(u-a_k),\qquad \alpha=1-e^{-h/\tau}"),
    ("code", "def substep(a, u, alpha, g):\n    a_next  = a + alpha * (u - a)      # exact new motor state\n"
             "    applied = u + (a - u) * g          # value MuJoCo uses for this 3 ms\n"
             "    return a_next, applied"),
    ("real", "At 6 Hz, h = 3 ms: α = 1 − e<super>−3/26.5</super> = 0.107. Each physics step closes about 11% of "
             "the remaining gap."),
], right_body=[
    "k counts physics steps. a<sub>k</sub> is the motor state at the start of step k.",
    ("table", [["f_c", "α"], ["200 Hz", "0.98"], ["20 Hz", "0.31"], ["6 Hz", "0.11"], ["3 Hz", "0.055"]],
     [0.5, 0.5]),
    "200 Hz closes 98% of the gap in a single step: practically ideal.",
], src=[ACT])

slide(4, "A subtle problem: one number per physics step", [
    "The true activation rises <i>during</i> the 3 ms, but MuJoCo applies <b>one constant force</b> per step. "
    "Which value should it be?",
    ("ul", ["The <b>end</b> value acts as if the motor were about 1.5 ms early.",
            "The <b>start</b> value acts as if it were about 1.5 ms late.",
            "The <b>average over the step</b> delivers the same total push as the real curve."]),
    ("eq", r"a_{mean}=u+(a_k-u)\,g,\qquad g=\dfrac{\tau}{h}\left(1-e^{-h/\tau}\right)"),
    ("key", "We use the interval mean."),
], fig="p_mean", split=0.45, src=[ACT])

slide(4, "How we knew the mean was the right choice", [
    "We replayed the same commands in a simulation with a step 100 times smaller (0.03 ms), where the choice no "
    "longer matters. That is the reference. Error in joint angles after one decision:",
    ("table", [["Method", "Error (radians)"], ["MuJoCo built-in, end value", "0.0027"],
               ["MuJoCo built-in, start value", "0.0026"], ["our interval mean", "<b>0.000095</b>"]], [0.62, 0.38]),
    ("got", "The mean is about 28 times closer."),
    ("why", "An extra 1.5 ms of hidden delay would have been blamed on “low bandwidth” in every result."),
    "One reference attempt was too coarse to separate the options, so it was made finer. That is in the log.",
], wide=True, src=[("timing check", "experiments/phase2/timing_vs_fine_reference.py"), LOG])

slide(4, "A bug the test caught: the reward changed", [
    "Humanoid-v5 charges an effort cost computed from the simulator's motor signal, <i>not</i> from the policy's "
    "action. With the filter in place, that signal is the filtered value.",
    ("expected", "Changing the motors changes the movement only. The reward rule stays the same."),
    ("got", "A verification test failed with a reward error of 0.18."),
    ("why", "Fix: after the 5 physics steps, write the commanded u back before the reward is computed."),
    ("key", "Without that test, slow motors would also have looked cheaper, silently."),
], wide=True, src=[ACT, VER])

check(4, [
    "Why can the filter not simply run once per policy decision?",
    "α = 0.107 at 6 Hz. Starting from a = 0 with u = 1, what is a after two physics steps?",
    "What would be wrong with using the end value of each step?",
], [
    "The motor moves a lot within 15 ms; one update per decision distorts its timing and size.",
    "0.107 + 0.107 × (1 − 0.107) = 0.203.",
    "The force leads the true curve by about half a step, so the model is faster than it claims to be.",
])

# =================================================================== 5
slide(5, "Seven tests, with pass marks set first", [
    ("table", [["Test", "Question", "Result"],
               ["V1 step", "does a jump follow the exponential formula?", "error 3 in 10<super>16</super>: pass"],
               ["V2 frequency", "size and lateness as theory says?", "error 3 in 10<super>7</super>: pass"],
               ["V3 ideal", "is f_c = ideal exactly the original robot?", "identical over 3 episodes: pass"],
               ["V4 reward", "is reward computed from the command?", "error 0: pass"],
               ["V5 MuJoCo", "does it match MuJoCo's own filter?", "1 in 10<super>13</super>: pass"],
               ["V6 no extra delay", "does force start in the first 3 ms?", "pass"],
               ["V7 torque", "is torque = gear × activation?", "error 0: pass"]], [0.18, 0.5, 0.32]),
    ("key", "Each pass mark was written before the test ran, so a failure could not be argued away."),
], wide=True, src=[VER, ("results", "results/phase2/verification/verification_cpu.json")])

slide(5, "CPU against GPU: a test that failed", [
    "The criterion: in every cell, survival on the CPU and GPU simulators within 5 points.",
    ("table", [["Motor", "CPU", "MJX (GPU)", "Result"], ["ideal", "100%", "100%", "pass"],
               ["20 Hz", "96%", "96%", "pass"], ["15 Hz", "80%", "94%", "<b>fail</b>"],
               ["12 Hz", "64%", "68%", "pass"], ["10 Hz", "40%", "24%", "<b>fail</b>"],
               ["8 Hz", "2%", "10%", "<b>fail</b>"], ["6 Hz", "0%", "0%", "pass"]], [0.25, 0.25, 0.25, 0.25]),
    "Three hypotheses: (1) a bug in the filter; (2) one simulator is systematically tougher; (3) near the "
    "breaking point, outcomes are so sensitive that any tiny difference flips them.",
], wide=True, src=[LOG, ("comparison script", "experiments/phase2/compare_cpu_mjx.py")])

slide(5, "The noise-floor experiment", [
    "To test hypothesis 3 we used <b>one</b> simulator only, the CPU. We repeated the same 100 starts at 10 Hz "
    "after nudging each start state by one part in a hundred million.",
    ("real", "Without nudge: 46% survival. Five nudged repeats: 29%, 30%, 31%, 33%, 36%. The GPU had given 31% on these 100 starts."),
    ("confirmed", "Near the breaking point a single run can be off by about ±10 points from numerical luck. "
                  "The GPU value sits inside the CPU's own spread."),
    ("notshown", "That the two simulators are identical. Small systematic differences cannot be excluded."),
    "The failed criterion stays recorded as failed. It was not loosened afterwards.",
], wide=True, src=[("noise_floor.py", "experiments/phase2/noise_floor.py"), LOG])

slide(5, "Why tiny nudges flip a fall", [
    "Walking near the limit is like balancing a pencil. A difference in the eighth decimal place changes a foot "
    "contact by a hair, which changes the next command, which changes the next step. After a few seconds the two "
    "runs are completely different.",
    "This is called <b>sensitivity to initial conditions</b>, or chaos.",
    ("key", "So near the threshold, one episode is close to a coin toss. Only the <b>rate over many episodes</b> "
            "means something."),
    ("why", "This decided two later rules: compare large effects only, and use many start states."),
], wide=True, src=[REPORT])

check(5, [
    "Why is it valuable that V3 demands bit-for-bit identity rather than “about the same”?",
    "The CPU and GPU disagreed at 10 Hz. What did the nudge experiment add that more CPU-GPU comparisons could "
    "not?",
    "Someone proposes changing the ±5-point rule to ±20 so that the test passes. What do you say?",
], [
    "It proves the new code changes nothing when switched off, so Phase 1 results remain valid comparisons.",
    "It showed the size of the disagreement one simulator has with <i>itself</i>, separating noise from a real "
    "difference.",
    "Record the failure and its cause. A new criterion may be set for future tests, not to rescue a past one.",
])

# =================================================================== 6
slide(6, "The sweep", [
    ("table", [["Item", "Choice"],
               ["policies", "ours seeds 0, 1, 2; SB3 seeds 0, 1; ours without the two fixes (“base”)"],
               ["bandwidths", "ideal, 40, 30, 20, 15, 12, 10, 8, 6, 5, 4, 3, 2 Hz"],
               ["start states", "development seeds 3000–3049, the same for every cell"],
               ["more data", "seeds 3050–3099 for cells near the drop (rule set beforehand)"],
               ["simulator", "CPU, noise-free actions, 15 s episodes"]], [0.2, 0.8]),
    "<b>Matched starts:</b> every policy and bandwidth faces the same starts, so differences come from the "
    "condition, not from easier starts.",
], fig="d_sweep", layout="top", fig_h=160, src=[PROTO, SWEEP])

slide(6, "A rule for where to spend episodes", [
    "Far from the drop, survival is near 0% or 100% and 50 episodes are plenty. In the drop it is uncertain.",
    ("ol", ["Run 50 episodes in every cell.",
            "A cell with survival between 10% and 90% gets 50 more.",
            "So do the cells immediately above and below it.",
            "Apply the rule once, mechanically."]),
    ("why", "Deciding by hand which cells “look interesting” lets hopes steer the data. A written rule cannot."),
    ("got", "35 cells qualified: 3,900 episodes became 5,650."),
], wide=True, src=[PROTO, AN])

slide(6, "How sure are we about one cell?", [
    "A cell reports, for example, 40 survivals out of 50 = 80%. A different 50 starts would give a somewhat "
    "different number. The <b>95% Wilson interval</b> is the range of true rates reasonably consistent with the "
    "count.",
    ("table", [["Count", "Rate", "95% interval"], ["50 of 50", "100%", "93% to 100%"],
               ["40 of 50", "80%", "67% to 89%"], ["25 of 50", "50%", "37% to 63%"],
               ["0 of 50", "0%", "0% to 7%"]], [0.34, 0.26, 0.4]),
    ("key", "100% out of 50 does not mean “never falls”."),
    ("notshown", "This covers only which start states were drawn. It does not cover training a new policy, or "
                 "the numerical luck of Lesson 5."),
], wide=True, src=[AN])

slide(6, "f_c50: one number per policy", [
    "<b>f<sub>c50</sub></b> is the bandwidth at which survival crosses 50%. <b>Lower is better</b>: the policy "
    "tolerates slower motors. We interpolate between the two tested points on a logarithmic frequency axis:",
    ("eq", r"w=\dfrac{s_1-0.5}{s_1-s_2},\quad \ln f_{c50}=\ln f_1+w\,(\ln f_2-\ln f_1)"),
    ("real", "Reference policy: 12 Hz survived 64% and 10 Hz survived 46%. w = 0.14/0.18 ≈ 0.78, giving about "
             "10.4 Hz."),
], fig="e_fc50_read", split=0.42, src=[AN])

slide(6, "The bootstrap: uncertainty on f_c50", [
    "f<sub>c50</sub> is computed from many cells, so there is no simple formula for its uncertainty. The "
    "<b>bootstrap</b> estimates it by reusing the data:",
    ("ol", ["From the list of start seeds, draw a new list of the same length, with repeats allowed.",
            "Use that same list for every bandwidth of the policy.",
            "Recompute f<sub>c50</sub>.",
            "Do this 2,000 times. The middle 95% of the answers is the interval."]),
    ("real", "Reference policy: 10.4 Hz, interval 9.8 to 11.1."),
    ("notshown", "An interval over start states says nothing about how another <i>training run</i> would do. That "
                 "spread is reported separately."),
], wide=True, src=[AN, PROTO])

check(6, [
    "Survival is 70% at 15 Hz and 30% at 10 Hz. Is f_c50 closer to 15, 10, or in the middle of the log scale?",
    "Why use the same start seeds at every bandwidth?",
    "Policy A: f_c50 = 8 Hz. Policy B: 14 Hz. Which tolerates slower motors?",
    "A bootstrap interval is narrow. Can you conclude that retraining would give a similar f_c50?",
], [
    "50 is exactly halfway between 70 and 30, so the middle on the log scale: about 12.2 Hz.",
    "So that differences come from the motors, not from drawing easier starts.",
    "A: it still walks half the time with an 8 Hz motor.",
    "No. It covers start states only.",
])

# =================================================================== 7
slide(7, "The main result", [
    ("ol", ["Above 20 Hz most policies are barely affected.",
            "Between about 20 and 6 Hz each one falls off a cliff; where the cliff is differs per policy.",
            "At 4 Hz and below nobody survives.",
            "Our policy <i>without</i> the fixes does badly with ideal motors and <i>better</i> at 30–40 Hz."]),
    ("confirmed", "Policies trained with ideal motors are brittle to slow motors, ours and SB3 alike."),
], fig="e_degradation", split=0.3, src=[REPORT, ("data", "docs/phase2/raw_data/degradation_by_cell.csv")])

slide(7, "Where each policy breaks", [
    ("table", [["Policy", "f_c90", "f_c50"], ["ours s0", "16.2", "10.4"], ["ours s1", "11.9", "9.1"],
               ["ours s2", "40", "14.9"], ["SB3 s0", "26.6", "9.6"], ["SB3 s1", "10.8", "7.2"],
               ["base s0", "28.0", "16.8"]], [0.5, 0.25, 0.25]),
    "f<sub>c90</sub>: the bandwidth where survival first drops below 90%, in Hz.",
    ("confirmed", "Training seed matters a lot: our three seeds span 9.1 to 14.9 Hz, far more than any one "
                  "interval."),
    ("notshown", "That our recipe is more or less robust than SB3's. Three seeds against two cannot say."),
], fig="e_thresholds", split=0.45, src=[("thresholds", "docs/phase2/raw_data/thresholds.csv")])

slide(7, "Survivors slow down", [
    "Among episodes that do not fall, speed declines gently as motors slow: our reference goes from 1.20 m/s "
    "(ideal) to 1.01 m/s at 8 Hz.",
    ("why", "We report speed for survivors separately because a fallen episode's short distance would otherwise "
            "mix “fell” with “slow”."),
    ("notshown", "At very low bandwidth only a few lucky episodes survive, so their average speed is not typical "
                 "of the policy."),
], fig="repo:docs/phase2/figures/p2_degradation_curves.png", layout="top", fig_h=260, src=[REPORT])

slide(7, "A surprise: a little lag can help", [
    "The policy trained without the two Phase 1 fixes survives <b>55%</b> with ideal motors, but <b>87–91%</b> "
    "with 30–40 Hz motors.",
    ("hypothesis", "Its commands slam between the limits. A fast lag smooths that out, which steadies it."),
    ("notshown", "No experiment isolated this. It is a reading of one policy."),
    ("why", "Because of this case, the analysis never assumes that slower always means worse: every 50% crossing "
            "is reported."),
], wide=True, src=[REPORT, AN])

check(7, [
    "Why does “every policy fails by 6 Hz” not mean that a 6 Hz humanoid cannot walk?",
    "Our seed 1 has f_c50 9.1 and SB3 seed 0 has 9.6. Which recipe is better?",
    "Why was no monotonic (always decreasing) curve forced on the data?",
], [
    "These policies never practised with lag.",
    "Cannot be said: the spread between seeds of the same recipe is far larger than this difference.",
    "One policy really did better with mild lag; forcing the shape would have hidden that.",
])

# =================================================================== 8
slide(8, "What one fall looks like", [
    "Frames from a fall at 10 Hz, ending at the moment the episode terminates.",
    ("ul", ["At −1.4 s the walker still looks normal.",
            "Between −0.6 and −0.2 s the torso tips forward.",
            "At 0 s the torso is below the 1.0 m limit."]),
    ("notshown", "One episode is an example. The next slides average over more than a thousand falls."),
], fig="repo:docs/phase2/figures/p2_fall_filmstrip_10hz.png", layout="top", fig_h=170,
    src=[("videos", "docs/phase2/videos/same_10hz_success_vs_failure.mp4")])

slide(8, "When do the falls happen?", [
    "3,300 episodes near the breaking point were re-run with everything recorded: 1,434 ended in a fall.",
    ("table", [["Time of fall", "Share"], ["first 2 s", "9%"], ["2 to 5 s", "37%"], ["after 5 s", "54%"]],
     [0.6, 0.4]),
    ("why", "Motors start at rest (a = 0). If falls came mostly at the start, that choice would be driving the "
            "results. A rule was set: investigate if over half fall in the first 2 s."),
    ("confirmed", "Falls are mostly mid-walk. A separate warm-start test changed survival by only −6 to +4 points."),
], wide=True, src=[("fall_analysis.py", "experiments/phase2/fall_analysis.py"), REPORT])

slide(8, "Lining up the falls", [
    "Each column is a policy family. Every fall is shifted so that time 0 is the fall, then averaged.",
    ("ul", ["<b>Middle row:</b> commands at the limit (dark) climb from about 35–40% to 86–98% over 1.5 s. What the "
            "motor delivers (blue) lags well behind. Dotted: survivors.",
            "<b>Bottom row:</b> torso height is still above 1.15 m half a second before the fall (ours).",
            "<b>Top row:</b> tracking error |u − a| / 0.4, per joint group."]),
    ("confirmed", "Command saturation builds up <b>before</b> the collapse."),
], fig="repo:docs/phase2/figures/p2_falls_aligned.png", split=0.34,
    src=[("fall data", "results/phase2/falls/fall_analysis.json")])

slide(8, "One possible mechanism", [
    ("ol", ["The robot starts to lose balance.",
            "The policy asks for a bigger correction.",
            "The lagged motor delivers it late and only partly.",
            "The error grows, so the policy asks for even more.",
            "Commands hit the limit. There is nothing left to ask for."]),
    ("hypothesis", "Saturation escalation is how slow motors cause falls."),
    ("notshown", "The build-up could instead be the policy <i>reacting</i> to a fall that began for another "
                 "reason. Timing alone cannot tell these apart."),
    ("why", "A causal test would change saturation on purpose (for example by training with a penalty) and see "
            "whether falls change. That was not run."),
], wide=True, src=[REPORT])

slide(8, "The idea we rejected: jitter", [
    ("expected", "The fastest command wiggles are lost most, so episodes with more high-frequency content should "
                 "fall more."),
    ("got", "Fallers and survivors had similar frequency content: above f<sub>c</sub>, 0.18–0.38 against "
            "0.11–0.38 of the signal; above 5 Hz fallers were, if anything, lower. Across policies the "
            "correlation with f<sub>c50</sub> was only 0.20."),
    ("notshown", "Jitter as the explanation of <i>who falls</i> is not supported by this data."),
    "Recording a rejected idea matters as much as recording a supported one.",
], fig="repo:docs/phase2/figures/p2_falls_times_hf.png", split=0.4,
    src=[("fallers vs survivors", "docs/phase2/raw_data/fallers_vs_survivors.csv")])

slide(8, "Correlation across policies, and its weakness", [
    "<b>Spearman's ρ</b> (rho) measures whether two rankings agree: +1 same order, 0 unrelated, −1 reversed.",
    ("table", [["Compared with f_c50", "ρ", "Reading"],
               ["command saturation with ideal motors", "0.71", "more saturating policies tend to break earlier"],
               ["survival with ideal motors", "−0.83", "shakier policies tend to break earlier"],
               ["command content above 5 Hz", "0.20", "little relation"]], [0.42, 0.1, 0.48]),
    ("notshown", "There are only <b>six</b> policies. One point moving could change these numbers a lot, and "
                 "six policies from two recipes are not six independent experiments."),
], wide=True, src=[REPORT])

check(8, [
    "Saturation rises before the torso drops. Why is that still not proof that saturation causes the fall?",
    "What experiment would test the cause?",
    "Why was it important to compare fallers with survivors rather than describe fallers alone?",
], [
    "Both could be caused by an earlier disturbance that the policy is reacting to.",
    "Change saturation on purpose with everything else fixed, then measure falls.",
    "Without the comparison you cannot know whether the pattern is special to falls or present everywhere.",
])

# =================================================================== 9
slide(9, "Pure delay is a different thing", [
    ("table", [["", "Lag (bandwidth)", "Pure delay"],
               ["What arrives", "a smoothed, shrunken version, starting at once",
                "the exact command, but later"],
               ["Parameter", "f_c (Hz)", "milliseconds"]], [0.2, 0.45, 0.35]),
    ("table", [["Delay", "0–3 ms", "6 ms", "9 ms", "15 ms", "30 ms +"],
               ["Survival (5 policies)", "92–100%", "84–100%", "66–100%", "8–84%", "0%"]],
     [0.3, 0.14, 0.14, 0.14, 0.14, 0.14]),
    ("confirmed", "Walking breaks at roughly 9 to 15 ms of pure delay, about one policy decision."),
    ("notshown", "A 10 Hz motor has τ ≈ 16 ms, a similar timescale. That is a comparison of sizes, not evidence "
                 "that delay is the mechanism of the lag results."),
], wide=True, src=[("extensions.py", "experiments/phase2/extensions.py")])

slide(9, "Which joints matter?", [
    "Only one group got slow motors (6 Hz); the rest stayed ideal.",
    ("table", [["Group", "Motors", "Survival (6 policies)"], ["hips", "6", "0 to 6%"],
               ["abdomen", "3", "4 to 94%"], ["knees", "2", "2 to 96%"], ["arms", "6", "70 to 100%"]],
     [0.34, 0.24, 0.42]),
    ("confirmed", "Slowing only the hips reproduces almost the whole failure."),
    ("notshown", "A per-motor ranking: the groups differ in size. Nor how groups interact when slowed together."),
], fig="repo:docs/phase2/figures/p2_delay_and_groups.png", split=0.4,
    src=[("data", "results/phase2/extensions/extensions.json")])

slide(9, "Two findings that look as if they disagree", [
    "Before falls, tracking error rose most in <b>hips and arms</b> in our policies. But slowing only the arms barely matters.",
    "Both are true, because they answer different questions:",
    ("table", [["Measurement", "Question it answers"],
               ["tracking error before a fall", "where do command and motor differ most while falling?"],
               ["slow one group only", "which motors' slowness is enough to cause falls?"]], [0.4, 0.6]),
    "Flailing arms can have large errors as a consequence of a fall. The intervention is the stronger evidence "
    "for what matters.",
    ("key", "Changing something and watching the effect beats observing what goes together."),
], wide=True, src=[REPORT])

check(9, [
    "In what way can a pure delay be worse than a lag with the same timescale, or better?",
    "Why does the arm result change how you read the tracking-error plot?",
], [
    "Delay gives nothing at all for that time but then the full command; lag gives a little immediately but the "
    "full value late. Which hurts more depends on the command, and we did not test it directly.",
    "A large error there need not mean that group is important; it may be a side effect of the fall.",
])

# =================================================================== 10
slide(10, "What Phase 2 established, and what it did not", [
    ("confirmed", "The lag model matches its formula and MuJoCo's own filter, and changes nothing when off."),
    ("confirmed", "Nominal policies break between about 20 and 6 Hz; delay breaks them near 9–15 ms."),
    ("confirmed", "Hips are the group whose slowness matters most."),
    ("confirmed", "Command saturation precedes falls."),
], right_body=[
    ("notshown", "That saturation <i>causes</i> falls."),
    ("notshown", "That any real motor behaves like this filter, or that hardware would fail at these numbers."),
    ("notshown", "That walking with slow motors is infeasible. Only untrained-for motors were tested."),
    ("notshown", "Which training recipe is more robust."),
], src=[REPORT])

slide(10, "What went wrong, and what we changed", [
    ("table", [["Problem", "How it showed", "Fix"],
               ["reward silently changed by the filter", "a test failed (0.18)", "restore the command"],
               ["MuJoCo's timing options 1.5 ms off", "phase −35° or −57°, not −45°", "interval mean"],
               ["timing reference too coarse", "could not choose", "100× finer reference"],
               ["CPU and GPU disagreed", "3 of 7 cells", "noise-floor test; recorded as failed"],
               ["one lucky unperturbed run", "46% against 29–36%", "repeat before interpreting"],
               ["work stopped to wait for review", "machine idle", "keep working; ask for long runs"]],
     [0.4, 0.3, 0.3]),
], wide=True, src=[REPORT, LOG])

slide(10, "The road into Phase 3", [
    "Phase 2 leaves a clear question: <b>if a policy trains with slow motors, can it learn to cope?</b>",
    ("table", [["Phase 2 finding", "What Phase 3 did with it"],
               ["walking breaks between 20 and 6 Hz", "trained with motors in and around that band"],
               ["training seeds differ a lot", "used three training seeds per randomized method"],
               ["near-threshold luck", "compared only large differences"],
               ["saturation precedes falls", "kept recording saturation in evaluations"]], [0.45, 0.55]),
], wide=True, src=[("Phase 3 plan", "docs/phase3/PLAN.md")])

slide(10, "Final check: teach it back", [
    "Do these without the guide, out loud.",
    ("ol", ["Draw the chain from command to torque and explain the lag equation term by term.",
            "Explain what 6 Hz means using both a jump and a wiggle.",
            "Say why we apply the average over each 3 ms step, and how we know it is right.",
            "Take the degradation figure and state one thing it shows and one it does not.",
            "Explain the saturation finding, including why it is not yet a causal claim."]),
    ("key", "Note which one stalls. That is where to go back."),
], wide=True)

for _lesson, _answers in ANSWERS:
    slide(11, f"Answers to knowledge check {_lesson}", [("ol", _answers)], wide=True)
