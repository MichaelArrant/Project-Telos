# Build the scrollable Phase 0 SAC lessons from the 24-page study guide.
from pathlib import Path
from math import exp, pi, sqrt
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor, white
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "phase1" / "study_guide" / "figures"
OUT = HERE / "Phase0_SAC_Slide_Lessons.pdf"
W, H = 960, 540
INK = "#17263a"
MUTED = "#52667c"
TEAL = "#0f766e"
BLUE = "#2e6eaa"
PALE = "#edf5f4"
GRAY = "#d7e1e6"
LIGHT = "#eff3f6"
c = canvas.Canvas(str(OUT), pagesize=(W, H))
c.setTitle("Project Telos: Soft Actor-Critic slide lessons")
c.setAuthor("Project Telos")

def txt(x, y, label, size=20, color=INK, bold=False, align="left"):
    font = "Helvetica-Bold" if bold else "Helvetica"
    c.setFont(font, size)
    c.setFillColor(HexColor(color))
    method = {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[align]
    method(x, H-y-size*.79, label)

def para(x, y, w, label, size=19, color=INK, bold=False, leading=None):
    style = ParagraphStyle("p", fontName="Helvetica-Bold" if bold else "Helvetica",
                           fontSize=size, leading=leading or size*1.28, textColor=HexColor(color),
                           spaceAfter=0)
    p = Paragraph(label, style)
    _, h = p.wrap(w, H)
    assert y+h < H-28, (label, y+h)
    p.drawOn(c,x,H-y-h)
    return y+h

def rect(x,y,w,h,fill,stroke=None):
    c.setFillColor(HexColor(fill)); c.setStrokeColor(HexColor(stroke or fill))
    c.rect(x,H-y-h,w,h,fill=1,stroke=bool(stroke))
def line(x1,y1,x2,y2,color=GRAY,width=1.5):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(width)
    c.line(x1,H-y1,x2,H-y2)
def circle(x,y,r,fill,stroke=None):
    c.setFillColor(HexColor(fill)); c.setStrokeColor(HexColor(stroke or fill))
    c.circle(x,H-y,r,fill=1,stroke=bool(stroke))
def arrow(x1,y1,x2,y2,color=TEAL):
    from math import atan2, cos, sin
    line(x1,y1,x2,y2,color,2.4)
    a=atan2(y2-y1,x2-x1)
    for d in (-.60,.60): line(x2,y2,x2-10*cos(a+d),y2-10*sin(a+d),color,2.4)
def image_crop(path,x,y,w,h):
    im=ImageReader(str(path)); iw,ih=im.getSize()
    scale=max(w/iw,h/ih)
    ww,hh=iw*scale,ih*scale
    c.saveState()
    path_clip=c.beginPath(); path_clip.rect(x,H-y-h,w,h); c.clipPath(path_clip,stroke=0,fill=0)
    c.drawImage(im,x+(w-ww)/2,H-y-h+(h-hh)/2,width=ww,height=hh)
    c.restoreState()

def heading(title, sub=None):
    rect(0,0,W,H,"#ffffff"); rect(0,0,W,7,TEAL)
    txt(45,31,title,33,bold=True)
    if sub: para(46,77,865,sub,19,MUTED,leading=24)
def foot(num, source):
    line(45,500,915,500,GRAY,1)
    txt(45,511,source,10,MUTED)
    txt(915,511,f"{num} / 33",10,MUTED,align="right")
def neural(x,y,w,h):
    # Schematic only: actual actor dimensions appear in the Phase 1 guide.
    cols = [[(x,y+h*.25),(x,y+h*.5),(x,y+h*.75)],
            [(x+w*.5,y+h*.12),(x+w*.5,y+h*.38),(x+w*.5,y+h*.62),(x+w*.5,y+h*.88)],
            [(x+w,y+h*.25),(x+w,y+h*.5),(x+w,y+h*.75)]]
    for left,right in zip(cols,cols[1:]):
        for a in left:
            for b in right: line(*a,*b,"#b5cbc9",1.2)
    for i,col in enumerate(cols):
        for px,py in col: circle(px,py,9,TEAL if i==2 else "#ffffff",TEAL)

# 2. Choice of algorithm
heading("Why we chose SAC for Telos","SAC is the primary algorithm because understanding it deeply is a research goal.")
image_crop(FIG/"robot_front.png",45,133,321,321)
txt(45,466,"Actual MuJoCo Humanoid-v5 render",11,MUTED)
x=400
txt(x,142,"Continuous actions",23,TEAL,True)
para(x,175,510,"Each joint needs a continuously adjustable command. SAC learns a policy for this kind of control.",19,leading=25)
txt(x,238,"Replay of past experience",23,TEAL,True)
para(x,271,510,"SAC can learn from saved interactions, including those collected by earlier versions of the policy.",19,leading=25)
txt(x,335,"Exploration during learning",23,TEAL,True)
para(x,368,510,"Its entropy objective encourages the policy to keep exploring potentially useful actions.",19,leading=25)
para(x,436,510,"We have not established that SAC is better than PPO on this task.",15,MUTED,leading=19)
foot(1,"Sources: Phase 1 report, decision D002; Phase 0 study guide, sections 1-2")
c.showPage()

# 3. Practical actor control
heading("What does the policy actually do?","At each decision, the actor turns an observation of the robot into a motor command.")
# Inputs, actual network schematic, outputs
txt(52,145,"348 observations",25,TEAL,True)
para(52,183,225,"Torso height, joint positions, velocities and other physics information",19,leading=25)
# vector glyphs
for i in range(4):
    for j in range(5): circle(69+j*26,293+i*22,4,"#b4c9d4")
arrow(218,328,331,328)
neural(354,204,245,160)
txt(476,160,"Actor (policy)",25,INK,True,align="center")
txt(476,379,"Learned neural network",16,MUTED,align="center")
arrow(616,328,694,328)
txt(711,145,"17 commands",25,TEAL,True)
para(711,183,199,"One continuously valued command for each actuator",19,leading=25)
for j,length in enumerate([82,121,46]):
    y=287+j*30
    line(716,y,893,y,GRAY,3)
    line(716,y,716+length,y,TEAL,4)
    circle(716+length,y,5,TEAL)
rect(45,414,870,68,PALE)
para(62,429,836,"MuJoCo applies the commands, advances the physics, and returns new observations and rewards. During training, these experiences help improve the policy.",17,INK,leading=22)
foot(2,"Source: Phase 1 study guide and observation/action-space documentation. Network schematic.")
c.showPage()

# 4. Actor versus critic, with actual relationship and data path
heading("The actor and critics have different jobs","The actor decides how to act. The critics estimate how valuable an action is over time.")
txt(54,144,"ACTOR",15,TEAL,True)
txt(54,177,"Choose a motor command",24,INK,True)
para(54,211,386,"Given the current observation, the policy samples a candidate action during training.",20,leading=26)
# visual: several plausible commands on a distribution, one chosen
line(75,355,401,355,GRAY,2)
path=c.beginPath()
for i in range(101):
    val=-1+2*i/100
    xx=75+326*i/100; yy=355-90*exp(-((val-.12)/.43)**2)
    if i==0: path.moveTo(xx,H-yy)
    else: path.lineTo(xx,H-yy)
c.setStrokeColor(HexColor(TEAL)); c.setLineWidth(3); c.drawPath(path)
circle(280,355,6,TEAL)
txt(238,371,"Sampled action",14,TEAL,True)
arrow(421,310,484,310,TEAL)
line(480,145,480,272,GRAY,1)
line(480,350,480,392,GRAY,1)
txt(509,144,"CRITICS",15,BLUE,True)
txt(509,177,"Evaluate state and action",24,INK,True)
para(509,211,390,"Two networks learn from experience to estimate the long-term value of that action.",20,leading=26)
for y,label in [(293,"Critic 1"),(340,"Critic 2")]:
    circle(526,y+13,12,BLUE)
    txt(548,y+2,label,18,INK,True)
    arrow(639,y+12,681,y+12,BLUE)
    txt(696,y+2,"Value estimate",17,BLUE)
rect(45,414,870,68,PALE)
para(62,429,836,"The actor learns to favor valuable actions using the lower of the two critic estimates, which helps limit optimistic value estimates.",18,INK,leading=23)
foot(3,"Sources: Phase 0 study guide, twin critics and actor loss; src/telos_sac/sac.py")
c.showPage()

# 5. Intuitive entropy explanation, not bar chart or advanced derivation
heading("What makes Soft Actor-Critic soft?","SAC rewards high-value behavior while also encouraging entropy in the policy during training.")
def curve(x,y,w,h,sigma,col):
    # Same display ranges, illustrative pre-squash one-dimensional distributions.
    line(x,y+h,x+w,y+h,GRAY,1.5)
    shape=c.beginPath(); shape.moveTo(x,H-(y+h))
    curvepts=[]
    for i in range(151):
        val=-1.2+2.4*i/150
        den=exp(-val**2/(2*sigma**2))/(sqrt(2*pi)*sigma)
        px=x+w*i/150; py=y+h-den*h/2.45
        curvepts.append((px,py))
        shape.lineTo(px,H-py)
    shape.lineTo(x+w,H-(y+h)); shape.close()
    c.setFillColor(HexColor("#def1ee" if col==TEAL else "#e3edf5"))
    c.drawPath(shape,fill=1,stroke=0)
    path=c.beginPath()
    for i,(px,py) in enumerate(curvepts):
        (path.moveTo if i==0 else path.lineTo)(px,H-py)
    c.setStrokeColor(HexColor(col)); c.setLineWidth(3); c.drawPath(path)
txt(64,146,"Lower entropy",24,TEAL,True)
txt(516,146,"Higher entropy",24,BLUE,True)
para(64,183,380,"More concentrated action distribution",18,MUTED)
para(516,183,390,"More spread-out action distribution",18,MUTED)
curve(64,217,380,128,.20,TEAL); curve(516,217,380,128,.48,BLUE)
txt(254,357,"Possible motor command",15,MUTED,align="center")
txt(706,357,"Possible motor command",15,MUTED,align="center")
rect(45,402,870,74,PALE)
para(62,414,836,"<b>Temperature</b> controls the weight of entropy. The policy balances expected return with exploration. The following lessons derive the objective and update rules.",19,INK,leading=24)
foot(4,"Source: Phase 0 study guide, sections 1 and 2. Illustrative distributions, not learned policy output.")
c.showPage()

# Mathematics: each slide builds on the corresponding page of the detailed guide.
from io import BytesIO
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from reportlab.pdfbase.pdfmetrics import stringWidth
from PIL import Image, ImageOps, ImageDraw
import numpy as np

def equation(expr,x,y,w,h=64,size=27,color=INK):
    """Render mathematical notation at high resolution, with explicit size bounds."""
    buf=BytesIO()
    math_to_image("$"+expr+"$",buf,prop=FontProperties(size=size),dpi=220,color=color,format="png")
    buf.seek(0)
    im=Image.open(buf).convert("RGBA")
    # Retain transparent mathtext backgrounds so equations sit naturally in panels.
    iw,ih=im.size
    k=min(w/iw,h/ih,72/220)
    c.drawImage(ImageReader(im),x+(w-iw*k)/2,H-y-(h+ih*k)/2,iw*k,ih*k,mask="auto")

def start(title,subtitle):
    rect(0,0,W,H,"#ffffff"); rect(0,0,W,7,TEAL)
    fs=32
    while stringWidth(title,"Helvetica-Bold",fs)>870: fs-=1
    txt(45,31,title,fs,bold=True)
    bottom=para(46,77,865,subtitle,19,MUTED,leading=23)
    assert bottom<=123,(title,bottom)

def label(x,y,text,color=TEAL):
    txt(x,y,text,19,color,True)

def desc(x,y,w,s,size=20,color=INK,maxbottom=430):
    b=para(x,y,w,s,size,color,leading=size*1.28)
    assert b<=maxbottom,(s,b,maxbottom)
    return b

def note(msg,y=438):
    rect(45,y,870,490-y,PALE)
    desc(61,y+9,840,msg,15,INK,486)

def finish(n,pg):
    foot(n,"Detailed SAC study guide, "+pg+" | Illustrations and worked examples are educational, not experiment results.")
    c.showPage()

def box(x,y,w,h,title,body,fill=LIGHT,size=20):
    rect(x,y,w,h,fill)
    label(x+16,y+13,title)
    desc(x+16,y+47,w-32,body,size,maxbottom=y+h-11)

def tbl(x,y,widths,headers,rows,rh=40,size=18):
    for i,row in enumerate([headers]+rows):
        off=x
        for j,(wd,val) in enumerate(zip(widths,row)):
            rect(off,y+i*rh,wd,rh,INK if i==0 else ("#f0f5f6" if i%2 else "#ffffff"))
            b=para(off+9,y+i*rh+9,wd-18,str(val),size,"#ffffff" if i==0 else INK,i==0,leading=size*1.12)
            assert b<=y+(i+1)*rh-3,(val,b,y+(i+1)*rh)
            off+=wd
        line(x,y+(i+1)*rh,x+sum(widths),y+(i+1)*rh,GRAY,.8)

def flow(items,y=179,x=45,w=870,h=104):
    gap=32; bw=(w-gap*(len(items)-1))/len(items)
    for i,(title,body) in enumerate(items):
        xx=x+i*(bw+gap)
        rect(xx,y,bw,h,PALE if i%2==0 else LIGHT)
        desc(xx+10,y+10,bw-20,"<b>"+title+"</b>",17,TEAL,y+42)
        desc(xx+10,y+37,bw-20,body,16,maxbottom=y+h-5)
        if i<len(items)-1: arrow(xx+bw+3,y+h/2,xx+bw+gap-3,y+h/2)

def curve_panel(x,y,w,h,xmin,xmax,ymin,ymax,curves):
    line(x,y+h,x+w,y+h,GRAY,1.5); line(x,y,x,y+h,GRAY,1.5)
    for fn,col in curves:
        path=c.beginPath()
        for j,v in enumerate(np.linspace(xmin,xmax,151)):
            px=x+w*j/150; py=y+h-h*(fn(v)-ymin)/(ymax-ymin)
            (path.moveTo if j==0 else path.lineTo)(px,H-py)
        c.setStrokeColor(HexColor(col)); c.setLineWidth(3); c.drawPath(path)

# 5: objective
start("The maximum-entropy objective","First define the learning goal. SAC adds entropy to the usual discounted reward objective.")
label(59,137,"Conventional reinforcement learning")
equation(r"J(\pi)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty}\gamma^t r_t\right]",65,161,830,68,28)
line(60,240,900,240,GRAY)
label(59,254,"Maximum-entropy reinforcement learning")
equation(r"J(\pi)=\mathbb{E}_{\pi}\left[\sum_{t=0}^{\infty}\gamma^t(r_t+\alpha H(\pi(\cdot|s_t)))\right]",49,274,862,64,27)
box(58,350,410,81,"Reward","Seek valuable behavior.",size=17)
box(492,350,410,81,"Entropy","Encourage a diverse policy.",size=17)
note("Gamma discounts future terms. Alpha weights entropy relative to reward; it is not the learning rate.")
finish(5,"p. 3, Section 1.1")

# 6: expectation
start("Expected reward: weight each possible action","The expectation is a probability-weighted average, not the reward of just the best action.")
equation(r"\mathbb{E}_{a\sim\pi}[r(s,a)]=\sum_a \pi(a|s)r(s,a)",56,130,848,70,28)
tbl(45,212,[226,210,210,224],["Action","Probability","Reward","Contribution"],[["A","0.8","10","8.0"],["B","0.2","6","1.2"]],48,19)
equation(r"0.8(10)+0.2(6)=9.2",76,366,800,55,27,TEAL)
note("This two-action example is discrete for intuition. SAC estimates continuous expectations using sampled actions.")
finish(6,"p. 4, Section 1.2")

# 7: entropy
start("Entropy measures uncertainty in a policy","Surprisal measures how unexpected one outcome is. Entropy is average surprisal across the distribution.")
equation(r"H(\pi)=-\sum_a\pi(a|s)\ln\pi(a|s)",45,127,870,61,29)
tbl(61,202,[285,292,293],["A / B probabilities","Calculation","Entropy (nats)"],[["100% / 0%","-1 ln(1)","0"],["80% / 20%","-0.8 ln(0.8) - 0.2 ln(0.2)","0.5004"],["50% / 50%","-2(0.5 ln(0.5))","0.6931"]],45,17)
label(61,393,"90% / 10% example")
desc(61,419,840,"Rare outcome surprisal = 2.3026; common outcome = 0.1054; weighted entropy = 0.3251 nats.",17,maxbottom=472)
finish(7,"p. 4, Section 1.2")

# 8: temperature vs learning rate and gamma
start("Temperature, learning rate and discount are different","Three scalars, three different roles. Changing one is not equivalent to changing another.")
box(45,130,280,112,"Alpha: temperature","Weight of entropy in the objective.",size=18)
box(340,130,280,112,"Eta: learning rate","Step size for a parameter update.",size=18)
box(635,130,280,112,"Gamma: discount","Weight of future reward and entropy.",size=18)
equation(r"\theta\leftarrow\theta-\eta\nabla_\theta L",45,248,870,47,25)
tbl(58,302,[280,180,180,230],["Policy","Expected reward","Entropy","Reward + 2H"],[["A (80/20)","10.0","0.5004","11.0008"],["B (50/50)","9.8","0.6931","11.1862"]],42,17)
note("At alpha = 2, B wins despite lower reward. The preference switches near alpha = 1.038; eta is unrelated.")
finish(8,"p. 5, Section 1.3")

# 9 automatic alpha intuition
start("Automatic temperature behaves like feedback","SAC can learn how much weight to place on entropy instead of fixing that weight by hand.")
flow([("Observe","Estimate the current policy entropy."),("Compare","Compare entropy with the chosen target."),("Adjust","Change alpha to correct the error.")],154,h=113)
box(57,292,412,126,"Entropy below target","Increase alpha: reward entropy more strongly during actor learning.",size=19)
box(491,292,412,126,"Entropy above target","Decrease alpha: give return relatively more influence.",size=19)
note("Unlike epsilon-greedy, alpha is not a random-action probability. It may rise or fall; this is not literal PID.")
finish(9,"p. 6, Section 1.4")

# 10 hard vs soft
start("Hard maximum versus soft maximum","In a discrete example, hard maximization chooses the best action; the soft objective values alternatives too.")
label(56,132,"Hard value")
equation(r"V^*(s)=\max_a Q(s,a)",56,155,402,79,27)
label(500,132,"Soft value")
equation(r"V_{\mathrm{soft}}^*(s)=\alpha\ln\sum_a e^{Q(s,a)/\alpha}",485,155,430,79,24)
line(480,130,480,238,GRAY)
label(56,256,"Four actions, Q-values = 10, 9, 5, 1")
tbl(56,283,[248,155,155,155,157],["Method","A","B","C","D"],[["Hard max","100%","0%","0%","0%"],["Epsilon-greedy (0.2)","85%","5%","5%","5%"],["Soft policy (alpha = 1)","72.74%","26.76%","0.49%","0.01%"]],37,16)
note("As alpha approaches zero from above, soft value approaches hard max. Epsilon-greedy here includes the best action in its random branch.")
finish(10,"p. 7, Section 1.5")

# 11 derive soft policy
start("Where the softmax policy comes from","Maximize expected Q plus entropy, subject to probabilities summing to one. This is discrete intuition.")
label(58,130,"1. Constrained optimization")
equation(r"\max_{p}\ \sum_a p_aQ_a-\alpha\sum_a p_a\ln p_a,\quad \sum_a p_a=1",50,153,860,59,25)
label(58,222,"2. Set the Lagrangian derivative to zero")
equation(r"Q_a-\alpha(\ln p_a+1)+\lambda=0",56,242,848,57,26)
label(58,309,"3. Normalize the exponentials")
equation(r"\pi^*(a|s)=\frac{e^{Q(s,a)/\alpha}}{\sum_b e^{Q(s,b)/\alpha}}",56,330,848,93,27,TEAL)
note("Practical SAC uses a neural stochastic actor for continuous actions; it does not enumerate motor-command combinations.")
finish(11,"p. 7, Section 1.5")

# 12 policy classification
start("On-policy versus off-policy learning","The distinction is which policy is being evaluated or improved, not whether the agent explores.")
box(45,127,420,106,"On-policy: SARSA","Use the action actually selected by the behavior policy.",size=18)
box(495,127,420,106,"Off-policy: Q-learning","Use the greedy target, even if the behavior chose something else.",size=18)
equation(r"Q\leftarrow Q+\eta[r+\gamma Q(s',a')-Q]",50,237,413,57,20)
equation(r"Q\leftarrow Q+\eta[r+\gamma\max_bQ(s',b)-Q]",495,237,420,57,20)
tbl(45,304,[326,272,272],["Next action estimates","SARSA","Q-learning"],[["Left = 10; right = 4","Behavior chose right","Target chooses left"],["Bootstrap value","4","10"] ],43,18)
note("PPO and SARSA are on-policy; DQN and SAC are off-policy. Replay and LSTMs are not definitions of off-policy learning.")
finish(12,"p. 8, Section 1.6")

# 13 experience replay
start("Experience replay: old data, fresh actions","The replay buffer stores the actual transitions. Learning uses recorded data and newly sampled policy actions.")
flow([("Actor","Samples a motor action"),("MuJoCo","Returns the next state and reward"),("Replay buffer","Stores transition and termination flag"),("Random batch","Feeds network updates")],132,h=105)
equation(r"(s_t,a_t,r_t,s_{t+1},d_t)\in\mathcal{D}",45,242,870,55,26)
tbl(45,303,[310,560],["Update","Which action?"],[["Critic prediction","Recorded action at the replay state"],["Critic target","Fresh action at the next state"],["Actor and temperature","Fresh action at the current replay state"]],32,17)
note("Replay reuses experience and reduces temporal correlation. It cannot supply experience the policy never explored.")
finish(13,"p. 10, Section 2.2")

# 14 soft value
start("Soft state value adds entropy to expected Q","Q estimates value after taking a particular action; V averages that value across the policy's actions.")
label(56,130,"Conventional state value")
equation(r"V^\pi(s)=\sum_a\pi(a|s)Q^\pi(s,a)",45,150,870,57,26)
label(56,220,"Add the entropy term, then combine the sums")
equation(r"V^\pi(s)=\sum_a\pi(a|s)Q^\pi(s,a)+\alpha H(\pi(\cdot|s))",45,241,870,59,24)
equation(r"=\sum_a\pi(a|s)[Q^\pi(s,a)-\alpha\ln\pi(a|s)]",45,299,870,52,25)
rect(45,361,870,67,PALE)
equation(r"V^\pi(s)=\mathbb{E}_{a\sim\pi}[Q^\pi(s,a)-\alpha\ln\pi(a|s)]",56,365,848,59,27,TEAL)
note("This convention places current entropy in V and future entropy in Q. For continuous actions, replace sums with integrals.")
finish(14,"p. 9, Section 2.1")

# 15 soft bellman target
start("The soft Bellman target: reward + future value","The critic learns by bootstrapping from a new action at the next observed state.")
equation(r"Q^\pi(s,a)=\mathbb{E}[r+\gamma\mathbb{E}_{a'\sim\pi}[Q^\pi(s',a')-\alpha\ln\pi(a'|s')]]",45,125,870,65,24)
equation(r"y=r+\gamma(1-d)[Q(s',a')-\alpha\ln\pi(a'|s')]",45,196,870,58,27,TEAL)
label(55,267,"Worked discrete example")
desc(55,294,850,"Reward = 2, gamma = 0.99, not terminal, next Q = 10, action probability = 0.2, alpha = 0.5.",18,maxbottom=343)
box(45,345,420,82,"Conventional target","2 + 0.99(10) = 11.9000",size=17)
box(495,345,420,82,"Soft target","2 + 0.99[10 - 0.5 ln(0.2)] = 12.6967",size=17)
note("The extra 0.7967 is the entropy contribution, not environmental reward. True termination sets the bootstrap term to zero.")
finish(15,"p. 9, Section 2.1")

# 16 twin Q
start("Why SAC uses two critics","An actor can exploit an overly optimistic critic. Using the lower prediction reduces that incentive.")
equation(r"Q_{\min}(s,a)=\min_{i\in\{1,2\}}Q_{\phi_i}(s,a)",45,121,870,57,27)
tbl(45,192,[150,180,180,180,180],["Action","True value","Critic 1","Critic 2","Minimum"],[["A","10","10","11","10"],["B","10","14","9","9"],["C","10","6","11","6"]],37,18)
box(45,348,425,84,"Benefit","B's optimistic estimate is suppressed.",size=15)
box(490,348,425,84,"Trade-off","C's genuinely good action is underrated.",size=15)
note("Both critics train. The lower value is not guaranteed correct. This differs from PPO ratio clipping and Double DQN.")
finish(16,"p. 11, Section 2.3")

# 17 target networks
start("Slow target networks stabilize bootstrapping","Separate target critics start as copies of the online critics, then track them gradually.")
equation(r"\bar{\phi}_i\leftarrow\tau\phi_i+(1-\tau)\bar{\phi}_i",45,124,870,56,29,TEAL)
label(58,190,"Online weight = 10; old target = 4; tau = 0.005")
equation(r"\bar{\phi}_{\mathrm{new}}=0.005(10)+0.995(4)=4.03",45,213,870,56,26)
# Exponential tracking of a fixed online weight, compared with a faster target.
curve_panel(74,288,470,116,0,100,4,10,[(lambda k:10-6*(1-.005)**k,TEAL),(lambda k:10-6*(1-.05)**k,BLUE)])
txt(64,280,"10",12,MUTED,align="right"); txt(64,397,"4",12,MUTED,align="right")
txt(74,411,"0",12,MUTED); txt(544,411,"100 updates",12,MUTED,align="right")
label(589,291,"Tracking speed")
line(590,325,624,325,BLUE,3);txt(635,316,"tau = 0.05",17,BLUE)
line(590,353,624,353,TEAL,3);txt(635,344,"tau = 0.005",17,TEAL)
desc(587,374,312,"Tau = 0 freezes; tau = 1 instantly copies.",17,maxbottom=429)
note("Polyak averaging is first-order smoothing. Tau here is dimensionless, unlike the physical actuator time constant in Telos.")
finish(17,"p. 12, Section 2.4")

# 18 critic loss
start("Critic training is a regression problem","Train each online critic to fit the shared detached target. Target networks have no independent optimizer.")
equation(r"y=r+\gamma(1-d)[\min_i Q_{\bar{\phi}_i}(s',a')-\alpha\ln\pi_\theta(a'|s')]",45,121,870,57,24)
equation(r"L_Q(\phi_i)=\frac{1}{N}\sum_{j=1}^N[Q_{\phi_i}(s_j,a_j)-y_j]^2",45,178,870,57,26,TEAL)
tbl(45,244,[195,225,225,225],["Transition","Target y","Critic 1","Critic 2"],[["1","10","8","11"],["2","15","12","13"],["3","20","22","17"]],36,18)
label(45,397,"Mean squared error:  critic 1 = 5.6667    |    critic 2 = 4.6667")
note("Update each critic using its loss gradient. Stop gradients through y; the actor, temperature and target critics do not receive this update.")
finish(18,"pp. 12-13, Sections 2.4-2.5")

# 19 Gaussian
start("The continuous actor predicts a distribution","For 17 actuator commands, the actor predicts 17 means and 17 log standard deviations.")
flow([("Observation","348 inputs"),("Actor network","Learned weights"),("Two outputs","17 means + 17 log standard deviations")],125,h=97)
equation(r"Z\sim\mathcal{N}(\mu,\sigma^2),\quad \sigma=\exp(\ln\sigma)>0",45,229,870,54,26)
curve_panel(58,303,453,103,-2.5,3.1,0,1.5,[(lambda z:exp(-.5*((z-.3)/.3)**2)/(.3*sqrt(2*pi)),TEAL),(lambda z:exp(-.5*((z-.3)/.8)**2)/(.8*sqrt(2*pi)),BLUE)])
txt(58,414,"Raw action sample z",15,MUTED); circle(285,405,4,INK); txt(285,414,"mean = 0.3",13,MUTED,align="center")
line(548,308,582,308,TEAL,3);txt(592,299,"Same mean, narrower spread",17,TEAL)
line(548,340,582,340,BLUE,3);txt(592,331,"Same mean, wider spread",17,BLUE)
equation(r"H(Z)=\frac{1}{2}\ln(2\pi e\sigma^2)",545,361,360,55,24)
note("A larger standard deviation increases raw Gaussian entropy. After tanh squashing the relationship need not remain monotonic.")
finish(19,"p. 14, Section 2.6")

# 20 sampling
start("From Gaussian sample to bounded motor command","Sample in unbounded coordinates, squash to normalized coordinates, then scale to the MuJoCo command range.")
flow([("Actor outputs","Mean 0.5, std. dev. 0.2"),("Raw sample","Noise 1.5; z = 0.8"),("Normalized action","tanh(0.8) = 0.6640"),("Environment","0.4 x 0.6640 = 0.2656")],133,h=112)
equation(r"\epsilon\sim\mathcal{N}(0,1),\quad z=\mu+\sigma\epsilon,\quad a=\tanh z,\quad u=0.4a",45,248,870,60,24)
curve_panel(64,321,450,93,-4,4,-.41,.41,[(lambda z:.4*np.tanh(z),TEAL)])
txt(53,313,"0.4",12,MUTED,align="right"); txt(53,399,"-0.4",12,MUTED,align="right")
px=64+450*(.8+4)/8; py=321+93*(.41-.4*np.tanh(.8))/.82
circle(px,py,5,BLUE);txt(px+10,py+5,"sample",12,BLUE)
txt(64,418,"-4",12,MUTED);txt(288,418,"Raw z",13,MUTED,align="center");txt(514,418,"+4",12,MUTED,align="right")
desc(548,318,350,"The action is normalized to (-1, 1), then converted to the actual [-0.4, 0.4] command bounds.",20,maxbottom=430)
note("Temperature influences learned spread indirectly; it does not set sigma. The critic's action coordinates must match replay.")
finish(20,"p. 15, Section 2.6")

# 21 actor loss
start("The actor loss trades off value and entropy","The actor generates a fresh action at a replay state, then asks the two online critics to evaluate it.")
label(55,128,"Maximize soft value")
equation(r"J_\pi(\theta)=\mathbb{E}_{s\sim\mathcal{D},a\sim\pi_\theta}[Q_{\min}(s,a)-\alpha\ln\pi_\theta(a|s)]",45,151,870,60,25)
label(55,224,"Optimizers minimize: negate the objective")
equation(r"L_\pi(\theta)=\mathbb{E}[\alpha\ln\pi_\theta(a|s)-\min_i Q_{\phi_i}(s,a)]",45,245,870,63,27,TEAL)
box(45,320,420,107,"Entropy term","The expected log density penalizes low entropy when temperature is positive.",size=18)
box(495,320,420,107,"Value term","Negative Q means a high value reduces the actor loss.",size=18)
note("Critic weights and temperature are fixed during the actor update; gradients still flow through the critics' action inputs.")
finish(21,"p. 16, Section 2.7")

# 22 actor example
start("Actor loss: a two-action worked example","The actor minimizes the expected loss of the whole distribution, not the smallest individual term.")
tbl(45,127,[350,260,260],["Quantity (alpha = 1)","Action A","Action B"],[["Critic estimates","12, 10","11, 9"],["Minimum Q","10","9"],["Probability","0.9","0.1"],["Log probability","-0.1054","-2.3026"],["Individual loss","-10.1054","-11.3026"]],37,18)
equation(r"L_\pi=0.9(-10.1054)+0.1(-11.3026)=-10.2251",45,354,870,57,25)
note("Even though B has the smaller individual loss, the optimum is a mixture: P(A) = 0.7311 at alpha = 1, using the softmax result.")
finish(22,"p. 16, Section 2.7")

# 23 reparameterization
start("Reparameterization: make sampling differentiable","Move the randomness into a fixed noise draw. The sampled action still depends on the actor's learned outputs.")
equation(r"\epsilon\sim\mathcal{N}(0,1),\quad z=\mu_\theta(s)+\sigma_\theta(s)\epsilon,\quad a=\tanh z",45,128,870,60,25)
# Two independent sources feed the differentiable sampled action.
rect(45,198,240,65,PALE); label(56,206,"Actor outputs")
txt(56,234,"Mean and standard deviation",15)
rect(45,276,240,65,LIGHT); label(56,284,"Independent noise")
txt(56,312,"Sample once; hold fixed",15)
rect(376,231,230,79,PALE); label(387,241,"Action")
txt(387,273,"Compute z and tanh(z)",16)
rect(686,231,229,79,LIGHT); label(697,241,"Online critic")
txt(697,273,"Evaluate Q(s, a)",16)
arrow(288,230,371,250); arrow(288,309,371,290); arrow(609,271,681,271)
txt(480,348,"Gradient: critic action input back to actor outputs (not noise)",17,BLUE,True,align="center")
equation(r"\frac{\partial z}{\partial\mu}=1,\quad \frac{\partial z}{\partial\sigma}=\epsilon,\quad \frac{\partial a}{\partial z}=1-\tanh^2 z",45,369,870,59,25)
note("Direct black-box sampling need not preserve this path. No gradient through the physics simulator is needed.")
finish(23,"p. 17, Section 2.8")

# 24 chain rule
start("Chain rule: which way should the actor change?","For the Q part of actor loss, follow the gradient from the critic, through the action, back to actor outputs.")
equation(r"\frac{dQ(s,a_\theta)}{d\theta}=\frac{\partial Q}{\partial a}\frac{\partial a}{\partial z}\frac{\partial z}{\partial\theta}",45,123,870,69,29)
label(56,202,"Example: mean 0.5, sigma 0.2, fixed noise 1.5")
desc(56,231,850,"z = 0.8; a = 0.6640; tanh derivative = 0.5591. Assume Q(s,a) = 3a + 2. Actor predicts b = ln sigma.",19,maxbottom=288)
rect(45,294,420,132,LIGHT);rect(495,294,420,132,LIGHT)
label(62,306,"Mean output")
label(512,306,"Log standard deviation output")
equation(r"\frac{\partial(-Q)}{\partial\mu}=-3(0.5591)=-1.6772",52,339,405,66,23,TEAL)
equation(r"\frac{\partial(-Q)}{\partial b}=-3(0.5591)(0.2)(1.5)=-0.5031",503,339,403,66,22,TEAL)
note("These are only the Q-term gradients. The entropy term contributes additional gradients to the same actor outputs.")
finish(24,"p. 17, Section 2.8")

# 25 tanh change of variables
start("Tanh squashing changes the probability density","Equal-width intervals in raw coordinates do not map to equal-width intervals after tanh. Probability is conserved.")
# Two neighborhoods illustrate different compression in the normalized coordinate.
curve_panel(60,135,385,190,-3,3,-1.02,1.02,[(lambda z:np.tanh(z),TEAL)])
txt(46,129,"+1",13,MUTED,align="right");txt(46,316,"-1",13,MUTED,align="right")
for z,col in [(-.5,BLUE),(2,TEAL)]:
    a0=float(np.tanh(z)); a1=float(np.tanh(z+.5))
    px0=60+385*(z+3)/6; px1=60+385*(z+.5+3)/6
    py0=135+190*(1.02-a0)/2.04; py1=135+190*(1.02-a1)/2.04
    line(px0,325,px0,py0,col); line(px1,325,px1,py1,col)
    line(px0,333,px1,333,col,4)
    line(60,py0,px0,py0,col);line(60,py1,px1,py1,col)
    line(52,py0,52,py1,col,5)
txt(248,347,"Equal raw widths",16,MUTED,align="center"); txt(248,371,"Blue: wider mapped interval; teal: compressed",14,MUTED,align="center")
label(492,137,"Conservation of probability")
equation(r"p_A(a)\,da=p_Z(z)\,dz",483,159,432,54,27)
equation(r"p_A(a)=\frac{p_Z(z)}{1-\tanh^2 z}",483,221,432,75,29,TEAL)
desc(500,306,400,"At saturation, a similar raw interval compresses into a much narrower normalized interval. Density increases accordingly.",19,maxbottom=425)
note("Probability mass stays the same; density changes. The log-density correction follows by taking the natural logarithm.")
finish(25,"p. 18, Section 2.8")

# 26 joint log density
start("The corrected log density used by SAC","The log density must describe the squashed action actually used in the loss, not the raw Gaussian sample.")
equation(r"\ln\pi_\theta(a|s)=\ln p_Z(z|s)-\ln(1-\tanh^2 z)",45,123,870,55,27,TEAL)
equation(r"\ln\pi_\theta(a|s)=\sum_{k=1}^{m}[-\frac{1}{2}\epsilon_k^2-\ln\sigma_k-\frac{1}{2}\ln(2\pi)-\ln(1-\tanh^2 z_k)]",45,185,870,65,23)
tbl(45,266,[620,250],["Single-dimension example: z = 0.8","Value"],[["Raw Gaussian log density","-0.43450"],["Tanh correction: -ln(1 - tanh^2 z)","+0.58151"],["Corrected log density","+0.14701"]],38,18)
note("The joint log density sums 17 normalized-action terms. Density can exceed one. Scaling to environment coordinates adds -ln(0.4) per dimension.")
finish(26,"p. 18, Section 2.8")

# 27 full actor gradient
start("Complete the actor gradient: value plus entropy","The previous example omitted the entropy term. Now include the derivative of the corrected log density.")
equation(r"\frac{\partial\ln\pi}{\partial\mu}=2\tanh z,\quad \frac{\partial\ln\pi}{\partial b}=-1+2\tanh z\,\sigma\epsilon",45,125,870,73,25)
desc(55,206,850,"For z = 0.8, sigma = 0.2, noise = 1.5, alpha = 0.2 and Q = 3a + 2:",20,maxbottom=250)
tbl(45,255,[350,260,260],["Gradient contribution","Mean output","Log std. dev."],[["Q term","-1.6772","-0.5031"],["Log-density derivative","+1.3281","-0.6016"],["Full loss gradient (alpha = 0.2)","-1.4116","-0.6235"]],43,18)
note("Backpropagation continues from both output derivatives into the actor weights. The critics remain frozen, but their action derivatives are used.")
finish(27,"p. 18, Section 2.8")

# 28 temperature objective
start("Temperature optimization: derive the update direction","The temperature acts as a positive multiplier on the entropy constraint rather than an independent neural network.")
equation(r"H_{\mathrm{current}}=-\mathbb{E}[\ln\pi_\theta(a|s)]",45,121,870,48,26)
equation(r"L_\alpha=-\mathbb{E}[\alpha(\ln\pi_\theta(a|s)+H_{\mathrm{target}})]=\alpha(H_{\mathrm{current}}-H_{\mathrm{target}})",45,171,870,60,24)
equation(r"\frac{\partial L_\alpha}{\partial\alpha}=H_{\mathrm{current}}-H_{\mathrm{target}}",45,231,870,52,26,TEAL)
tbl(45,292,[290,193,193,194],["Direct-alpha example","Below target","On target","Above target"],[["Current entropy, target = 0.6","0.2","0.6","0.7"],["Entropy error / gradient","-0.4","0","+0.1"],["New alpha (0.5, eta = 0.1)","0.54","0.50","0.49"]],35,16)
note("A negative gradient increases alpha under gradient descent. The guide's direct-alpha example illustrates direction, not Telos's actual optimizer.")
finish(28,"p. 19, Section 2.9")

# 29 log temperature
start("Practical SAC learns log temperature","Optimize a freely trainable scalar beta so exponentiation always yields a positive temperature.")
equation(r"\beta=\ln\alpha,\quad \alpha=e^\beta>0",45,122,870,56,28)
label(53,185,"Common log-temperature surrogate")
equation(r"L_\beta=-\mathbb{E}[\beta\,\mathrm{stopgrad}(\ln\pi_\theta(a|s)+H_{\mathrm{target}})]",45,206,870,62,25)
equation(r"\frac{\partial L_\beta}{\partial\beta}=H_{\mathrm{current}}-H_{\mathrm{target}}",45,271,870,61,26,TEAL)
box(45,344,420,84,"Direct alpha example","0.5 - 0.1(-0.4) = 0.54",size=17)
box(495,344,420,84,"Log-alpha example","exp(ln(0.5) + 0.04) = 0.5204",size=17)
note("The direction is identical, but the magnitude differs. Differentiating the direct substitution would include a factor of alpha.")
finish(29,"p. 20, Section 2.9")

# 30 differential entropy
start("Why differential entropy can be negative","Continuous density is not probability mass. Entropy depends on the coordinate system and can be negative.")
equation(r"H(A)=-\int p_A(a)\ln p_A(a)\,da=-\mathbb{E}[\ln p_A(A)]",45,124,870,64,27)
box(45,205,420,152,"Uniform interval","Width w = 0.5, density = 2. The area is one, so this is a valid probability distribution.",size=19)
rect(495,205,420,152,LIGHT)
label(511,218,"Differential entropy")
equation(r"H=\ln w=\ln(0.5)=-0.6931",502,258,406,72,24,TEAL)
label(54,373,"Telos: 17 normalized action dimensions")
equation(r"H_{\mathrm{target}}=-m=-17",45,390,870,42,27)
note("An entropy estimate of -20 is below -17: increase alpha. The -17 heuristic is not evidence of an optimal entropy target.")
finish(30,"p. 20, Section 2.9")

# 31 architecture recap
start("One replay batch, three optimization processes","The five networks and one temperature scalar have distinct responsibilities and update boundaries.")
tbl(45,127,[250,195,425],["Component","Count","How it changes"],[["Actor","1 network","Minimize actor loss; update theta"],["Online critics","2 networks","Minimize regression losses; update phi 1 and 2"],["Target critics","2 networks","Polyak averaging; no independent optimizer"],["Temperature","1 scalar","Minimize log-temperature loss; update beta"]],37,17)
label(45,319,"All three losses use replay data, with different action sources")
for x,title,body in [(45,"Critic loss","Recorded action; fresh next action for target."),(340,"Actor loss","Fresh action at the replay state."),(635,"Temperature loss","Detached log density of a fresh policy action.")]:
    rect(x,347,280,81,LIGHT)
    txt(x+12,354,title,17,TEAL,True)
    desc(x+12,378,256,body,16,maxbottom=424)
note("Target critics track their online counterparts by Polyak averaging. The exact update order and action reuse may vary.")
finish(31,"p. 21, Section 2.10")

# 32 symbol reference
start("Keep these symbols straight","The notation separates environment data, policy outputs and the parameters actually being optimized.")
tbl(45,125,[214,656],["Symbol / reading","Role"],[["s, a, r, s', d","Recorded transition in the replay buffer"],["a' / a-tilde","Fresh action at next state / fresh action at current state"],["z, a, u","Raw sample, normalized action, environment command"],["theta / phi / phi bar","Actor, online critic and target critic parameters"],["alpha / beta / eta","Temperature, log temperature and learning rate"],["gamma / tau","Discount factor and Polyak averaging coefficient"],["mu / sigma / epsilon","Gaussian mean, standard deviation and sampled noise"],["y / Q / V","Detached target, state-action value, state value"]],34,16)
note("The original guide has the full two-page symbol glossary (pp. 22-23), including indices, stop-gradient and alternate uses of epsilon.")
finish(32,"pp. 22-23, Appendix A.1-A.2")

# 33 review
start("Before moving on: explain, don't just memorize","Section 3 will walk through a complete numerical SAC update. First make sure the concepts are understood.")
box(45,129,420,132,"Foundations","Explain entropy vs. temperature vs. learning rate; hard vs. soft max; and why replay is not the definition of off-policy.",size=18)
box(495,129,420,132,"Critic updates","Derive the soft target; identify the action sources; explain twin critics, target smoothing and stop-gradient.",size=18)
box(45,274,420,132,"Actor updates","Explain Gaussian actions, tanh scaling, the actor loss, fixed noise, chain rule and corrected log density.",size=18)
box(495,274,420,132,"Temperature updates","Explain why below-target entropy increases alpha, why log alpha is used and why entropy can be negative.",size=18)
note("Next: draw the five networks, the three optimization processes, and the parameter-update boundaries. Section 3 is still planned.")
finish(33,"p. 24, Appendix A.3")

c.save()
doc=pdfium.PdfDocument(OUT)
assert len(doc)==33,len(doc)
lesson_dir=HERE/"lessons"
lesson_dir.mkdir(exist_ok=True)
for i in range(len(doc)):
    page=doc[i].render(scale=1.5).to_pil().convert("RGB")
    page.save(lesson_dir/f"slide-{i+1:02d}.png",optimize=True)
# QA: readable contact sheets; each slide image is also independently rendered.
import sys
qa=HERE/"_sac_lesson_qa"
if "--qa" in sys.argv:
    qa.mkdir(exist_ok=True)
for first in range(0,len(doc),4) if "--qa" in sys.argv else []:
    sheet=Image.new("RGB",(1920,1080),"#c8d4da")
    for j in range(min(4,len(doc)-first)):
        im=Image.open(lesson_dir/f"slide-{first+j+1:02d}.png")
        sheet.paste(im.resize((960,540)),((j%2)*960,(j//2)*540))
    sheet.save(qa/f"slides-{first+1:02d}-{min(len(doc),first+4):02d}.png")
print(f"Wrote {OUT} and {len(doc)} individual slide images")
