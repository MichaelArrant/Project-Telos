"""Build the five-slide Project Telos SAC introduction.
Run from the existing report environment:
  python docs/phase0/build_sac_introduction.py
The PDF uses selectable text, vector diagrams and existing MuJoCo renders.
"""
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
OUT = HERE / "Phase0_SAC_Introduction.pdf"
W, H = 960, 540
INK = "#17263a"
MUTED = "#52667c"
TEAL = "#0f766e"
BLUE = "#2e6eaa"
PALE = "#edf5f4"
GRAY = "#d7e1e6"
LIGHT = "#eff3f6"
c = canvas.Canvas(str(OUT), pagesize=(W, H))
c.setTitle("Project Telos: Introduction to Soft Actor-Critic")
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
    txt(915,511,f"{num} / 5",10,MUTED,align="right")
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

# 1. Cover / immediate introduction
rect(0,0,W,H,INK)
image_crop(FIG/"robot_walking.png",512,0,448,H)
txt(48,63,"PROJECT TELOS",14,"#9bc9c4",True)
txt(48,138,"Why Soft",48,"#ffffff",True)
txt(48,197,"Actor-Critic?",48,"#ffffff",True)
para(50,284,414,"An introduction to the algorithm that learns to control our simulated humanoid.",24,"#d9e8eb",leading=33)
txt(50,452,"Phase 0: Mathematical foundations",15,"#9bc9c4",True)
txt(50,479,"MuJoCo simulation image from Phase 1",10,"#d9e8eb")
c.showPage()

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
foot(2,"Sources: Phase 1 report, decision D002; Phase 0 study guide, sections 1-2")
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
foot(3,"Source: Phase 1 study guide and observation/action-space documentation. Network schematic.")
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
foot(4,"Sources: Phase 0 study guide, twin critics and actor loss; src/telos_sac/sac.py")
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
para(62,414,836,"<b>Temperature</b> controls the weight of entropy. The policy balances expected return with exploration. We will derive the objective and update rules in the detailed study guide.",19,INK,leading=24)
foot(5,"Source: Phase 0 study guide, sections 1 and 2. Illustrative distributions, not learned policy output.")
c.showPage()
c.save()
doc=pdfium.PdfDocument(OUT)
assert len(doc)==5
# Preview one substantive slide, not a separate extra slide.
doc[2].render(scale=1.5).to_pil().save(HERE/"sac_intro_preview.png")
print(f"Wrote {OUT} (5 slides)")
