"""Render the static overview of Telos's training loop from project assets.

Run from the repository root (Pillow and matplotlib). No simulations or
training are performed. Robot images are existing Phase 1 MuJoCo renders.
"""
from pathlib import Path
from math import atan2, cos, sin, pi, exp
from PIL import Image, ImageDraw, ImageFont, ImageOps
from matplotlib import get_data_path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "docs/assets/readme"
FIGS = ROOT / "docs/phase1/study_guide/figures"
S = 2
W, H = 1440, 866
im = Image.new("RGB", (W*S, H*S), "#ffffff")
d = ImageDraw.Draw(im)
NAVY, MUTED, EDGE = "#17263a", "#47566a", "#ccd5de"
TEAL, PALE = "#0b776e", "#eef8f6"
BLUE, BLUEPALE = "#305a86", "#f1f5fa"
AMBER, AMBERPALE = "#a96513", "#fdf6e9"
fontdir = Path(get_data_path()) / "fonts/ttf"
def f(size, bold=False):
    return ImageFont.truetype(str(fontdir / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), int(size*S))
def txt(x, y, value, size=22, bold=False, fill=NAVY, anchor="la"):
    d.text((int(x*S), int(y*S)), value, font=f(size,bold), fill=fill, anchor=anchor)
def box(x0,y0,x1,y1,fill="#ffffff",outline=EDGE,r=16,w=2):
    d.rounded_rectangle(tuple(int(v*S) for v in (x0,y0,x1,y1)), radius=r*S,
                        fill=fill, outline=outline, width=w*S)
def line(points, fill=MUTED, w=3):
    d.line([(int(x*S),int(y*S)) for x,y in points], fill=fill, width=w*S, joint="curve")
def arrow(points, fill=MUTED, w=3, head=11):
    line(points,fill,w)
    x,y = points[-1]
    u,v = points[-2]
    angle = atan2(y-v,x-u)
    p = [(x,y),(x-head*cos(angle-pi/6),y-head*sin(angle-pi/6)),
         (x-head*cos(angle+pi/6),y-head*sin(angle+pi/6))]
    d.polygon([(int(a*S),int(b*S)) for a,b in p],fill=fill)
def circle(x,y,r,fill,outline=None,w=1):
    d.ellipse(tuple(int(v*S) for v in (x-r,y-r,x+r,y+r)),fill=fill,
              outline=outline,width=w*S)
def center(x,y,value,size=22,bold=False,fill=NAVY):
    txt(x,y,value,size,bold,fill,"ma")

# Header and feedback path (the next state from each environment).
txt(42,25,"How Telos learns to walk",34,True)
txt(1398,31,"One SAC policy  |  256 parallel simulations",21,False,MUTED,"ra")
txt(720,82,"Next observations: 348 values for each robot",23,True,BLUE,"ma")
arrow([(1230,155),(1230,118),(207,118),(207,155)],BLUE,3,13)

# Three stages of the control loop.
box(42,155,372,445,BLUEPALE,"#a9bdd4")
box(552,155,882,445,PALE,"#9bcfc7")
box(1062,155,1398,445,"#f4f6f8","#b9c4cf")
center(207,176,"Shared SAC policy",26,True)
center(207,211,"Neural network",20,False,MUTED)
# Schematic neural network, not a depiction of actual neuron counts.
cols = [(114,[266,311,356]),(190,[246,284,322,360,398]),(269,[275,322,369])]
for (x,ys),(xx,yys) in zip(cols,cols[1:]):
    for y in ys:
        for yy in yys: line([(x,y),(xx,yy)],"#a9bdd4",1)
for x,ys in cols:
    for y in ys: circle(x,y,9,"#ffffff",BLUE,2)
center(207,414,"Chooses motor commands",19,False,MUTED)

center(717,176,"Actuator model",26,True)
center(717,211,"Ideal or bandwidth-limited",19,False,MUTED)
# Tiny illustrative torque step: both receive the same command.
line([(586,364),(586,254)],"#9eb6b0",2)
line([(586,364),(852,364)],"#9eb6b0",2)
line([(589,350),(622,350),(622,258),(844,258)],BLUE,3)
pts=[(589,350),(622,350)]
for i in range(1,71):
    x=622+222*i/70
    y=350-92*(1-exp(-i/18))
    pts.append((x,y))
line(pts,TEAL,4)
line([(598,391),(628,391)],BLUE,3)
txt(637,384,"Ideal",18,False,MUTED)
line([(719,391),(749,391)],TEAL,4)
txt(758,384,"With lag",18,False,MUTED)
center(717,414,"Converts commands to torque",19,False,MUTED)

center(1230,176,"MJX physics",26,True)
center(1230,211,"Humanoid-v5",20,False,MUTED)
# Existing robot screenshots; resized/cropped for legibility.
for x,name in [(1084,"robot_front.png"),(1235,"robot_walking.png")]:
    with Image.open(FIGS / name) as src:
        crop = src.convert("RGB").crop((110,50,810,790))
        photo = ImageOps.fit(crop,(135*S,142*S),Image.Resampling.LANCZOS)
        mask = Image.new("L",photo.size,0)
        ImageDraw.Draw(mask).rounded_rectangle((0,0,photo.width-1,photo.height-1),
                                               radius=8*S,fill=255)
        im.paste(photo,(x*S,245*S),mask)
center(1230,401,"256 independent robots",19,True)
center(1230,424,"Each has its own state",17,False,MUTED)

arrow([(372,300),(552,300)],BLUE,4,14)
center(462,251,"17 motor",20,True,BLUE)
center(462,274,"commands",20,True,BLUE)
arrow([(882,300),(1062,300)],TEAL,4,14)
center(972,251,"Delivered",20,True,TEAL)
center(972,274,"torque",20,True,TEAL)

# Learning loop. Store a transition per simulated environment step.
arrow([(1230,445),(1230,560)],TEAL,3,13)
txt(1213,482,"Record experience",20,True,TEAL,"ra")
txt(1213,509,"Observation, action, reward, next observation",17,False,MUTED,"ra")
box(782,560,1398,774,AMBERPALE,"#e2c28c")
txt(806,581,"Replay buffer",26,True)
txt(806,617,"Stores the robots' past experiences",21,False,MUTED)
for i,x in enumerate([808,942,1076,1210]):
    box(x,667,x+116,707,"#ffffff","#e2c28c",8,1)
    center(x+58,675,["Observation","Action","Reward","Next obs."][i],15,True,AMBER)
txt(806,738,"Randomly sample experiences for learning.",18,False,MUTED)

box(42,560,492,774,BLUEPALE,"#a9bdd4")
txt(66,581,"SAC learner (JAX)",26,True)
txt(66,617,"Two critics estimate action value.",19,False,MUTED)
box(67,656,226,694,"#ffffff","#a9bdd4",8,1)
box(242,656,401,694,"#ffffff","#a9bdd4",8,1)
center(146,663,"Critic 1",18,True,BLUE)
center(321,663,"Critic 2",18,True,BLUE)
txt(66,714,"Updates the policy, critics",19,False,MUTED)
txt(66,739,"and entropy temperature.",19,False,MUTED)
arrow([(782,667),(492,667)],AMBER,4,14)
center(637,633,"Sample batches",20,True,AMBER)
arrow([(207,560),(207,445)],BLUE,4,13)
txt(222,486,"Update policy",20,True,BLUE)
txt(222,512,"with learned weights",18,False,MUTED)

# Explicit evaluation distinction.
line([(42,803),(1398,803)],EDGE,1)
txt(42,824,"Testing:",20,True)
txt(154,824,"the trained policy controls the robot, but its weights are frozen and the learning loop is disabled.",20,False,MUTED)

im.resize((W*3//2,H*3//2),Image.Resampling.LANCZOS).save(OUT/"core_learning_pipeline.png",optimize=True)
print("Wrote", OUT/"core_learning_pipeline.png")
