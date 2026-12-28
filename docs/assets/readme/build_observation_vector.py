"""Make the README observation vector diagram for Humanoid-v5.

Sizes and ordering verified against Gymnasium observation_structure and
experiments/mjx/telos_humanoid_mjx.py::_obs. Run with Pillow and matplotlib.
This draws a schematic; it does not train or run simulations.
"""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from matplotlib import get_data_path

OUT = Path(__file__).resolve().parent
W, H, S = 1440, 485, 2
im = Image.new("RGB",(W*S,H*S),"#ffffff")
draw = ImageDraw.Draw(im)
fontdir = Path(get_data_path()) / "fonts/ttf"
NAVY, MUTED = "#17263a", "#47566a"
groups = [
    ("Pose",22,"#385f8b","Torso height, orientation,","joint angles"),
    ("Joint & torso velocity",23,"#0b776e","How fast the torso moves","and joints rotate"),
    ("Mass & inertia",130,"#a96513","Mass distribution and inertia","of 13 body parts"),
    ("Body-part velocity",78,"#6653a0","Linear and angular motion","of 13 body parts"),
    ("Actuator torque",17,"#b14a26","Torque applied by each","of the 17 joint motors"),
    ("External forces & torques",78,"#a13950","Forces and torques on 13 body","parts, such as ground contact"),
]
assert sum(g[1] for g in groups)==348
def text(x,y,value,size=22,bold=False,fill=NAVY,anchor="la"):
    font=ImageFont.truetype(str(fontdir/("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")),size*S)
    draw.text((round(x*S),round(y*S)),value,font=font,fill=fill,anchor=anchor)
def rect(x1,y1,x2,y2,fill,outline=None,r=0,w=1):
    bounds=tuple(round(v*S) for v in (x1,y1,x2,y2))
    if r:
        draw.rounded_rectangle(bounds,radius=r*S,fill=fill,outline=outline,width=w*S)
    else:
        draw.rectangle(bounds,fill=fill,outline=outline,width=w*S)

text(32,20,"What the policy sees at each step",32,True)
text(1408,25,"348 numerical inputs per robot",22,False,MUTED,"ra")
text(32,63,"One observation vector (indices 0–347)",21,False,MUTED)
# Proportional vector; each colored segment occupies its exact fraction.
n=0
for label,count,color,*_ in groups:
    x1=32+1376*n/348
    x2=32+1376*(n+count)/348
    rect(x1,105,x2,161,color)
    text((x1+x2)/2,116,str(count),22,True,"#ffffff","ma")
    n+=count
text(32,170,"Index 0",17,False,MUTED)
text(1408,170,"Index 347",17,False,MUTED,"ra")
# Matching key: exact zero-based index intervals and plain-English meaning.
n=0
for i,(label,count,color,desc1,desc2) in enumerate(groups):
    col,row=i%3,i//3
    x,y=32+col*465,209+row*128
    rect(x,y,x+446,y+117,"#f7f9fb","#d3dce5",10)
    rect(x+13,y+15,x+25,y+43,color,r=3)
    text(x+36,y+12,label,22,True)
    text(x+16,y+46,f"Indices {n}–{n+count-1}  |  {count} values",18,True,color)
    text(x+16,y+73,desc1,18,False,MUTED)
    text(x+16,y+94,desc2,18,False,MUTED)
    n+=count
im.resize((W*3//2,H*3//2),Image.Resampling.LANCZOS).save(OUT/"observation_vector.png",optimize=True)
print("Wrote",OUT/"observation_vector.png")
