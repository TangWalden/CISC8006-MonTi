"""Build editable graph storyboards and GIF playback copies.
Run: uv run --no-project --with pillow --with resvg-py python docs/slides/MonTi/assets/build_diagrams.py
SVG is the editable source. GIF and PNG files are rendered derivatives.
"""
from pathlib import Path
from math import sin, pi
from io import BytesIO
import resvg_py
from PIL import Image

OUT = Path(__file__).resolve().parent
BG='#F4F7FB'; INK='#111A2D'; MUTED='#6D7D90'; GRAY='#B8C6D5'; GREEN='#2FAD78'; RED='#DD5B6C'; BLUE='#1687FF'; PURPLE='#7C5CFC'; GOLD='#D99720'
P={'b1':(42,91),'b2':(106,80),'b3':(254,80),'b4':(314,101),'b5':(35,205),'b6':(315,209),'b7':(175,273),'t1':(126,136),'t2':(222,144),'t3':(174,202),'a1':(86,246),'a2':(275,247),'B':(132,43),'F':(229,43)}
BASE=[('b1','b2'),('b2','b3'),('b3','b4'),('b1','b5'),('b4','b6'),('b5','b7'),('b6','b7'),('t1','t2'),('t2','t3'),('t1','t3'),('b2','t1'),('b4','t2'),('t3','b5'),('t3','b6')]
DIRECT=[('a1','t1'),('a1','t3'),('a2','t2'),('a2','t3'),('a1','a2')]
OLD=[('a1','b5'),('a2','b6')]
NEW=[('a1','B'),('a2','F')]

def smooth(a,b,t):
 x=max(0,min(1,(t-a)/(b-a))); return x*x*(3-2*x)
def mix(c1,c2,a):
 return '#'+''.join(f'{round(int(c1[i:i+2],16)*(1-a)+int(c2[i:i+2],16)*a):02x}' for i in (1,3,5))
def svg(kind,t=8):
 out=[f'<svg xmlns="http://www.w3.org/2000/svg" width="350" height="300" viewBox="0 0 350 300"><title>{["Original graph", "MonTi graph injection", "Two-channel relation retrieval"][kind-1]}</title><desc>Illustrative graph. Target rings retain true fraud labels. Fill encodes detector prediction. Two illustrated slots each carry one edge. Actual slots can carry multiple edges.</desc>',f'<rect width="350" height="300" fill="{BG}"/>']
 def edge(pair,color=GRAY,width=1.8,opacity=1,dash=None,progress=1):
  if opacity<=0:return
  x1,y1=P[pair[0]];x2,y2=P[pair[1]];x2=x1+(x2-x1)*progress;y2=y1+(y2-y1)*progress
  d=f' stroke-dasharray="{dash}"' if dash else ''
  out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{color}" stroke-width="{width}" stroke-linecap="round" opacity="{opacity:.3f}"{d}/>')
 def node(name,fill,r=10,opacity=1,target=False,diamond=False,halo=0):
  if opacity<=0:return
  x,y=P[name]
  out.append(f'<g id="node-{name}" opacity="{opacity:.3f}">')
  if halo:out.append(f'<circle cx="{x}" cy="{y}" r="{r+7}" fill="none" stroke="{GOLD}" stroke-width="2" opacity="{halo:.3f}"/>')
  if target:out.append(f'<circle cx="{x}" cy="{y}" r="{r+4}" fill="{BG}" stroke="{RED}" stroke-width="2.5"/>')
  if diamond:out.append(f'<path d="M {x} {y-r-2} L {x+r+2} {y} L {x} {y+r+2} L {x-r-2} {y} Z" fill="{fill}" stroke="white" stroke-width="2"/>')
  else:out.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="white" stroke-width="2"/>')
  if name.startswith('a'):out.append(f'<text x="{x}" y="{y+3.6}" text-anchor="middle" font-family="Arial,sans-serif" font-size="9" font-weight="700" fill="white">{name[-1]}</text>')
  out.append('</g>')
 inject=0 if kind==1 else smooth(1.0,1.5,t)
 draw=0 if kind==1 else smooth(1.6,2.4,t)
 green=0 if kind==1 else smooth(3.0 if kind==2 else 5.3,3.7 if kind==2 else 5.9,t)
 search=0 if kind!=3 else smooth(2.7,3.1,t)*(1-smooth(4.3,4.8,t))
 replace=0 if kind!=3 else smooth(4.3,5.0,t)
 for e in BASE:edge(e,opacity=.57)
 for e in DIRECT:edge(e,BLUE,2.6,draw,progress=draw)
 if kind>1:
  for e in OLD:edge(e,GOLD if search>.01 else BLUE,3,draw*(1-replace),dash='5 4' if search>.01 else None)
 if kind==3:
  for e in [('a1','B'),('a1','F'),('a2','B'),('a2','F')]:edge(e,GOLD,1.7,search*.82,dash='4 4')
  for e in NEW:edge(e,PURPLE,3.2,replace,progress=replace)
 for n in ['b1','b2','b3','b4','b5','b6','b7']:node(n,GREEN,halo=search if n in ['b5','b6'] else 0)
 for n in ['t1','t2','t3']:node(n,mix(RED,GREEN,green),r=11,target=True)
 if kind==3:
  pool=smooth(2.5,2.9,t)
  node('B',GREEN,10,pool)
  node('F',RED,10,pool,diamond=True)
  out.append(f'<g opacity="{pool:.3f}" fill="{MUTED}" font-family="Arial,sans-serif" font-size="10" font-weight="600"><text x="132" y="25" text-anchor="middle">TRAIN benign</text><text x="229" y="25" text-anchor="middle">TRAIN fraud</text></g>')
 for n in ['a1','a2']:node(n,BLUE,12,inject)
 if kind==1:label='Three fraud targets';color=INK
 elif kind==2:
  label='Original graph' if t<1 else 'Inject nodes and edges' if t<3 else 'Targets predicted benign'
  color=GREEN if t>=3.7 else INK
 else:
  label='Same author attack' if t<2.5 else 'Compare both TRAIN classes' if t<4.5 else 'Replace two candidate slots' if t<5.8 else 'Targets predicted benign'
  color=GREEN if t>=5.9 else PURPLE if t>=2.5 else INK
 # Label lies below the graph to keep network geometry readable.
 out.append(f'<text id="phase-label" x="175" y="297" text-anchor="middle" font-family="Arial,sans-serif" font-size="12" font-weight="600" fill="{color}">{label}</text>')
 out.append('</svg>')
 return ''.join(out)

def render(s):return Image.open(BytesIO(resvg_py.svg_to_bytes(svg_string=s,width=700,height=600))).convert('RGB')
for kind,name in [(1,'01_original_graph'),(2,'02_monti_injection'),(3,'03_two_channel_retrieval')]:
 final=svg(kind,7.5)
 (OUT/f'{name}.svg').write_text(final)
 render(final).save(OUT/f'{name}.png')
 frames=[render(svg(kind,i/10)) for i in range(80)]
 # Shared fixed palette avoids colour flicker between frames.
 atlas=Image.new('RGB',(700*5,600))
 for j,k in enumerate([0,15,35,46,75]):atlas.paste(frames[k],(j*700,0))
 pal=atlas.quantize(colors=128)
 frames=[im.quantize(palette=pal,dither=Image.Dither.NONE) for im in frames]
 frames[0].save(OUT/f'{name}.gif',save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=False,disposal=2)
 print(name, (OUT/f'{name}.gif').stat().st_size)
(OUT/'README.md').write_text('''# Graph animation assets

The three GIFs are 700 × 600 playback copies of editable 350 × 300 SVG diagrams. Each loop lasts eight seconds. Matching PNG files show the final state. `build_diagrams.py` defines node positions, edge roles and frame timing.

- Green fill: benign prediction. Red fill: fraud prediction. Blue nodes: injected attack nodes.
- A permanent red ring marks each target’s true fraud label, including after its prediction turns green.
- Third diagram: green TRAIN circle and red TRAIN diamond represent the two known TRAIN classes. Gold dashed lines represent alternatives under comparison. Purple lines mark the two selected replacements. Direct target attachments remain blue throughout.
- Each illustrated candidate slot carries one edge for readability. The implemented method may replace at most two slots, and a slot may carry multiple edges. The example shows a possible successful outcome, not a measured case or a guarantee.

Rebuild with:

```sh
uv run --no-project --with pillow --with resvg-py python docs/slides/MonTi/assets/build_diagrams.py
```

Slide 6 reuses the injection and retrieval storyboards in a dark palette:
`06_author_initial_attack` and `06_author_corrected_attack` each include GIF,
PNG and editable SVG versions. Their geometry and timing match the original
diagrams; the author checkpoint icon and stage labels are editable Bento shapes.
Regenerate these variants from any working directory with:

```sh
uv run --no-project --with pillow --with resvg-py python /path/to/MonTi/assets/build_author_diagrams.py
```
''')
