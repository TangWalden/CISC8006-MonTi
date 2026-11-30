"""Adapt the existing injection/retrieval animation to slide 6's dark palette.

Run with uv --with pillow --with resvg-py. Reuses the original graph geometry
and timeline; the original light assets are left unchanged.
"""
from pathlib import Path
from io import BytesIO
from PIL import Image
import resvg_py
source=Path(__file__).resolve().with_name('build_diagrams.py')
ns={'__file__':str(source)}
exec(compile(source.read_text().split('\nfor kind,name in')[0],str(source),'exec'),ns)
ns.update(BG='#0B1830', INK='#E5EFF9', MUTED='#9AB3D0', GRAY='#617C9A')
out=source.parent
for kind,name in [(2,'06_author_initial_attack'),(3,'06_author_corrected_attack')]:
    def rendered(t):
        svg=ns['svg'](kind,t)
        return Image.open(BytesIO(resvg_py.svg_to_bytes(svg_string=svg,width=700,height=600))).convert('RGB')
    final=ns['svg'](kind,7.5)
    (out/f'{name}.svg').write_text(final)
    rendered(7.5).save(out/f'{name}.png')
    frames=[rendered(i/10) for i in range(80)]
    atlas=Image.new('RGB',(3500,600))
    for j,k in enumerate([0,15,35,46,75]):atlas.paste(frames[k],(j*700,0))
    pal=atlas.quantize(colors=128)
    frames=[im.quantize(palette=pal,dither=Image.Dither.NONE) for im in frames]
    frames[0].save(out/f'{name}.gif',save_all=True,append_images=frames[1:],duration=100,loop=0,optimize=False,disposal=2)
    print(name,(out/f'{name}.gif').stat().st_size)
