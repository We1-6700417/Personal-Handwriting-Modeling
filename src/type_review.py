"""Freeze a type-specific review list with nearby writing and exact mask."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from .batch import read, write, folder
from .mathreview import decode
from .freeze import digest


def build(root,dest,kinds,selected=None):
    files = read(root/'checkpoint.json')['files']
    dest.mkdir(exist_ok=False)
    font = ImageFont.truetype('msyh.ttc',14)
    items = []
    for path in sorted(root.glob('MESO_*.json')):
        if digest(path)!=files[path.name]:
            raise ValueError(path)
        data = read(path)
        im = Image.open(data['page']['image_path']).convert('L')
        for s in data['samples']:
            if selected is not None and s['sample_id'] not in selected:
                continue
            if s['character_type'] not in kinds:
                continue
            if s['annotation_status']!='verified':
                raise ValueError(s['sample_id'])
            i = len(items)
            c = s['character_label']
            x,y,X,Y = s['bounding_box']
            items.append([s['sample_id'],s['bounding_box'],c])
            if i%180==0:
                out = Image.new('RGB',(1400,1080),'white')
            u,v = i%10*140,i%180//10*60
            box = im.crop((x-40,y-16,X+40,Y+16)).convert('RGB')
            ImageDraw.Draw(box).rectangle((39,15,40+X-x,16+Y-y),outline='#db6550')
            box.thumbnail((82,56))
            out.paste(box,(u+22,v))
            t = Image.fromarray(np.where(decode(s),0,255).astype('uint8'))
            t.thumbnail((33,51))
            out.paste(t,(u+105,v))
            d = ImageDraw.Draw(out)
            d.text((u,v),c,font=font,fill='teal')
            d.text((u,v+25),str(i),fill='#a33036',font_size=9)
            if i%180==179:
                out.save(dest/f't{i//180}.png')
    if len(items)%180:
        out.save(dest/f't{len(items)//180}.png')
    write(dest/'masked.json',items)
    write(dest/'index.json',[[sid,c] for sid,b,c in items])
    print(len(items))


if __name__=='__main__':
    build(Path(sys.argv[1]),folder/sys.argv[2],set(sys.argv[3:]))
