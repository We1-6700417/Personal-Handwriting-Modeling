"""Review individual residual blocks in their original page context."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
from .batch import folder, read, write
from .mathreview import decode
from .freeze import digest
from .windows import render


def prepare(root,dest,reasons):
    dest.mkdir(exist_ok=False)
    rows = []
    frozen = read(root/'checkpoint.json')['files']
    for path in sorted(root.glob('MESO_*.json')):
        if digest(path)!=frozen[path.name]:
            raise ValueError(path)
        data = read(path)
        im = Image.open(data['page']['image_path']).convert('L')
        for r in data['regions']:
            if r['reason'] not in reasons:
                continue
            j = len(rows)
            x,y,X,Y = r['bounding_box']
            w,h = X-x,Y-y
            if j%40==0:
                sheet = Image.new('RGB',(1300,1200),'white')
            tile = Image.new('RGB',(260,150),'white')
            ctx = im.crop((x-90,y-38,X+90,Y+38)).convert('RGB')
            ImageDraw.Draw(ctx).rectangle((89,37,w+90,h+38),outline='red')
            ctx.thumbnail((145,125))
            tile.paste(ctx,(0,20))
            t = Image.fromarray(np.where(decode(r),0,255).astype('uint8'))
            t.thumbnail((111,126))
            tile.paste(t,(148,20))
            d = ImageDraw.Draw(tile)
            d.text((0,0),f"{j} {r['region_id']} {w}x{h}",fill='#006655')
            d.rectangle((0,0,259,149),outline='#bbddde')
            sheet.paste(tile,((j%5)*260,(j%40//5)*150))
            rows.append([r['region_id'],frozen[path.name]])
            if j%40==39:
                sheet.save(dest/f's{j//40}.png')
    if len(rows)%40:
        sheet.save(dest/f's{j//40}.png')
    write(dest/'index.json',rows)
    print(len(rows))


def propose(root,source,notes):
    from .focus import cut
    from scipy.ndimage import label
    dest = folder/notes.stem
    dest.mkdir(exist_ok=False)
    rows = read(source/'index.json')
    masks,items = {},[]
    for i,ops in read(notes).items():
        key,sha = rows[int(i)]
        path = root/(key[:8]+'.json')
        if digest(path)!=sha:
            raise ValueError(key)
        r = next(v for v in read(path)['regions'] if v['region_id']==key)
        x,y,_,_ = r['bounding_box']
        for j,(c,minimum,*coords) in enumerate(ops):
            m = cut(decode(r),coords)
            if minimum:
                cc,n = label(m,np.ones((3,3)))
                m &= np.bincount(cc.ravel())[cc]>=minimum
            yy,xx = np.where(m)
            if not len(xx):
                raise ValueError((i,c))
            l,t,h,b = map(int,(xx.min(),yy.min(),xx.max()+1,yy.max()+1))
            sid = f'{key[:8]}_{notes.stem}_{i}_{j}'
            masks[sid] = m[t:b,l:h]
            items.append([sid,[x+l,y+t,x+h,y+b],c])
    render(dest,items,masks)


if __name__=='__main__':
    root,source = Path(sys.argv[2]),folder/sys.argv[3]
    if sys.argv[1]=='prepare':
        prepare(root,source,set(sys.argv[4:]))
    else:
        propose(root,source,Path(sys.argv[4]))
