"""Residual-only review, ranked by ink. Retain immediate surroundings in pale blue."""
import base64,zlib,sys
import numpy as np
from PIL import Image,ImageDraw
from .batch import Path,read,write,folder

def run(root,name,prefix):
    out=folder/name
    out.mkdir(exist_ok=False)
    blocks=[]
    for file in sorted(root.glob('MESO_*.json')):
        data=read(file)
        im=Image.open(data['page']['image_path']).convert('L')
        for r in data['regions']:
            x,y,X,Y=r['bounding_box']
            bits=zlib.decompress(base64.b64decode(r['mask']))
            m=np.unpackbits(np.frombuffer(bits,'uint8'),count=(X-x)*(Y-y)).reshape(Y-y,X-x).astype(bool)
            pad=10 if m.sum()>220 else 25
            t=np.array(im.crop((x-pad,y-pad,X+pad,Y+pad)))
            rgb=np.full((*t.shape,3),255,'uint8')
            rgb[t<155]=[176,202,219]
            rgb[pad:-pad,pad:-pad][m]=0
            tile=Image.fromarray(rgb)
            tile.thumbnail((51,49))
            sid=file.stem+'_'+prefix+r['region_id'][9:]
            blocks.append((sid,r['bounding_box'],m,tile))
    blocks.sort(key=lambda v:-int(v[2].sum()))
    write(out/'source.json',[[s,b,int(m.sum())] for s,b,m,t in blocks])
    np.savez_compressed(out/'masks.npz',**{s:m for s,b,m,t in blocks})
    for start in range(0,len(blocks),400):
        part=blocks[start:start+400]
        a=Image.new('RGB',(1060,((len(part)+19)//20)*62),'white')
        d=ImageDraw.Draw(a)
        for j,(_,b,m,t) in enumerate(part):
            x,y=j%20*53,j//20*62
            a.paste(t,(x,y))
            d.text((x+8,y+48),str(start+j),fill='#955231')
        a.save(out/f'grid{start}.png')
    print(len(blocks))

def accept(name,decisions):
    from .assign import assign
    out=folder/name
    blocks=read(out/'source.json')
    labels=read(decisions)
    if any(len(l)!=1 for l in labels.values()):raise ValueError('one glyph per mask')
    write(out/'masked.json',[[s,b,labels.get(str(i),'')] for i,(s,b,_) in enumerate(blocks)])
    write(out/'accepted.json',list(map(int,labels)))
    assign(out,out/'accepted.json')

if __name__=='__main__':
    if sys.argv[1]=='show':run(Path(sys.argv[2]),sys.argv[3],sys.argv[4])
    else:accept(sys.argv[2],Path(sys.argv[3]))
