"""Pack residual components by page. Preserve source geometry and ink ownership."""
from .batch import *
import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd

def make(m,size=9):
    labs,n=nd.label(nd.maximum_filter(m,size=(size,size)),np.ones((3,3)))
    items=[]
    for i,(sy,sx) in enumerate(nd.find_objects(labs)):
        ink=(labs[sy,sx]==i+1)&m[sy,sx]
        yy,xx=np.nonzero(ink)
        x,y=int(xx.min()),int(yy.min())
        X,Y=int(xx.max()+1),int(yy.max()+1)
        items.append(([x+sx.start,y+sy.start,X+sx.start,Y+sy.start],ink[y:Y,x:X]))
    return items

def run(dest):
    dest.mkdir(exist_ok=False)
    for n in range(1,23):
        m=np.array(Image.open(folder/f'left{n}.png'))==0
        blocks=make(m)
        assert sum(t.sum() for b,t in blocks)==m.sum()
        blocks.sort(key=lambda pair:(int(pair[1].sum())<23,pair[0][1]//75,pair[0][0]))
        np.savez_compressed(dest/f'{n}.npz',**{str(i):t for i,(b,t) in enumerate(blocks)})
        write(dest/f'{n}.json',[b for b,t in blocks])
        a=Image.new('L',(1150,8000),255)
        d=ImageDraw.Draw(a)
        x=y=0
        for i,(b,t) in enumerate(blocks):
            if t.sum()<23:break
            tile=Image.fromarray(np.where(t,0,255).astype('uint8'))
            tile.thumbnail((540,46))
            if x+tile.width+31>1150:x,y=0,y+50
            d.text((x,y+12),str(i),fill=110)
            a.paste(tile,(x+22,y))
            x+=tile.width+30
        a.crop((0,0,1150,y+49)).save(dest/f'{n}.png')
        print(n,i,len(blocks))
if __name__=='__main__':run(folder/sys.argv[1])
