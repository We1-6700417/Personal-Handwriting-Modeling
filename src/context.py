"""Display residual marks with their original neighbours visible in grey."""
from .batch import folder,read,write,Path,sys
from .remainder import make
from PIL import Image, ImageDraw
import numpy as np

def build(name):
    dest=folder/name
    dest.mkdir(exist_ok=False)
    pages=read(Path('data/pages.json'))
    for n in range(1,23):
        m=np.asarray(Image.open(folder/f'left{n}.png'))==0
        page=Image.open(pages[f'MESO_{n:03d}']['image_path']).convert('L')
        blocks=make(m,3)
        blocks.sort(key=lambda p:(-int(p[1].sum()),p[0]))
        np.savez_compressed(dest/f'{n}.npz',**{str(i):t for i,(b,t) in enumerate(blocks)})
        write(dest/f'{n}.json',[b for b,t in blocks])
        a=Image.new('L',(1100,4000),255)
        d=ImageDraw.Draw(a)
        for i,((x,y,X,Y),t) in enumerate(blocks):
            if t.sum()<28:break
            pad=12
            patch=np.array(page.crop((x-pad,y-pad,X+pad,Y+pad)))
            patch=200+patch//5
            patch[pad:-pad,pad:-pad][t]=0
            tile=Image.fromarray(patch)
            tile.thumbnail((53,51))
            u,v=i%20*55,i//20*62
            a.paste(tile,(u,v))
            d.text((u,v+49),str(i),fill=95)
        a.crop((0,0,1100,v+62)).save(dest/f'{n}.png')

if __name__=='__main__':build(sys.argv[1])
