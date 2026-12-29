"""Show a frozen remainder over its immediate neighbours, including punctuation."""
from PIL import Image,ImageDraw
import numpy as np
from .batch import folder,read,Path,sys

def build(root):
    pages=read(Path('data/pages.json'))
    for n in range(1,23):
        with Image.open(pages[f'MESO_{n:03d}']['image_path']) as f:
            im=f.convert('L')
        boxes=read(root/f'{n}.json')
        out=Image.new('RGB',(1320,((len(boxes)+10)//11)*65),'white')
        draw=ImageDraw.Draw(out)
        with np.load(root/f'{n}.npz') as masks:
            for i,(x,y,X,Y) in enumerate(boxes):
                m=masks[str(i)]
                w=max(20,(92-X+x)//2)
                h=max(4,(54-Y+y)//2)
                tile=np.array(im.crop((x-w,y-h,X+w,Y+h)))
                rgb=np.repeat((tile//2+128)[:,:,None],3,axis=2)
                rgb[h:-h,w:-w][m]=[0,0,0]
                crop=Image.fromarray(rgb)
                crop.thumbnail((96,60))
                u,v=i%11*120,i//11*65
                out.paste(crop,(u+21,v+1))
                draw.text((u,v+20),str(i),fill='#006194')
                draw.line((u,v,u+118,v),fill='#dcebea')
        out.save(root/f'near{n}.png')

if __name__=='__main__':build(folder/sys.argv[1])
