"""Proof pages with labels centred at actual ink coordinates. Red text shows the current hypothesis."""
from .batch import read,write,Path,sys
from PIL import Image,ImageDraw,ImageFont

def run(root):
    font=ImageFont.truetype('msyh.ttc',13)
    for file in sorted(root.glob('MESO_*.json')):
        data=read(file)
        im=Image.open(file.with_suffix('.png')).convert('RGB')
        w,h=im.size
        im.thumbnail((1050,1550))
        d=ImageDraw.Draw(im)
        lookup=[]
        for item in data['samples']:
            x,y,X,Y=item['bounding_box']
            u,v=round((x+X)*im.width/(2*w)),round((y+Y)*im.height/(2*h))
            d.text((u,v-10),item['character_label'],font=font,anchor='mb',fill='#a00044',stroke_width=1,stroke_fill='white')
            lookup.append([u,v,item['sample_id'],item['character_label']])
        im.save(root/f'proof{int(file.stem[-3:])}.png')
        write(root/f'proof{int(file.stem[-3:])}.json',lookup)

if __name__=='__main__':run(Path(sys.argv[1]))
