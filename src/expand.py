"""Stage supplementary proposals separately, without changing reviewed samples."""
from .batch import read,folder,write
from .stage import decode
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
import json

def run():
    pages=read(Path('data/pages.json'))
    tiles=[]
    for n in range(1,23):
        boxes=read(folder/f'pass2_{n}.json')
        s=(folder/f'r{n}.txt').read_text(encoding='utf8')
        pid=f'MESO_{n:03d}'
        im=Image.open(pages[pid]['image_path']).convert('L')
        try: labels=decode(s,range(len(boxes)))
        except ValueError as exc:
            print(n,exc)
            continue
        for i,l in labels.items():
            if l!='.':tiles.append((l,f'{pid}_B{i:04d}',boxes[i],im.crop(boxes[i])))
    tiles.sort()
    write(folder/'second.json',[[sid,b,l,'verified'] for l,sid,b,_ in tiles])
    font=ImageFont.truetype('msyh.ttc',14)
    for start in range(0,len(tiles),500):
        a=Image.new('RGB',(1280,1200),'white')
        d=ImageDraw.Draw(a)
        for j,(l,sid,b,t) in enumerate(tiles[start:start+500]):
            x,y=j%20*64,j//20*48
            t.thumbnail((44,45))
            a.paste(t,(x+19,y))
            d.text((x,y),l,font=font,fill='teal')
            d.text((x,y+22),str(j%100),fill='red')
            if j%100==0:d.line((0,y,1280,y),fill='blue')
        a.save(folder/f'b{start}.png')
    print(len(tiles))
if __name__=='__main__':run()
