"""Page TeX is incomplete. Mismatches request a second look, never automatic substitution."""
from .batch import folder,read,write,Path
from PIL import Image, ImageDraw, ImageFont

def run(root,selection=None):
    if (root/'texcheck.json').exists():raise FileExistsError(root)
    if selection:
        index=read(folder/'class1'/'index.json')
        chosen={index[i][0] for i in read(selection)}
    flags=[]
    for p in sorted(root.glob('MESO_*.json')):
        data=read(p)
        content=''
        for part in data['page']['tex']:
            lines=Path(part['file']).read_text(encoding='utf-8-sig').splitlines()
            content+=''.join(lines[part['first']-1:part['last']])
        for r in data['samples']:
            if (r['sample_id'] in chosen if selection else
                r['character_type']=='han' and r['character_label'] not in content):
                flags.append(r)
    if selection:
        root=folder/'secondlook'
        root.mkdir(exist_ok=False)
    write(root/'texcheck.json',[r['sample_id'] for r in flags])
    font=ImageFont.truetype('msyh.ttc',16)
    last=None
    for start in range(0,len(flags),120):
        items=flags[start:start+120]
        a=Image.new('RGB',(1200,((len(items)+7)//8)*65),'white')
        d=ImageDraw.Draw(a)
        for j,r in enumerate(items):
            if last!=r['page_id']:
                im=Image.open(r['image_path']).convert('RGB')
                last=r['page_id']
            x,y,X,Y=r['bounding_box']
            t=im.crop((x-58,y-6,X+58,Y+6))
            ImageDraw.Draw(t).rectangle((57,5,X-x+58,Y-y+6),outline='red')
            t.thumbnail((121,62))
            u,v=j%8*150,j//8*65
            a.paste(t,(u+26,v))
            d.text((u,v),r['character_label'],font=font,fill='teal')
            d.text((u,v+24),str(start+j),fill='black')
        a.save(root/f'tex{start}.png')
    print(len(flags))

if __name__=='__main__':
    import sys
    run(*map(Path,sys.argv[1:]))
