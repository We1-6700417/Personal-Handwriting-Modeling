"""Record visual fraction layouts independently of individual ink ownership."""
import sys
import hashlib
from pathlib import Path
from PIL import Image, ImageDraw
from .batch import read, write


def group(data, spec):
    left, top, right, bottom, y1, y2, upper, lower = spec
    page = data['page']
    if not (0 <= left < right <= page['width'] and
            0 <= top < min(y1,y2) <= max(y1,y2) < bottom <= page['height']):
        raise ValueError(spec)
    assigned = set()
    def side(indices, above):
        members = []
        for i in indices:
            r = data['samples'][i]
            x,y,X,Y = r['bounding_box']
            cx,cy = (x+X)/2,(y+Y)/2
            dy = cy - (y1+(y2-y1)*(cx-left)/(right-left))
            if (i < 0 or i in assigned or r['annotation_status'] != 'verified'
                    or not (left <= cx < right and top <= cy < bottom)
                    or (dy >= 0 if above else dy <= 0)):
                raise ValueError((page['page_id'],i,spec,r['bounding_box']))
            assigned.add(i)
            members.append([r['sample_id'],r['character_label']])
        return members
    return dict(page_id=page['page_id'],bounding_box=spec[:4],
                approximate_bar=[[left,y1],[right-1,y2]],numerator=side(upper,True),
                denominator=side(lower,False),membership_status='pending',
                source='GPT vision',image_sha256=page['sha256'])


def build(root, specs):
    out = Image.new('RGB',(900,230*((len(specs)+4)//5)),'white')
    rows = []
    for n,(pid,*spec) in enumerate(specs):
        path = root/(pid+'.json')
        data = read(path)
        row = group(data,spec)
        row['ledger_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        row['id'] = f'{pid}_F{n:03}'
        rows.append(row)
        x,y,X,Y = row['bounding_box']
        with Image.open(data['page']['image_path']) as im:
            crop = im.crop((x-12,y-12,X+12,Y+12)).convert('RGB')
        d = ImageDraw.Draw(crop)
        d.line([(a-x+12,b-y+12) for a,b in row['approximate_bar']],fill='red')
        crop.thumbnail((176,203))
        a,b = n%5*180,n//5*230
        out.paste(crop,(a,b+20))
        ImageDraw.Draw(out).text((a,b),row['id'],fill='#184958')
    if (root/'fractions.json').exists():
        raise FileExistsError(root)
    out.save(root/'fractions.png')
    write(root/'fractions.json',rows)


if __name__ == '__main__':
    build(Path(sys.argv[1]),read(Path(sys.argv[2])))
