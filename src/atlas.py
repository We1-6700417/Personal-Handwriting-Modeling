"""Compact residual-only atlas. IDs refer to full resolution frozen regions."""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from .batch import folder, read, write
from .freeze import digest
from .mathreview import decode


def atlas(root, dest, omitted):
    frozen = read(root/'checkpoint.json')['files']
    dest.mkdir(exist_ok=False)
    index = []
    sheet = None
    for path in sorted(root.glob('MESO_*.json')):
        sha = digest(path)
        if frozen[path.name] != sha:
            raise ValueError(path)
        for region in read(path)['regions']:
            if region['reason'] in omitted:
                continue
            j = len(index)
            if j%180 == 0:
                sheet = Image.new('RGB',(1320,1080),'white')
            mask = decode(region)
            tile = Image.fromarray(np.where(mask,0,255).astype('uint8'))
            x,y = j%12*110,j%180//12*72
            tile.thumbnail((83,70))
            sheet.paste(tile,(x+25,y))
            ImageDraw.Draw(sheet).text((x,y),str(j),fill='teal')
            index.append([region['region_id'],sha])
            if j%180 == 179:
                sheet.save(dest/f'a{j//180}.png')
    if len(index)%180:
        sheet.save(dest/f'a{len(index)//180}.png')
    write(dest/'index.json',index)
    print(len(index))


if __name__ == '__main__':
    atlas(Path(sys.argv[1]),folder/sys.argv[2],set(sys.argv[3:]))
