"""Shrink a verified sample's exact mask with a polygon. Never adds pixels."""
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

from .annotations import put
from .batch import connect, read, write, folder
from .pixels import pack, selected


def shrink(mask, polygon):
    """Intersect a bbox-local mask with a bbox-local polygon; return tight crop and offset."""
    canvas = Image.new('1', mask.shape[::-1])
    ImageDraw.Draw(canvas).polygon([tuple(p) for p in polygon], fill=1)
    new = np.asarray(canvas, dtype=bool) & mask
    if not new.any():
        raise ValueError('empty after shrink')
    yy, xx = np.nonzero(new)
    t, l, b, h = yy.min(), xx.min(), yy.max() + 1, xx.max() + 1
    return new[t:b, l:h], (int(l), int(t), int(h), int(b))


def apply(notes, dry_run=False):
    """notes: {sample_id: [expected_label, [[x,y],...] in bbox-local pixels]}"""
    db = connect()
    pages = read(Path('data/pages.json'))
    report = []
    with db:
        for sid, (expected, polygon) in notes.items():
            r = db.execute('select * from confirmed where sample_id=?', (sid,)).fetchone()
            if not r or r['character_label'] != expected or r['reviewer'] != 'GPT-vision':
                raise ValueError(sid)
            page = pages[r['page_id']]
            ink = np.asarray(Image.open(page['image_path']).convert('L')) < 155
            x, y, X, Y = json.loads(r['bounding_box'])
            old = selected(db, sid, ink[y:Y, x:X])
            new, (l, t, h, b) = shrink(old, polygon)
            used = np.zeros_like(ink)
            for key, rect in db.execute(
                    'select sample_id,bounding_box from confirmed where page_id=? and sample_id!=?',
                    (r['page_id'], sid)):
                a, c, e, f = json.loads(rect)
                used[c:f, a:e] |= selected(db, key, ink[c:f, a:e])
            if (new & used[y+t:y+b, x+l:x+h]).any():
                raise ValueError(f'overlap {sid}')
            report.append(dict(sample_id=sid, label=expected, before=int(old.sum()),
                               after=int(new.sum()), box=[x+l, y+t, x+h, y+b]))
            if dry_run:
                dest = folder / 'pca_outliers54'
                dest.mkdir(exist_ok=True)
                sheet = Image.new('RGB', (old.shape[1]*4*2+40, old.shape[0]*4), 'white')
                for k, m in enumerate((old, new)):
                    tile = Image.fromarray(np.where(m, 0, 255).astype('uint8')).convert('RGB')
                    tile = tile.resize((m.shape[1]*4, m.shape[0]*4), Image.NEAREST)
                    sheet.paste(tile, (k*(old.shape[1]*4+40), 0))
                sheet.save(dest / f'shrink_{sid}.png')
            if not dry_run:
                put(db, page, sid, [x+l, y+t, x+h, y+b], expected, 'verified', 'GPT-vision')
                db.execute('insert or replace into masks values(?,?)', (sid, pack(new)))
    db.close()
    return report


if __name__ == '__main__':
    notes = read(Path(sys.argv[1]))
    result = apply(notes, dry_run=len(sys.argv) > 2 and sys.argv[2] == '--dry')
    print(json.dumps(result, ensure_ascii=False, indent=1))
