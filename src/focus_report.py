"""Verify mask provenance across replacements and render local review evidence."""
import sys
from collections import defaultdict
from html import escape
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from .batch import read,write
from .focus import TYPES,decode,digest
from .fractions import build


def pixels(row):
    x,y,_,_ = row['bounding_box']
    yy,xx = np.where(decode(row))
    return set(zip((xx+x).tolist(),(yy+y).tolist()))


def verify(region,old,current,remaining):
    source = pixels(region)
    prior = set().union(*(pixels(r) for r in old))
    taken = set().union(*(pixels(r) for r in current))
    if taken-(source|prior) or len(taken)!=sum(r['pixels'] for r in current):
        raise ValueError('foreign or repeated pixels')
    if source-taken != (source & remaining):
        raise ValueError('residual mismatch')
    if prior-taken != (prior & remaining):
        raise ValueError('lost prior pixels')
    return source&taken,prior-taken


def run(old,new,notes,merges):
    reviewed = read(old/'math_review.json')
    selected = {str(r['index']):r for r in reviewed if r['decision'] in TYPES}
    if set(selected)!=set(notes):
        raise ValueError('incomplete decisions')
    report,groups = [],[]
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>分母和附标复核</title>',
            '<style>body{max-width:1060px;margin:auto;padding:24px;color:#173447;font:16px system-ui}article{border-top:1px solid #abc;padding:14px}img{max-width:100%}a{color:#05746d}</style>',
            '<h1>分母与附标逐区复核</h1><p>从左到右为原稿、此次复核的原区域、分离后的字形、原区域剩余墨迹。橙色表示待核。重新拼合的字形包含旧样本笔画。</p>']
    for path in sorted(old.glob('MESO_*.json')):
        pid = path.stem
        before,after = read(path),read(new/path.name)
        baseline = {r['sample_id']:r for r in before['samples']}
        samples = {r['sample_id']:r for r in after['samples']}
        retired,added = defaultdict(list),defaultdict(list)
        for sid,r in baseline.items():
            if sid in samples:
                if samples[sid]!=r:
                    raise ValueError(sid)
            else:
                retired[merges[sid]].append(r)
        for sid,r in samples.items():
            if sid not in baseline:
                i = sid.split('_')[-2]
                if not selected[i]['region_id'].startswith(pid+'_'):
                    raise ValueError(sid)
                added[i].append(r)
        for g in read(old/'fractions.json'):
            if g['page_id']!=pid:
                continue
            x,y,X,Y = g['bounding_box']
            u,v = [a[1] for a in g['approximate_bar']]
            sides = [[],[]]
            for j,s in enumerate(after['samples']):
                l,t,h,b = s['bounding_box']
                cx,cy = (l+h)/2,(t+b)/2
                if x<=cx<X and y<=cy<Y:
                    sides[int(cy>u+(v-u)*(cx-x)/(X-x))].append(j)
            for side in sides:
                side.sort(key=lambda j:after['samples'][j]['bounding_box'][0])
            groups.append([pid,x,y,X,Y,u,v,*sides])
        if not any(r['region_id'].startswith(pid+'_') for r in selected.values()):
            continue
        pending = set().union(*(pixels(r) for r in after['regions']))
        im = Image.open(before['page']['image_path']).convert('L')
        regions = {r['region_id']:r for r in before['regions']}
        for i,row in selected.items():
            key = row['region_id']
            if not key.startswith(pid+'_'):
                continue
            region = regions[key]
            used,released = verify(region,retired[i],added[i],pending)
            left = pixels(region)-used
            labels = [[r['sample_id'],r['character_label']] for r in added[i]]
            entry = dict(index=int(i),region_id=key,source_sha256=digest(path),
                         category=row['decision'],note=notes[i],samples=labels,
                         retired=[r['sample_id'] for r in retired[i]],pixels=region['pixels'],
                         assigned=len(used),remaining=len(left),released_prior=len(released))
            report.append(entry)
            x,y,X,Y = region['bounding_box']
            canvas = Image.new('RGB',(920,180),'white')
            ctx = im.crop((x-112,y-35,X+112,Y+35)).convert('RGB')
            ImageDraw.Draw(ctx).rectangle((111,34,X-x+112,Y-y+35),outline='#ca3838')
            ctx.thumbnail((320,178))
            canvas.paste(ctx,(0,0))
            def paste(m,pos,width,color):
                rgb = np.full((*m.shape,3),255,np.uint8)
                rgb[m] = color
                scale = min(4,width/m.shape[1],176/m.shape[0])
                t = Image.fromarray(rgb).resize((max(1,int(m.shape[1]*scale)),max(1,int(m.shape[0]*scale))),0)
                canvas.paste(t,(pos,0))
            paste(decode(region),330,160,[20,45,60])
            width = 245//max(1,len(labels))
            for j,r in enumerate(added[i]):
                paste(decode(r),505+j*width,width-4,[0,99,98])
            residual = np.zeros((Y-y,X-x),bool)
            for a,b in left:
                residual[b-y,a-x] = True
            paste(residual,760,160,[179,69,13])
            canvas.save(new/f'focus{i}.png')
            html.append(f'<article id="r{i}"><b>#{i} · {key}</b>　{escape(notes[i])}<br>'
                        f'<img src="focus{i}.png" alt="{key}"><br>收录或重切　{escape(" ".join(l for _,l in labels)) or "无"}'
                        f'　原区剩余 {len(left)} / {region["pixels"]} 像素　旧样本退回 {len(released)} 像素</article>')
    if len(report)!=len(selected) or set(merges)!={k for r in report for k in r['retired']}:
        raise ValueError('missing decision or replacement')
    if not (new/'fractions.json').exists():
        build(new,groups)
    write(new/'focus.json',report)
    (new/'focus.html').write_text(''.join(html)+'</html>',encoding='utf8')
    for r in report:
        print(r['index'],r['remaining'],r['released_prior'],[l for _,l in r['samples']])
    print('areas, with samples, fully assigned',len(report),sum(bool(r['samples']) for r in report),
          sum(not r['remaining'] for r in report))
    print({k:sum(r[k] for r in report) for k in ['pixels','assigned','remaining','released_prior']})


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]),read(Path(sys.argv[3])),read(Path(sys.argv[4])))
