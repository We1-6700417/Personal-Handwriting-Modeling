"""Reconcile reviewed regions with accepted glyphs and original residual pixels."""
import sys
from collections import Counter, defaultdict
from pathlib import Path
from html import escape

import numpy as np
from .batch import folder,read,write
from .mathreview import decode
from .fractions import build
from .freeze import digest


def reconcile(before,parts):
    x,y,X,Y = before['bounding_box']
    remaining = decode(before)
    for part in parts:
        l,t,r,b = part['bounding_box']
        m = decode(part)
        if not (x<=l<r<=X and y<=t<b<=Y):
            raise ValueError('outside region')
        view = remaining[t-y:b-y,l-x:r-x]
        if (m & ~view).any():
            raise ValueError('foreign or duplicated pixels')
        view[m] = False
    if remaining.any():
        raise ValueError('missing pixels')


def trace(old,new,source,notes,corrections):
    idx = read(source/'index.json')
    marks = {}
    for label,indices in read(notes).items():
        for i in map(int,indices.split()):
            if i in marks:
                raise ValueError(i)
            marks[i] = label
    if set(marks)!=set(range(len(idx))):
        raise ValueError('incomplete review')
    rows = []
    groups = []
    added = {}
    for path in sorted(old.glob('MESO_*.json')):
        pid = path.stem
        a,b = read(path),read(new/path.name)
        orig = {r['sample_id']:r for r in a['samples']}
        now = {r['sample_id']:r for r in b['samples']}
        replacements = set()
        for key,change in corrections.items():
            if not key.startswith(pid+'_'):
                continue
            previous = orig.pop(key)
            if key in now or previous['character_label']!=change['old']:
                raise ValueError(key)
            replacements.update(change['members'])
            parts = [now[s] for s in change['members']]
            for r in b['regions']:
                x,y,X,Y = previous['bounding_box']
                l,t,h,k = r['bounding_box']
                if x<=l<h<=X and y<=t<k<=Y:
                    parts.append(r)
            reconcile(previous,parts)
        if any(now.get(k)!=r for k,r in orig.items()):
            raise ValueError('baseline changed')
        pending = {r['region_id']:r for r in b['regions']}
        by_id = {r['region_id']:r for r in a['regions'] if r['reason']=='math'}
        additions = defaultdict(list)
        for sid,r in now.items():
            if sid in orig or sid in replacements:
                continue
            i = int(sid.split('_')[-2])
            if idx[i][0] not in by_id:
                raise ValueError(sid)
            additions[i].append(r)
            added[sid] = r['character_label']
        sha = digest(path)
        for i,(key,*_,checksum) in enumerate(idx):
            if not key.startswith(pid+'_'):
                continue
            if sha!=checksum:
                raise ValueError(key)
            before = by_id.pop(key)
            left = pending.get(key)
            glyphs = additions[i]
            reconcile(before,glyphs+([left] if left else []))
            rows.append(dict(index=i,region_id=key,source_sha256=sha,
                decision=marks[i] if left else '该区域墨迹全部分离',
                pixels=before['pixels'],remaining=left['pixels'] if left else 0,
                samples=[[g['sample_id'],g['character_label']] for g in glyphs]))
        if by_id:
            raise ValueError('unreviewed math')
        for g in read(old/'fractions.json'):
            if g['page_id']!=pid:
                continue
            x,y,X,Y = g['bounding_box']
            y1,y2 = [v[1] for v in g['approximate_bar']]
            sides = [[],[]]
            for j,r in enumerate(b['samples']):
                l,t,h,k = r['bounding_box']
                cx,cy = (l+h)/2,(t+k)/2
                if x<=cx<X and y<=cy<Y:
                    sides[int(cy>y1+(y2-y1)*(cx-x)/(X-x))].append(j)
            for side in sides:
                side.sort(key=lambda j:b['samples'][j]['bounding_box'][0])
            groups.append([pid,x,y,X,Y,y1,y2,*sides])
    if len(rows)!=len(idx) or len({r['region_id'] for r in rows})!=len(idx):
        raise ValueError('index mismatch')
    if not (new/'fractions.json').exists():
        build(new,groups)
    write(new/'math_corrections.json',corrections)
    write(new/'math_review.json',rows)
    affected = sum(bool(r['samples']) for r in rows)
    n = sum(not r['remaining'] for r in rows)
    title = f'逐区复核 {len(rows)} 区 · {affected} 区新增 {len(added)} 字 · {n} 区墨迹全部分离'
    print(title,Counter(added.values()),Counter(r['decision'] for r in rows))
    print('pixels',sum(r['pixels'] for r in rows),sum(r['remaining'] for r in rows))
    html = ['<!doctype html><html lang="zh"><meta charset="utf-8"><title>公式复核</title>',
            '<style>body{font:16px system-ui;margin:3em;color:#173447}td,th{padding:6px 12px;border-bottom:1px solid #dae4ed}a{color:#006c71}</style>',
            f'<h2>{title}</h2><p>按原始编号排列。点击编号看原稿，点击剩余像素看待核区域。分类为视觉判断，剩余像素不计入已确认样本。</p>',
            '<table><tr><th>序号</th><th>原区域</th><th>新增字形</th><th>剩余情况</th><th>原像素</th><th>剩余像素</th></tr>']
    for r in rows:
        key = r['region_id']
        link = 'q'+str(int(key[5:8]))+'.html#'+key
        labels = ' '.join(escape(c) for sid,c in r['samples'])
        left = '<a href="'+link+'">'+str(r['remaining'])+'</a>' if r['remaining'] else '0'
        html.append(f'<tr><td>{r["index"]}</td><td><a href="../{old.name}/{link}">{key}</a></td><td>{labels}</td><td>{r["decision"]}</td><td>{r["pixels"]}</td><td>{left}</td></tr>')
    (new/'math_review.html').write_text(''.join(html)+'</table></html>',encoding='utf8')


if __name__=='__main__':
    trace(Path(sys.argv[1]),Path(sys.argv[2]),folder/sys.argv[3],Path(sys.argv[4]),read(Path(sys.argv[5])))
