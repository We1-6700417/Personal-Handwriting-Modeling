"""Local integrity manifest for the review release. Reruns verify without rewriting."""
import csv
import hashlib
import sys
from pathlib import Path
from collections import Counter
from .batch import read,write


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze(root):
    pages = read(root/'manifest.json')['pages']
    samples, links, hashes = {}, {}, {}
    if [p['page'] for p in pages] != [f'MESO_{n:03}' for n in range(1,23)]:
        raise ValueError('page order')
    for i,p in enumerate(pages,1):
        pid = p['page']
        file = root/(pid+'.json')
        hashes[pid] = digest(file)
        data = read(file)
        if digest(Path(data['page']['image_path'])) != data['page']['sha256']:
            raise ValueError(pid)
        html = (root/f'q{i}.html').read_text(encoding='utf8')
        for r in data['regions']:
            key = r['region_id']
            if key in links or html.count(f'id="{key}"') != 1:
                raise ValueError(key)
            links[key] = (f'q{i}.html#{key}',hashes[pid])
        for r in data['samples']:
            key = r['sample_id']
            if key in samples or r['annotation_status'] != 'verified':
                raise ValueError(key)
            samples[key] = r['character_label']
    with (root/'queue.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if links.pop(row['id']) != (row['link'],row['source_sha256']):
                raise ValueError(row['id'])
    if links:
        raise ValueError('missing review links')
    groups = read(root/'fractions.json')
    for g in groups:
        if hashes[g['page_id']] != g['ledger_sha256']:
            raise ValueError(g['id'])
        for sid,label in g['numerator']+g['denominator']:
            if not sid.startswith(g['page_id']+'_') or samples[sid] != label:
                raise ValueError(sid)
    counts = Counter(samples.values())
    result = dict(samples=len(samples),labels=len(counts),digits=[counts[str(i)] for i in range(10)],
                  groups=len(groups),members=sum(len(g['numerator']+g['denominator']) for g in groups))
    print(result)
    path = root/'checkpoint.json'
    result['files'] = {p.name:digest(p) for p in sorted(root.iterdir()) if p.is_file() and p!=path}
    if path.exists():
        if result != read(path):
            raise ValueError('release changed')
    else:
        write(path,result)
    return samples


if __name__ == '__main__':
    samples = freeze(Path(sys.argv[1]))
    pilot = Path('outputs/features.csv')
    if pilot.exists():
        with pilot.open(encoding='utf-8-sig',newline='') as f:
            rows = [r for r in csv.DictReader(f) if r['course_id']=='mesoscale']
        print('Historical mesoscale ID and label matches',sum(samples.get(r['sample_id'])==r['character_label']
                                                    for r in rows),'of',len(rows))
