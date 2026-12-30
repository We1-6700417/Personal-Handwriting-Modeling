"""Reconcile visual decisions with two frozen ledgers in original page coordinates."""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from .batch import read
from .freeze import digest
from .mathreview import decode

SCOPE = {'fragment_or_mark': 'f', 'additional_review': 'a', 'math': 'm'}


def window(image, row):
    x, y, right, bottom = row['bounding_box']
    return image[y:bottom, x:right]


def compare_page(old, new, retired):
    """Attribute every new pixel to a reviewed region or an explicit old sample."""
    if old['page'] != new['page']:
        raise ValueError('page changed')
    page = old['page']
    previous = {s['sample_id']: s for s in old['samples']}
    current = {s['sample_id']: s for s in new['samples']}
    removed = previous.keys() - current.keys()
    if removed != set(retired):
        raise ValueError('unexpected removals')
    if any(previous[k] != current[k] for k in previous.keys() & current.keys()):
        raise ValueError('existing sample edited')
    owners = np.zeros((page['height'], page['width']), dtype=np.int32)
    ids = ['']
    for sid in sorted(current.keys() - previous.keys()):
        s = current[sid]
        if s['annotation_status'] != 'verified':
            raise ValueError(sid)
        view = window(owners, s)
        mask = decode(s)
        if view[mask].any():
            raise ValueError('overlapping additions')
        view[mask] = len(ids)
        ids.append(sid)
    merges = {}
    for sid in removed:
        s = previous[sid]
        view = window(owners, s)
        mask = decode(s)
        found = np.unique(view[mask])
        if len(found) != 1 or not found[0]:
            raise ValueError('lost or split old ink')
        merges[sid] = ids[found[0]]
        view[mask] = 0
    result = {}
    linked = set()
    for row in old['regions']:
        if row['reason'] not in SCOPE:
            continue
        view = window(owners, row)
        mask = decode(row)
        counts = Counter(ids[v] for v in view[mask] if v)
        linked.update(counts)
        result[row['region_id']] = counts
        view[mask] = 0
    if owners.any() or linked != set(ids[1:]):
        raise ValueError('outside review scope')
    return result, merges


def report(old, new, decisions, output):
    # Decisions are indexed by frozen region ID, not regenerated queue position.
    notes = read(decisions)
    checkpoints = [read(p / 'checkpoint.json')['files'] for p in (old, new)]
    changes = read(new / 'review_changes.json')
    rows = []
    totals = Counter()
    for path in sorted(old.glob('MESO_*.json')):
        for root, files in zip((old, new), checkpoints):
            if digest(root / path.name) != files[path.name]:
                raise ValueError(path)
        a, b = read(path), read(new / path.name)
        retired = [s for s in changes if s.startswith(path.stem + '_')]
        hits, merges = compare_page(a, b, retired)
        labels = {s['sample_id']: s['character_label'] for s in b['samples']}
        for r in a['regions']:
            key = r['region_id']
            if key not in hits:
                continue
            decision = notes.pop(key)
            counts = hits[key]
            if decision['reason'] != r['reason'] or set(decision['samples']) != set(counts):
                raise ValueError(key)
            if not decision['note'].strip():
                raise ValueError('missing decision ' + key)
            action = ('留存未采纳' if not counts else
                      '全部采纳' if sum(counts.values()) == r['pixels'] else '部分采纳')
            totals[r['reason'], action] += 1
            rows.append([key, r['reason'], decision['tile'], action, decision['note'],
                         ' '.join(f'{s}={labels[s]}' for s in counts),
                         ' '.join(s for s, target in merges.items() if target in counts),
                         sum(counts.values()), r['pixels'], checkpoints[0][path.name],
                         f"q{int(path.stem[-3:])}.html#{key}"])
    if notes:
        raise ValueError('unmatched decisions')
    with output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['region_id','reason','tile','action','note','samples','merged_from',
                         'accepted_pixels','source_pixels','source_sha256','source_link'])
        writer.writerows(rows)
    print(len(rows), totals)


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))
