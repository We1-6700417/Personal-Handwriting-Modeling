"""Unconstrained moment estimator for a crossed label/page random-intercept model."""
from collections import Counter
from pathlib import Path
import sys

import numpy as np

from .profile_common import read_table, table


def grouped(x, groups):
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=x)
    return int(counts @ (counts-1)), float(sums @ sums - x @ x)


def estimate(x, label, page):
    """Mean off-diagonal products. Subtract unrelated pairs to eliminate mean²."""
    x = np.asarray(x,float)
    valid = np.isfinite(x)
    x = x[valid]
    if not len(x):
        return dict(status="empty")
    x = x - x.mean()
    l = np.unique(np.asarray(label)[valid],return_inverse=True)[1]
    p = np.unique(np.asarray(page)[valid],return_inverse=True)[1]
    cell = np.unique(l*(1+p.max())+p,return_inverse=True)[1]
    n = len(x)
    nc, sc = grouped(x,cell)
    nl, sl = grouped(x,l)
    npg, sp = grouped(x,p)
    other = n*(n-1)-nl-npg+nc
    out = dict(samples=n,pages=int(p.max()+1),labels=int(l.max()+1),
               repeated_cells=int((np.bincount(cell)>=2).sum()),
               pairs_cell=nc//2,pairs_label=(nl-nc)//2,pairs_page=(npg-nc)//2,
               pairs_unrelated=other//2)
    if min(nl-nc,npg-nc,other)<=0 or out["repeated_cells"]<10:
        return dict(**out,status="insufficient_replication")
    base = (x.sum()**2-x@x-sl-sp+sc)/other
    a = (sl-sc)/(nl-nc)-base
    b = (sp-sc)/(npg-nc)-base
    c = sc/nc-base-a-b
    residual = x@x/n-sc/nc
    total = a+b+c+residual
    out.update(label_var=a,page_var=b,interaction_var=c,residual_var=residual,
               total=total,method="unconstrained_pair_moments")
    if total<=0 or min(a,b,c,residual)<0:
        return dict(**out,status="boundary_or_negative_use_robust_statistics")
    return dict(**out,status="interior",label_fraction=a/total,page_fraction=b/total,
                interaction_fraction=c/total,residual_fraction=residual/total)


def run(root):
    rows = read_table(root/"exp12_fusion/tables/sample_features.csv")
    assert {r["sample_id"] for r in rows}=={r["sample_id"] for r in read_table(root/"inputs/train_ids.csv")}
    label,page = ([r[k] for r in rows] for k in ("label","page_id"))
    results=[]
    for item in read_table(root/"exp12_fusion/tables/eligibility.csv"):
        if item["kind"]!="continuous":
            continue
        f=item["feature"]
        results.append(dict(feature=f,**estimate([r[f] or np.nan for r in rows],label,page)))
    path=root/"checks/E/crossed_variance.csv"
    fields=list(dict.fromkeys(k for row in results for k in row))
    if path.exists():
        assert read_table(path)==[{k:str(row.get(k,"")) for k in fields} for row in results]
    else:
        table(path,results,fields)
    print(Counter(r["status"] for r in results))


if __name__=="__main__":
    run(Path(sys.argv[1]))
