"""Hash-checked partitions, deterministic page splits and paired comparisons."""
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from .io import PAGES, digest, load, require, save


def splits(df):
    pages = sorted(df.page_id.unique())
    require(set(pages) <= set(PAGES), "page outside training")
    for p in [*pages, "full_train"]:
        mask = (df.page_id == p).to_numpy()
        require(not set(df.sample_id[mask]) & set(df.sample_id[~mask]), p)
        yield p, ~mask, mask


def rng(experiment, page=0, batch=0):
    return np.random.default_rng(np.random.SeedSequence([59, experiment, page, batch]))


def intervals(values, exp, stream=0, draws=1000):
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, status="no_support")
    b = np.median(rng(exp, 0, stream).choice(x, (draws, len(x))), axis=1)
    return dict(n=len(x), median=float(np.median(x)), iqr=np.percentile(x, [25, 75]).tolist(),
                positive=int((x > 0).sum()), interval=np.percentile(b, [2.5, 97.5]).tolist(),
                draws=draws, status="descriptive")


def read_frame(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"label": str})


def partition(root, name, key, src, worker, pilot=False, extra=()):
    """Build into a private attempt and publish one manifest last. Never replace a bad shard."""
    term = name + ("_pilot" if pilot else "")
    index = root / "checkpoints" / term / (key + ".json")
    meta = dict(config=digest(root / "config.json"), inputs=digest(root / "checks/init.json"),
                source={str(p): digest(p) for p in [src, __file__, *extra]},
                stream=[59, int(name[3:]), key], status="passed")
    if index.exists():
        prev = load(index)
        folder = root / prev["folder"]
        if all(prev.get(k) == v for k, v in meta.items()) and all(
                (folder / k).is_file() and digest(folder / k) == sha for k, sha in prev["files"].items()):
            return folder
        require(prev["source"] == meta["source"], "source changed: start a child run")
        index.rename(folder / "invalidated.json")
    parent = root / "tmp" / term
    parent.mkdir(parents=True, exist_ok=True)
    attempt = Path(tempfile.mkdtemp(dir=parent, prefix=key + "_"))
    worker(attempt)
    manifest = {p.relative_to(attempt).as_posix(): digest(p) for p in attempt.rglob("*") if p.is_file()}
    require(manifest, key)
    save(index, dict(meta, files=manifest, folder=attempt.resolve().relative_to(root.resolve()).as_posix()))
    return attempt


def publish(folder, out):
    for p in folder.rglob("*"):
        if p.is_file():
            q = out / p.relative_to(folder)
            q.parent.mkdir(parents=True, exist_ok=True)
            if q.exists():
                require(digest(p) == digest(q), str(q))
            else:
                shutil.copyfile(p, q)


def primary_q(root, out, axial=False):
    from .matching import q_tables
    v = read_frame(root / "a_reliability/tables/variants.csv")
    frame = v.loc[v.method == "exact", ["sample_id", "label", "page_id", "size_bin"]]
    t = out / "tables"
    prim = read_frame(t / "primary.csv")
    exact = frame.merge(prim[prim.scale.astype(str) == "1.5"][["sample_id", "value"]],
                        how="left", validate="1:1")
    changes = read_frame(t / "paired_changes.csv")
    stats, cross, pairs = q_tables(exact.to_dict("records"), changes.to_dict("records"), axial)
    for name, records in zip(["measurement", "cross_pairs", "paired_support"], [stats, cross, pairs]):
        pd.DataFrame(records or [], columns=list(records[0]) if records else ["method"]).to_csv(
            t / (name + ".csv"), index=False)
    return stats
