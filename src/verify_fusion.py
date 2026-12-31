"""Replay training PCA scores, check page isolation and verify the profile interface."""
import csv
import math
import sys
from pathlib import Path

import numpy as np

from .profile_common import HOLDOUT, digest, read, read_table, table


def replay(folder, samples):
    p = read(folder / "parameters.json")
    with np.load(folder / "covariance.npz") as z:
        ids = z["train_sample_ids"].tolist()
        basis = z["components"]
        covariance = z["covariance"]
        assert p["features"] == z["feature_names"].tolist()
        assert len(ids) == p["train_samples"] == len(set(ids))
        assert not any(samples[i]["page_id"] == folder.name for i in ids)
        assert set(p["train_pages"]) == {samples[i]["page_id"] for i in ids}
    keys = {k:i for i,k in enumerate(p["keys"])}
    scores = read_table(folder / "scores.csv")
    assert [v["sample_id"] for v in scores if v["split"] == "train_fold"] == ids
    assert all(v["page_id"] == samples[v["sample_id"]]["page_id"] and
               ((v["page_id"] == folder.name) == (v["split"] == "held_page"))
               for v in scores)
    x = np.array([[samples[v["sample_id"]][k] for k in p["features"]] for v in scores],float)
    labels = [keys["__global__" if p["standardization"]=="global" else
                   samples[v["sample_id"]]["label"]] for v in scores]
    scale = np.asarray(p["scale"])[labels]
    raw = np.divide(x-np.asarray(p["center"])[labels],scale,
                    out=np.zeros_like(x),where=scale>0)
    centered = (np.clip(raw,-p["clip"],p["clip"])-p["mean"])/p["divisor"]
    expected = np.array([[r[f"pc{i+1}"] for i in range(len(basis))] for r in scores],float)
    np.testing.assert_allclose(centered@basis.T,expected,atol=1e-9,rtol=1e-9)
    np.testing.assert_allclose(np.cov(centered[:len(ids)].T),covariance,atol=1e-9)
    return dict(file=folder.relative_to(folder.parents[3]).as_posix(),samples=len(ids),
                held=len(scores)-len(ids),max_error=float(abs(centered@basis.T-expected).max()),
                result="passed")


def save(path,rows):
    """Keep the first audit table and write each replay to a mutable latest table.

    Matrix products can differ by a few ulps across BLAS dispatches.  Metadata
    must remain exact, while two independent calculations of the same maximum
    absolute score error are compared at 1e-12.  The actual replay tolerance in
    replay() remains 1e-9.  The original recompute.csv is never overwritten.
    """
    expected=[{k:str(v) for k,v in row.items()} for row in rows]
    if path.exists():
        observed=read_table(path)
        assert len(observed)==len(expected)
        for old,new in zip(observed,expected):
            assert old.keys()==new.keys()
            for key in old:
                if key=="max_error":
                    assert math.isclose(float(old[key]),float(new[key]),
                                        rel_tol=0.0,abs_tol=1e-12)
                else:
                    assert old[key]==new[key]
    else:
        table(path,expected)
    latest=path.with_name(path.stem+"_latest.csv")
    with latest.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(expected[0]))
        writer.writeheader()
        writer.writerows(expected)


def verify(run, profile=False):
    fusion = run/"exp12_fusion"
    root = fusion/"tables"
    samples = {r["sample_id"]:r for r in read_table(root/"sample_features.csv")}
    pages = sorted({v["page_id"] for v in samples.values()})
    assert len(samples)==5561 and len(pages)==17 and not HOLDOUT.intersection(pages)
    assert digest(fusion/"fusion_pca.py")==digest(Path(__file__).with_name("fusion_pca.py"))
    evidence = read_table(root/"feature_evidence.csv")
    for metric,rank in (("same_sample_perturbation_median_scaled","measurement_reliability_rank"),
                        ("same_label_cross_page_median_scaled","same_label_repeatability_rank"),
                        ("leave_label_scaled_error_median","cross_category_consistency_rank")):
        values = np.array([float(v[metric] or "nan") for v in evidence])
        assert np.isfinite(values).any()
        for value,v in zip(values,evidence):
            obtained=float(v[rank] or "nan")
            if np.isfinite(value):
                assert obtained==1+int((values<value).sum())
            else:
                assert np.isnan(obtained)
    allowed = {(v["sample_id"],v["method"]) for v in read_table(
        run/"exp01_qc/tables/sensitivity.csv") if v["valid"]=="True"}
    pairs = read_table(root/"perturbation_pairs.csv")
    assert all((v["sample_id"],v["method"]) in allowed for v in pairs)
    print("rankings and valid pairs checked",len(pairs))
    del pairs
    results = [replay(fusion/"models"/g/f,samples)
               for g in ("global_shape","local","combined","reduced")
               for f in pages+["full_train","full_train_global"]]
    with np.load(fusion/"arrays/bootstrap.npz") as b:
        for i,k in enumerate(b["feature_names"]):
            m = b[f"feature_{i}_multiplicities"]
            assert m.shape[1]==17 and (m.sum(axis=1)==17).all()
            assert b[f"feature_{i}_records"].shape==(len(m),4)
    with np.load(fusion/"arrays/pca_bootstrap.npz") as b:
        assert len(b.files)==801 and b["page_names"].tolist()==pages
        assert all(b[k].sum()==17 for k in b.files if k!="page_names")
    counts = {p:0 for p in pages}
    with (root/"predictions.csv").open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            assert row["held_page"]==row["page_id"]==samples[row["sample_id"]]["page_id"]
            counts[row["page_id"]]+=1
    assert counts=={r["held_page"]:int(r["prediction_rows"]) for r in read_table(root/"folds.csv")}
    if profile:
        from .profile_profile import verify_lock
        lock = verify_lock(run)
        dest = run/"exp14_profile"
        with np.load(dest/"arrays/vectors.npz") as z, np.load(dest/"arrays/missing_mask.npz") as m:
            names = z["feature_names"].tolist()
            assert names==read(dest/"schema.json")["fixed_vector"]["feature_order"]
            assert m["feature_names"].tolist()==names
            ids = [v["sample_id"] for v in read_table(dest/"tables/sample_index.csv")]
            assert ids==z["sample_ids"].tolist()==m["sample_ids"].tolist()==list(samples)
            x = np.asarray([[samples[i][k] or np.nan for k in names] for i in ids],float)
            np.testing.assert_allclose(z["values"],x,equal_nan=True)
            np.testing.assert_array_equal(m["missing"],np.isnan(x))
            assert m["fold_names"].tolist()==pages
            assert m["fold_ineligible"].shape==(17,len(ids),len(names))
            print("locked",lock["locked_file_count"],"vectors",x.shape,"missing",np.isnan(x).sum())
    save(run/"checks/E/recompute.csv",results)
    print("models",len(results),"predictions",sum(counts.values()),"max error",
          max(r["max_error"] for r in results))


if __name__=="__main__":
    verify(Path(sys.argv[1]),"--profile" in sys.argv)
