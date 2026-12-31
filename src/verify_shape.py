"""Independent fixed-list reconstruction checks on the training arrays."""
from pathlib import Path
import sys
import re
import numpy as np
from .profile_common import read_table, table


def project(mass):
    # Fraction of each unit pixel allocated to every projection bin.
    edges = np.linspace(0,len(mass),33)
    return np.diff(np.interp(edges,np.arange(len(mass)+1),np.r_[0,mass.cumsum()]))/mass.sum()


def save(path,rows):
    if path.exists():
        assert read_table(path)==[{k:str(v) for k,v in row.items()} for row in rows]
    else:
        table(path,rows)


def verify(r):
    ids = [v["sample_id"] for v in read_table(r/"checks/A/recompute.csv")]
    assert set(ids) <= {v["sample_id"] for v in read_table(r/"inputs/train_ids.csv")}
    geo = {v["sample_id"]:v for v in read_table(r/"exp02_geometry/tables/geometry.csv")}
    rings = {(v["sample_id"],v["ring"]):v for v in read_table(r/"exp03_fourier/tables/rings.csv")}
    out = {s:[] for s in "BCD"}
    with np.load(r/"exp11_layout/arrays/projections.npz") as z:
        px,py=z["projection_x"],z["projection_y"]
        index=z["sample_ids"].tolist()
    for sid in ids:
        def load(folder):
            return np.load(r/folder/"arrays"/(sid+".npz"))
        with load("baseline") as base, load("exp03_fourier") as z:
            mask = z["mask"].astype(bool)
            np.testing.assert_array_equal(mask,base["mask"].astype(bool))
            assert mask.sum()==int(geo[sid]["area"])
            errors=[]
            for key in z.files:
                if not key.endswith("_n512_coefficients") or not z[key].size:
                    continue
                row = rings[sid,key.split("_")[0][4:]]
                omitted = np.abs(np.fft.fftfreq(512)*512)>4
                errors.append(abs(np.linalg.norm(z[key][omitted])-float(row["rmse4"])))
            out["B"].append(dict(sample_id=sid,rings=len(errors),k4_error=max(errors,default=0)))
        with load("exp06_curvature") as z:
            errors=[]
            for key in z.files:
                if re.fullmatch(r"branch\d+_tangent",key):
                    v=z[key[:-7]+"valid"].astype(bool)
                    t,n=z[key][v],z[key[:-7]+"normal"][v]
                    errors.extend(abs((t*n).sum(axis=1)))
                    errors.extend(abs((t*t).sum(axis=1)-1))
            out["C"].append(dict(sample_id=sid,checks=len(errors),frame_error=max(errors,default=0)))
        y,x=np.nonzero(mask)
        mask=mask[y.min():y.max()+1,x.min():x.max()+1]
        i=index.index(sid)
        err=max(abs(project(mask.sum(0))-px[i]).max(),abs(project(mask.sum(1))-py[i]).max())
        out["D"].append(dict(sample_id=sid,projection_error=err))
    for stage,rows in out.items():
        worst=max(list(row.values())[-1] for row in rows)
        print(stage,len(rows),worst)
        assert worst<1e-9
        save(r/f"checks/{stage}/recompute.csv",rows)


if __name__=="__main__":
    verify(Path(sys.argv[1]))
