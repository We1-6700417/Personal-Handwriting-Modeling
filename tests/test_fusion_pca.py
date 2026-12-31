import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.fusion_pca import Cases, align, model_feature_groups, run_pca_models
from src.profile_common import read, read_table


def fixture():
    pages = list("ABCDEFGH")
    rows = [dict(page_id=p, sample_id=f"{p}{j}", label="x", aspect=i+j/10,
                 curvature_k=(i+j)**2, occupancy=i/20+j/7)
            for i,p in enumerate(pages) for j in range(3)]
    return rows, pages


class FusionTests(unittest.TestCase):
    def test_groups(self):
        groups = model_feature_groups(["width", "stroke_width_median", "occupancy",
                                       "orientation_representative_branch_id", "legacy_branches"])
        self.assertEqual(groups["local"], ["stroke_width_median"])
        self.assertEqual(groups["reduced"], ["occupancy"])
        self.assertEqual(groups["global_shape"], ["width", "occupancy"])

    def test_axes(self):
        ref = np.eye(3)[:2]
        a = align(ref, -ref[::-1])
        self.assertEqual(a["matched_components"], [2, 1])
        self.assertEqual(a["signs"], [-1, -1])
        self.assertAlmostEqual(max(a["subspace_principal_angles_deg"]), 0)
        self.assertAlmostEqual(max(align(ref, np.eye(3)[1:])["subspace_principal_angles_deg"]), 90)

    def test_weights(self):
        rows, pages = fixture()
        cases = Cases(rows, ["aspect"], pages)
        w = np.array([4,1,1,1,1,0,0,0])
        m = cases.fit(w, "global_shape", 5.)
        self.assertAlmostEqual(m["center"][0,0], .6)
        self.assertEqual(len(m["idx"]),24)
        with self.assertRaises(ValueError):
            cases.fit(np.array([8,0,0,0,0,0,0,0]), "global_shape", 5.)

    def test_replay(self):
        rows, pages = fixture()
        rows[1]["aspect"] = None
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "arrays").mkdir()
            full, ablation, failures, draws = run_pca_models(
                rows, ["aspect", "occupancy", "curvature_k"], folder,
                {"statistics": {"pca_bootstrap_runs": 4, "clip": 1.0}})
            self.assertEqual(failures, [])
            self.assertEqual(len(draws),16)
            self.assertEqual(len(ablation),40)
            self.assertEqual(len(full["combined"]["kept"]),23)
            for group in full:
                d = folder / "models" / group / "A"
                p = read(d / "parameters.json")
                self.assertNotIn("A",p["train_pages"])
                with np.load(d / "covariance.npz") as z:
                    self.assertNotIn("A0", z["train_sample_ids"])
                    scores = read_table(d / "scores.csv")
                    by_id = {r["sample_id"]:r for r in rows}
                    x = np.array([[by_id[row["sample_id"]][f] for f in p["features"]] for row in scores])
                    raw = (x - p["center"]) / p["scale"]
                    balanced = (np.clip(raw,-1,1)-p["mean"])/p["divisor"]
                    n = p["train_samples"]
                    np.testing.assert_allclose(np.cov(balanced[:n].T),z["covariance"],atol=1e-10)
                    np.testing.assert_allclose(balanced @ z["components"][0],
                                               [float(row["pc1"]) for row in scores],atol=1e-10)
                    row = next(r for r in ablation if r["group"]==group and r["fold"]=="A")
                    self.assertEqual(row["clipped_entries"],int((abs(raw[:n])>1).sum()))

    def test_fast_quartiles(self):
        from src.fusion_pca import quartiles
        cells = np.random.default_rng(59).normal(size=(11,17,20))
        cells[:3, :4] = np.nan
        cells[3:, :7] = np.nan
        np.testing.assert_allclose(quartiles(cells),np.nanpercentile(cells,[25,50,75],axis=1))
