import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.m5 import primitives as p
from src.m5.io import load


class PrimitiveMath(unittest.TestCase):
    def test_known_cubic_and_reverse(self):
        controls = np.array([[0., 0.], [.2, .3], [.7, -.2], [1., 0.]])
        t = np.linspace(0, 1, 80)
        points = p.bezier(controls, t)
        recovered, error = p.fit_cubic(points, t)
        np.testing.assert_allclose(recovered, controls, atol=1e-8, rtol=1e-8)
        self.assertLess(error, 1e-12)
        reverse, _ = p.fit_cubic(points[::-1], t)
        np.testing.assert_allclose(reverse, controls[::-1], atol=1e-8)

    def test_two_piece_and_line(self):
        t = np.linspace(0, 1, 81)
        c1 = np.array([[0., 0.], [.1, .2], [.4, .3], [.5, .1]])
        c2 = np.array([[.5, .1], [.7, -.2], [.9, .1], [1., 0.]])
        points = np.vstack([p.bezier(c1, 2*t[:41]), p.bezier(c2, 2*t[:41])[1:]])
        pieces, curve, split = p.fit_two(points, t)
        self.assertEqual(split, 40)
        np.testing.assert_allclose(pieces[0][-1], pieces[1][0])
        self.assertLess(np.sqrt(np.mean((curve-points)**2)), 1e-8)
        straight = p.fit_all(np.column_stack([t, np.zeros_like(t)]))
        self.assertEqual(straight["selected"], "line")
        self.assertLess(straight["full"]["line"], 1e-12)

    def test_local_inverse_and_metrics(self):
        t = np.linspace(0, 1, 50)
        points = np.column_stack([3*t+2, 4*t-1])
        oriented, local, reverse, m = p.local_coordinates(points)
        rebuilt = m["_start"]+m["length"]*(local[:, :1]*m["_chord"]+local[:, 1:]*m["_normal"])
        np.testing.assert_allclose(rebuilt, oriented, atol=1e-12)
        self.assertAlmostEqual(m["chord_ratio"], 1.)
        self.assertLess(m["bow_abs"], 1e-12)
        curved = np.column_stack([t, .2*np.sin(np.pi*t)])
        self.assertGreater(p.primitive_metrics(curved)["bow_abs"], .1)

    def test_balanced_template(self):
        g = pd.DataFrame(dict(page_id=["a"]*2+["b"]*4,
            sample_id=["s"]*2+["u"]*4, label=["x"]*2+["y"]*4,
            p1x=[0., 2.]+[4.]*4, p1y=[0.]*6, p2x=[1.]*6, p2y=[2.]*6))
        mean, cov, pages, labels = p.balanced_template(g)
        self.assertEqual(mean[0, 0], 2.5)  # page a mean 1, page b mean 4
        self.assertEqual(pages, ["a", "b"])
        self.assertEqual(labels, 2)
        self.assertGreater(cov[0, 0], 0.)

    def test_small_components(self):
        mask = np.zeros((20, 20), bool)
        mask[2, 2] = True
        mask[5:15, 8:10] = True
        rows = p.component_features(mask)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["area"], 1)



    def test_within_sample_weighting(self):
        tab = pd.DataFrame(dict(sample_id=["a", "a", "a", "b"], length=[1., 3., 8., 6.],
                                bow_abs=[0., 1., np.nan, 2.], line_rmse_ratio=[1., 0., np.nan, 3.]))
        metrics = p._sample_metrics(tab).set_index("sample_id")
        self.assertTrue(metrics.index.is_unique)
        self.assertEqual(metrics.loc["a", "bow_abs"], .75)
        self.assertEqual(metrics.loc["a", "line_rmse_ratio"], .25)

    def test_support_and_page_isolation(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            for d in ("tables", "arrays"):
                (out/d).mkdir()
            frame, arrays = [], {}
            t = np.linspace(0., 1., 32)
            line = np.column_stack([t, 0*t])
            for i in range(6):
                for j in range(6):
                    sid = f"p{i}-{j}"
                    arrays[sid] = (line, line)
                    frame.append(dict(page_id=f"MESO_{i+1:03d}", label=str(j), sample_id=sid,
                        segment_id=sid, length=20, template_eligible=1, template_group="test",
                        p1x=1/3, p1y=int(i == 0), p2x=2/3, p2y=0.))
            p._template_predictions(out, pd.DataFrame(frame), arrays)
            with np.load(out/"models/MESO_001/templates.npz", allow_pickle=False) as z:
                self.assertEqual(z["means"][0, 0, 1], 0.)
                self.assertEqual(z["quantiles"].shape, (1, 2, 4))
                self.assertEqual(z["correlations"].shape, (1, 4, 4))
            scores = pd.read_csv(out/"tables/template_scores.csv")
            self.assertTrue((scores.fold == scores.page_id).all())
            self.assertTrue((scores.supported == 1).all())
            self.assertLess(scores.iloc[0].template_rmse_ratio, 1e-12)
            p._template_predictions(out, pd.DataFrame(frame[:-1]), arrays)
            scores = pd.read_csv(out/"tables/template_scores.csv")
            self.assertEqual(scores[scores.fold == "MESO_001"].supported.sum(), 0)

class PrimitivePipeline(unittest.TestCase):
    def test_synthetic_run(self):
        from src.m5 import primitives
        from tests.test_m5_functional import synthetic_stage
        with TemporaryDirectory() as tmp:
            root, base = Path(tmp)/"run", Path(tmp)/"base"
            root.mkdir(); base.mkdir()
            synthetic_stage(root, base)
            result = primitives.run(root, base, pilot=True)
            out = root/"tmp/exp16_primitives/pilot"
            self.assertGreater(result["segments"], 0)
            for name in ("primitives.csv", "fit_errors.csv", "control_points.csv", "transforms.csv",
                         "template_scores.csv", "paired_changes.csv", "measurement.csv", "components.csv"):
                self.assertTrue((out/"tables"/name).is_file(), name)
            self.assertTrue((out/"models/full_train/templates.npz").is_file())
            table = pd.read_csv(out/"tables/primitives.csv")
            closed = table[table.closed == 1]
            self.assertTrue(len(closed))
            self.assertTrue(closed.bow_abs.isna().all())
            self.assertTrue(closed.periodic_rmse_ratio.notna().all())
            self.assertTrue(pd.read_csv(out/"tables/primary.csv").sample_id.is_unique)
            pairs = pd.read_csv(out/"tables/paired_changes.csv")
            self.assertTrue(len(pairs))
            self.assertFalse(pairs.duplicated(["sample_id", "method", "feature"]).any())
            for png in (out/"figures").glob("*.png"):
                self.assertTrue(png.with_suffix(".json").is_file())
            review = pd.read_csv(out/"tables/semantic_review.csv")
            self.assertTrue(set(review.figure) <= {p.stem for p in (out/"figures").glob("*.png")})
            for png in (out/"figures").glob("*.png"):
                if png.stem.startswith(("primitive_atlas", "bad_fits")):
                    self.assertLessEqual(len(load(png.with_suffix(".json"))["selection"]), 30)


if __name__ == "__main__":
    unittest.main()
