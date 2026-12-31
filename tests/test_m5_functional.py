"""Mathematical acceptance tests for M5 EXP15 using analytic fixtures only."""
import json
import unittest
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.m5 import functional_math as fm
from src.m5 import functional as exp15
from src.m5.functional_folds import fold_data, held_replay, losses, solve, stability, rng
from src.m5.io import CONFIG, digest, load


class FunctionalGeometryTest(unittest.TestCase):
    def test_dimensionless(self):
        s = np.linspace(0, 6, 45)
        np.testing.assert_array_equal(fm.dimensionless(s, np.zeros_like(s)), np.zeros(128))
        np.testing.assert_allclose(fm.dimensionless(s, np.sin(s)),
                                   fm.dimensionless(2*s, np.sin(s)/2), atol=1e-12)
        for sign in [1, -1]:
            t = np.linspace(0, 10*np.pi, 140, endpoint=False)
            k = fm.dimensionless(t, sign*np.ones_like(t)/5, True)
            np.testing.assert_allclose(k, sign*2*np.pi, atol=1e-12)
            path = fm.replay(k, [np.pi/2], True)[0]
            self.assertLess(abs(path[-1]), 1e-10)
            self.assertAlmostEqual(abs(path[64]), 1/np.pi, delta=1e-4)
        with self.assertRaises(ValueError):
            fm.dimensionless([0, 1, 2], [1, np.nan, 3])

    def test_orientation(self):
        self.assertIsNone(fm.orientation(np.array([[0, 0], [0, .05]]), 1))
        self.assertTrue(fm.orientation(np.array([[0, 0], [1e-10, -1]]), 1))
        self.assertTrue(fm.orientation(np.array([[0, 0], [-1, .4]]), 1.5))
        self.assertFalse(fm.orientation(np.array([[0, 0], [0, .3]]), .4))

    def test_no_mirror(self):
        a = np.array([1., 3., 9., -1., 2.])
        for c in [True, False]:
            b = fm.reversed_k(a, c)
            np.testing.assert_array_equal(fm.reversed_k(b, c), a)
            other = np.roll(b, 3) if c else b
            distance, reverse, shift, ties = fm.align(a, [other, -a], c)
            self.assertAlmostEqual(distance[0], 0.)
            self.assertTrue(reverse[0])
            self.assertEqual(ties[0], 1)
            self.assertGreater(distance[1], .1)
            np.testing.assert_allclose(fm.transform(other, reverse[0], shift[0], c, True), a)
        k = np.ones(8)
        self.assertEqual(fm.align(k, [k], True)[3][0], 8)

    def test_medoid(self):
        rng = np.random.default_rng(59)
        a = rng.normal(size=(17, 16))
        pages = [0]*12+[1]*5
        index, ids, losses = fm.medoid(a, pages, rng)
        self.assertEqual(index, ids[losses.argmin()])
        self.assertEqual(sum(ids >= 12), 5)
        self.assertEqual(sum(ids < 12), 5)

    def test_events(self):
        peaks, changes = fm.events([1., .4, -.6, -.1, .1, 0], 1, True, .2)
        self.assertEqual(peaks, [0, 2/6])
        self.assertEqual(changes, [2/6])

    def test_weights(self):
        p = fm.balanced(["a", "b", "b", "b"], ["i", "j", "j", "k"])
        np.testing.assert_allclose(p, [.5, .125, .125, .25])

    def test_fit(self):
        rng = np.random.default_rng(59)
        for n in [32, 33]:
            for closed in [False, True]:
                w = fm.weights(n, closed)
                b = fm.comparison_basis(n, closed)
                np.testing.assert_allclose((b*w) @ b.T, np.eye(n), atol=1e-9)
                k = rng.normal(size=(17, n))
                p = rng.uniform(size=17)
                model = fm.fit(k, p/p.sum(), closed)
                self.assertEqual(model["rank"], 16)
                self.assertLess(model["full_error"], 1e-8)
                self.assertLess(model["orthogonality"], 1e-9)
                self.assertEqual(model["max_error_increase"], 0.)
                x = k - model["mean"]
                phi = model["phi"]
                previous = np.inf
                for r in range(1, 17):
                    loss = np.linalg.norm((x - (x*w) @ phi[:r].T @ phi[:r])*np.sqrt(w))
                    self.assertLessEqual(loss, previous + 1e-10)
                    previous = loss
                self.assertLess(previous, 1e-8)
                self.assertEqual(fm.fit(np.ones_like(k), p/p.sum(), closed)["rank"], 0)

    def test_mode_alignment(self):
        eye = np.eye(4)*2
        base = dict(phi=eye, weights=np.ones(4)/4, power=np.array([4, 4, 2, 1]))
        phi = np.array([[1, 1], [-1, 1]]) @ eye[:2]/np.sqrt(2)
        new = dict(phi=np.vstack((phi, -eye[3], eye[2])))
        rows = list(fm.compare_modes(base, new))
        self.assertLess(rows[0]["max_principal_angle_rad"], 1e-7)
        self.assertEqual(rows[2]["matched_axis"], 4)
        self.assertEqual(rows[2]["abs_dot"], 1.)


def frame(rows, closed=False):
    """Minimal functions frame with the columns the fold helpers consume."""
    n = len(rows)
    return pd.DataFrame(dict(
        page_id=[f"MESO_{1 + i % 3:03d}" for i in range(n)], sample_id=[f"s{i}" for i in range(n)],
        segment_id=[f"s{i}:exact:0:1.5:0" for i in range(n)], method="exact", scale="1.5",
        label=["a"]*n, character_type="han", size_bin=0, closed=int(closed),
        length=np.full(n, 30.), reverse_chord=np.zeros(n, int), index_global=np.arange(n)))


class FoldHelperTest(unittest.TestCase):
    def test_solve_open_orientation(self):
        random = np.random.default_rng(59)
        k = random.normal(size=(4, 32))
        g = frame(k)
        g["reverse_chord"] = [0, 1, 0, -1]
        model, x, ok, rev, off, ties, d, align = solve(k, g, False, np.ones(4, bool), rng(1, 32))
        np.testing.assert_array_equal(rev, [False, True, False, False])
        np.testing.assert_array_equal(x[1], fm.reversed_k(k[1]))
        np.testing.assert_array_equal(x[0], k[0])
        self.assertEqual(ok.tolist(), [True, True, True, False])
        self.assertEqual(ties.tolist(), [1, 1, 1, 2])
        self.assertTrue(np.isnan(d).all())
        self.assertEqual(align, {})
        self.assertEqual(model["rank"], 2)  # three oriented rows minus the mean
        self.assertEqual(set(np.flatnonzero(~ok)), {3})

    def test_solve_closed_medoid_frame(self):
        random = np.random.default_rng(59)
        k = random.normal(size=(5, 16))
        g = frame(k, True)
        model, x, ok, rev, off, ties, d, align = solve(k, g, True, np.ones(5, bool), rng(1, 16))
        distance, reverse, shift, _ = fm.align(model["reference"], x, True)
        np.testing.assert_allclose(distance, d, atol=1e-12)
        np.testing.assert_array_equal(reverse, np.zeros(5, bool))
        self.assertEqual(len(align["members"]), 3)  # one per page, the smallest page has one loop
        self.assertIn(align["reference"], align["members"])

    def test_replay_losses(self):
        k = np.full((2, 128), 2*np.pi)
        w = fm.weights(128, True)
        truth = fm.replay(k, [np.pi/2], True)
        out = losses(k, k, w, True, [np.pi/2, np.pi/2], truth, truth)
        self.assertEqual(out["rmse"].max(), 0)
        self.assertEqual(out["position_rmse"].max(), 0)
        self.assertLess(out["closure_gap"].max(), 1e-12)
        bias = losses(k, k + .1, w, True)
        np.testing.assert_allclose(bias["turn_bias"], .1)
        with self.assertRaises(ValueError):
            fm.fit(np.ones((3, 8)), np.array([.5, .5, 0]), True)

    def test_page_leakage_rejected(self):
        f = frame(np.zeros((2, 8)))
        f.loc[1, "sample_id"] = "s0"
        with self.assertRaisesRegex(ValueError, "leakage"):
            fold_data(f, {}, "MESO_002", Path("."))

    def test_held_replay_and_scores(self):
        random = np.random.default_rng(59)
        f = frame(random.normal(size=(6, 16)))
        f["page_id"] = ["MESO_001"]*3 + ["MESO_002"]*3
        k = random.normal(size=(6, 128))
        data = dict(K64=k, xy=random.normal(size=(6, 128)) + 1j*random.normal(size=(6, 128)),
                    tangent=np.ones((6, 128), complex))
        train = (f.page_id != "MESO_002").values
        model, x, ok, rev, off, ties, _, _ = solve(k, f, False, train, rng(2, 128))
        rows, scores = held_replay(f, ~train & ok, data, model, x, rev, off, False, 128, "MESO_002")
        self.assertEqual(len(scores), 3)
        self.assertEqual(scores.n_scores.iloc[0], model["rank"])
        self.assertEqual(scores["reverse"].tolist(), [0, 0, 0])
        self.assertEqual(sorted({r.rank_rule.iloc[0] for r in rows}),
                         sorted({str(r) for r in (1, 2, 4) if r <= model["rank"]}
                                | ({"r95"} if model["r95"] else set())))
        for r in rows:
            self.assertGreaterEqual(r.gain_fixed.iloc[0], r.gain_mean.iloc[0] - 1e-12
                                    - abs(r.fixed_rmse.iloc[0] - r.mean_rmse.iloc[0]))
            self.assertGreaterEqual(r.rmse.iloc[0], 0)
            self.assertTrue(np.isnan(r.closure_gap.iloc[0]))

    def test_stability_deterministic(self):
        random = np.random.default_rng(59)
        f = frame(random.normal(size=(9, 16)))
        f["page_id"] = [f"MESO_{1 + i // 3:03d}" for i in range(9)]
        data = dict(K128=random.normal(size=(9, 128)))
        full, *_ = solve(data["K128"], f, False, np.ones(9, bool), rng(0, 128))
        full = {"open_128_" + key: value for key, value in full.items()}
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.mkdir()
            b.mkdir()
            stability(f, data, full, 0, 3, a)
            stability(f, data, full, 0, 3, b)
            self.assertEqual(load(a/"draws.json"), load(b/"draws.json"))
            self.assertEqual(digest(a/"stability.csv"), digest(b/"stability.csv"))
            table = pd.read_csv(a/"stability.csv")
            self.assertEqual(sorted(table.replicate.unique()), [0, 1, 2])
            self.assertEqual(sorted(table.axis.unique()), list(range(1, 9)))
            with np.load(a/"modes.npz") as z:
                self.assertEqual(z["open_phi"].shape[1:], (128,))
                self.assertEqual(len(z["open_replicate"]), len(z["open_axis"]))


def synthetic_stage(root, base):
    """A miniature M5-A: three training pages, open strokes and one ring per page."""
    from PIL import Image, ImageDraw
    from src.m5.reliability import replay, load_branches
    from src.m5.matching import match, COLUMNS, META
    from src.profile_qc import perturb_mask

    def mask(kind, variant):
        image = Image.new("L", (64, 64), 0)
        draw = ImageDraw.Draw(image)
        if kind == "ring":
            y, x = np.mgrid[-32:32, -32:32]
            d = np.hypot(x, y)
            a = np.asarray(image).copy()
            a[(d > 15) & (d < 19)] = 255
            image = Image.fromarray(a)
            draw = ImageDraw.Draw(image)
            draw.line([[(6, 58), (58, 58)], [(4, 40), (20, 56)], [(58, 6), (58, 20)]][variant],
                      fill=255, width=5)
        elif variant == 0:
            draw.line([(6, 9), (57, 9)], fill=255, width=5)
            draw.arc([10, 20, 54, 56], 200, 340, fill=255, width=5)
        elif variant == 1:
            points = [(8 + 48*t, 32 + 12*np.sin(2*np.pi*t)) for t in np.linspace(0, 1, 60)]
            draw.line(points, fill=255, width=5)
            draw.line([(10, 56), (54, 56)], fill=255, width=5)
        else:
            draw.arc([8, 8, 56, 56], 0, 90, fill=255, width=5)
            draw.line([(6, 60), (30, 44)], fill=255, width=5)
        return np.asarray(image) > 0

    a = root / "tmp/a_reliability/pilot"
    segments, variants, matches = [], [], []
    for p, pid in enumerate(["MESO_001", "MESO_002", "MESO_003"]):
        for s, kind in enumerate(["stroke", "ring"]):
            sid, label = f"{pid}_{s:04d}", "abcdef"[2*p + s]
            meta = dict(sample_id=sid, page_id=pid, label=label, character_type="han", size_bin=(p + s) % 3)
            exact = mask(kind, (p + s) % 3)
            branches = {}
            for method, m in (("exact", exact), ("threshold_155", exact),
                              ("erode_3x3", perturb_mask(exact, "erode"))):
                arrays, rows, _ = replay(m, sid, method, [0, 0, 64, 64])
                path = a / "arrays" / pid / sid / f"{method}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, **arrays)
                segments += [dict(meta, method=method, array_path=f"arrays/{pid}/{sid}/{method}.npz", **r)
                             for r in rows]
                variants.append(dict(meta, method=method, valid=1, exclusion_reason="", exp01_valid=1,
                                     canonical_155=1, array_path=f"arrays/{pid}/{sid}/{method}.npz",
                                     area=int(m.sum()), sha256=digest(path)))
                branches[method] = arrays
            original = load_branches(a / "arrays" / pid / sid / "exact.npz")
            for method in ("threshold_155", "erode_3x3"):
                other = load_branches(a / "arrays" / pid / sid / f"{method}.npz")
                good, _ = match(original, other)
                matches += [dict(meta, method=method, **r) for r in good]
            old = base / "exp06_curvature/arrays" / f"{sid}.npz"
            old.parent.mkdir(parents=True, exist_ok=True)
            curves, offsets = branches["exact"]["curves_1.5"], branches["exact"]["offsets"][0]
            export = {}
            for bid in range(len(offsets)):
                lo, hi, step, _ = offsets[bid]
                section = curves[int(lo):int(hi)]
                export[f"branch{bid}_kappa"] = section[:, 8]
                export[f"branch{bid}_valid"] = section[:, 9].astype(bool)
                export[f"branch{bid}_step"] = step
            np.savez(old, **export)
    (a / "tables").mkdir(parents=True)
    pd.DataFrame(segments).to_csv(a / "tables/segments.csv", index=False)
    pd.DataFrame(variants).to_csv(a / "tables/variants.csv", index=False)
    pd.DataFrame(matches, columns=COLUMNS).to_csv(a / "tables/matches.csv", index=False)
    (base / "exp06_curvature").mkdir(parents=True, exist_ok=True)
    (base / "exp06_curvature/noise_floor.json").write_text('{"1.5": {"deadband": 0.025}}')
    shutil.copyfile(CONFIG, root / "config.json")
    (root / "inputs").mkdir()
    pd.DataFrame([dict(sample_id=s["sample_id"], page_id=s["page_id"], label=s["label"],
                       character_type="han", split="train", bounding_box="[0, 0, 64, 64]")
                  for s in variants if s["method"] == "exact"]).to_csv(root / "inputs/train_ids.csv", index=False)
    (root / "checks").mkdir()
    (root / "checks/init.json").write_text('{"passed": true}')
    (root / "source.json").write_text(json.dumps(dict(base=str(base))), encoding="utf8")
    return a


class PipelineTest(unittest.TestCase):
    def test_pilot_and_full_run(self):
        with TemporaryDirectory() as tmp:
            root, base = Path(tmp) / "run", Path(tmp) / "base"
            root.mkdir()
            base.mkdir()
            synthetic_stage(root, base)
            checks = exp15.run(root, base, pilot=True)
            out = root / "tmp/exp15_fpca/pilot"
            self.assertEqual(checks["status"], "passed")
            self.assertTrue(checks["analytic"]["passed"])
            self.assertFalse((out / "done.json").exists())
            for name in ("settings.json", "checks.json", "report.md",
                         "tables/functions.csv", "tables/alignment.csv", "tables/scores.csv",
                         "tables/reconstruction.csv", "tables/axis_stability.csv", "tables/coverage.csv",
                         "tables/exceptions.csv", "tables/failed.csv", "tables/paired_changes.csv",
                         "tables/measurement.csv", "checks/recompute.csv", "checks/recompute_folds.csv",
                         "arrays/bootstrap_modes.npz", "figures/mean_modes.png", "figures/mean_modes.json",
                         "figures/curve_replay.png", "figures/error_by_rank.png", "figures/unstable_modes.png"):
                self.assertTrue((out / name).is_file(), name)
            for pid in ("MESO_001", "MESO_002", "MESO_003"):
                self.assertTrue((out / f"arrays/{pid}.npz").is_file())
                self.assertTrue((out / f"models/{pid}/basis.npz").is_file())
                settings = load(out / f"models/{pid}/settings.json")
                self.assertNotIn(pid, settings["train_pages"])
            self.assertTrue((out / "models/full_train/basis.npz").is_file())
            functions = pd.read_csv(out / "tables/functions.csv")
            self.assertEqual(set(functions.closed), {0, 1})
            self.assertEqual(checks["recompute"]["n"], 6)
            self.assertEqual(checks["recompute_folds"]["status"], "pass")
            loops = pd.read_csv(out / "tables/reconstruction.csv").query("closed == 1")
            self.assertLess(loops.closure_gap.median(), .05)
            held = pd.read_csv(out / "tables/held_summary.csv")
            self.assertTrue((held.lower_bound_positive | ~held.lower_bound_positive).all())
            exp15.run(root, base, pilot=True)  # checkpoints make a second pilot a no-op
            shutil.copytree(root / "tmp/a_reliability/pilot", root / "a_reliability")
            checks = exp15.run(root, base, pilot=False)
            full = root / "exp15_fpca"
            self.assertEqual(checks["status"], "passed")
            done = load(full / "done.json")
            self.assertEqual(done["status"], "passed")
            self.assertEqual(done["native_visual_review"], "pending")
            self.assertTrue(all((root / o["path"]).is_file() and digest(root / o["path"]) == o["sha256"]
                                for o in done["outputs"]))
            self.assertFalse((root / "tmp/exp15_fpca/pilot/done.json").exists())
            exp15.record_visual_review(root, [dict(figure="mean_modes.png", key="open_128", sample_id="",
                                                   issue="synthetic", disposition="retain")],
                                       "synthetic review of all four figures", pilot=False)
            done = load(full / "done.json")
            self.assertEqual(done["native_visual_review"], "synthetic review of all four figures")
            self.assertTrue((root / "checks/exp15_fpca/visual_review.csv").is_file())
            self.assertIn("原生视觉复核", (full / "report.md").read_text(encoding="utf8"))

    def test_inputs_and_orientation_helpers(self):
        self.assertEqual(len(exp15.recompute_ids(pd.DataFrame(dict(
            sample_id=[f"s{i}" for i in range(30)], page_id=[f"MESO_{1 + i % 17:03d}" for i in range(30)],
            character_type=["han"]*15 + ["digit"]*15, size_bin=[i % 3 for i in range(30)],
            eligible=[1]*20 + [0]*10)))), 16)
        random = np.random.default_rng(59)
        k = random.normal(size=(3, 16))
        a = exp15.orient(k, [0, 1, 0], [0, 0, 3], True)
        np.testing.assert_array_equal(a[0], k[0])
        np.testing.assert_array_equal(a[1], fm.reversed_k(k[1], True))
        np.testing.assert_array_equal(a[2], np.roll(k[2], 3))
        pts = random.normal(size=(2, 8)) + 1j*random.normal(size=(2, 8))
        b = exp15.orient_complex(pts, [1, 0], [2, 0], True, True)
        expected = np.roll(-pts[0, ::-1], 1)[(np.arange(8) - 2) % 8]
        np.testing.assert_array_equal(b[0], expected)
        np.testing.assert_array_equal(b[1], pts[1])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "inputs").mkdir()
            pd.DataFrame([dict(sample_id="MESO_001_0000", page_id="MESO_001")]).to_csv(
                root / "inputs/train_ids.csv", index=False)
            a = root / "a_reliability/tables"
            a.mkdir(parents=True)
            pd.DataFrame([dict(sample_id="MESO_007_0000", page_id="MESO_007", method="exact", scale="1.5",
                               eligible=1)]).to_csv(a / "segments.csv", index=False)
            with self.assertRaisesRegex(ValueError, "training"):
                exp15.stage_inputs(root, root / "a_reliability")
            pd.DataFrame([dict(sample_id="MESO_001_0000", page_id="MESO_001", method="exact", scale="1.5",
                               eligible=1)]).to_csv(a / "segments.csv", index=False)
            pd.DataFrame([dict(sample_id="MESO_001_0000", page_id="MESO_001", method="exact", valid=1,
                               array_path="arrays/x.npz", label="a", size_bin=0),
                          dict(sample_id="MESO_001_0000", page_id="MESO_001", method="erode_3x3", valid=1,
                               array_path="arrays/y.npz", label="a", size_bin=0)]).to_csv(
                a / "variants.csv", index=False)
            pd.DataFrame([dict(sample_id="MESO_001_0000", method="erode_3x3", reason="", branch_id=0,
                               variant_branch_id=0, reverse=0, phase=0.)]).to_csv(a / "matches.csv", index=False)
            seg, matches = exp15.stage_inputs(root, root / "a_reliability")
            self.assertEqual(matches["MESO_001_0000"]["erode_3x3"], ("arrays/y.npz", [(0, 0, 0, 0.)]))
