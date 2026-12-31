import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.m5.turns import detect, transition, _features, _window


class Turns(unittest.TestCase):
    def test_line_no_event_and_circle(self):
        line = np.zeros(128)
        self.assertEqual(detect(line, 1., 4., .01)[0], [])
        kappa = np.zeros(128)
        kappa[50:70] = .1
        events, _ = detect(kappa, 1., 4., .01)
        self.assertGreaterEqual(len(events), 1)
        self.assertGreater(events[0]["delta"], 1.)
        self.assertGreater(events[0]["coherence"], .99)

    def test_reverse_changes_sign(self):
        kappa = np.r_[np.zeros(30), np.linspace(0, .05, 20), np.zeros(30)]
        events, _ = detect(kappa, 1., 4., .01, threshold=20)
        reverse, _ = detect(-kappa, 1., 4., .01, threshold=20)
        self.assertEqual(len(events), len(reverse))
        for a, b in zip(events, reverse):
            self.assertAlmostEqual(a["delta"], -b["delta"])
            self.assertAlmostEqual(a["absolute"], b["absolute"])

    def test_transition_circle(self):
        theta = np.linspace(0, 2*np.pi, 128, endpoint=False)
        points = np.column_stack([20*np.cos(theta), 20*np.sin(theta)])
        info = transition(np.full(128, 1/20.), points, 1., 4., True)
        self.assertAlmostEqual(info["b"], 102.4, delta=.2)
        self.assertAlmostEqual(info["radius"], 20., delta=.5)
        supplied = transition(np.full(128, 1/20.), points, 1., 4., True,
                              s=np.arange(128, dtype=float))
        self.assertAlmostEqual(supplied["delta_b"], info["delta_b"], places=12)


    def test_fractional_windows_reverse_radius(self):
        from src.m5.turns import _features
        n, step = 81, .83
        s = np.arange(n)*step
        k = np.zeros(n)
        k[30:51] = .1
        k[40] += 1e-8
        pts = np.column_stack([10*np.cos(s/10),10*np.sin(s/10)])
        def turn(kappa, xy):
            branch = dict(kappa=kappa, points=xy, step=step, closed=False,
                          width=np.full(n,4.5), width_valid=np.ones(n,bool),
                          raw_s=s, raw_length=s[-1])
            return _features(branch,np.arange(n),.01)[0][0]
        a,b = turn(k,pts), turn(-k[::-1],pts[::-1])
        self.assertAlmostEqual(a["delta"],1.35,delta=.01)
        self.assertAlmostEqual(a["radius"],10,delta=.001)
        self.assertAlmostEqual(a["delta"],-b["delta"])
        self.assertAlmostEqual(a["radius"],b["radius"])
        self.assertAlmostEqual(a["asymmetry"],0.)

    def test_reject_before_overlap(self):
        k = np.zeros(100)
        k[10], k[18], k[45], k[46], k[80], k[99] = .7,.9,1.,-1.,.4,.8
        keep, lose = detect(k,1.,4.,.01)
        self.assertEqual([e["peak"] for e in keep],[18])
        self.assertEqual({e["reason"] for e in lose},
                         {"overlap","opposite_turn","below_angle","short_endpoint"})
        self.assertIn(80, [e["peak"] for e in detect(k,1.,4.,.01,20)[0]])

    def test_cycle_wrap_and_noise(self):
        k = np.zeros(50)
        k[0], k[-1] = .5, .3
        keep, _ = detect(k,1.,3.,.01,closed=True)
        self.assertEqual(len(keep),1)
        self.assertAlmostEqual(keep[0]["delta"],.8)
        self.assertFalse(detect(k,1.,3.,.01)[0])
        info = transition(np.full(41,.01), np.column_stack([np.arange(41),np.zeros(41)]),
                          1.,4.,deadband=.02)
        self.assertTrue(np.isnan(info["radius"]))
        self.assertTrue(np.isnan(info["radius_q95"]))
        self.assertLess(info["tangent_angle"],1e-9)

    def test_pairing_uses_raw_distance_sign_and_cycle(self):
        from src.m5.turns import _assign
        def event(s, sign=1):
            return dict(raw_s=s, width=4, delta=sign)
        a = [event(1),event(11),event(14)]
        b = [event(99),event(11,-1),event(12)]
        self.assertEqual(_assign(a,b,100,True),{0:(0,2.),1:(2,1.)})
        self.assertEqual(_assign(a,b,100,False),{1:(2,1.)})

    def test_invalid_gap_excludes_match(self):
        from src.m5.turns import _compare
        a = dict(closed=False, valid=np.ones(80,bool), raw_s=np.arange(80),raw_length=79,step=1.)
        b = dict(a, runs=[True], valid=np.arange(80)!=40)
        e = dict(event_id="turn", sample_id="a", branch_id=2, segment_id="seg",
                 support=np.arange(34,47), peak_u=40/79)
        rows, pairs = _compare(a,b,[e],"2.5",{})
        self.assertFalse(pairs)
        self.assertEqual(rows[0]["reason"],"outside_common")

    def test_simulation_retains_misses_and_line_controls(self):
        from src.m5.turns import _simulation_table
        floor = {s:{"deadband":.025} for s in ("1.5","1.0","2.5","relative_6")}
        sim = _simulation_table(floor)
        self.assertEqual(len(sim),124)
        self.assertFalse(sim[sim.simulation=="line"].events.any())
        self.assertGreater(sim[sim.simulation=="corner"].missed.sum(),0)
        self.assertTrue(sim[sim.simulation=="arc"].radius_error.notna().any())
        detected = sim[(sim.detected==1) & sim.expected_turn.notna()]
        self.assertTrue(np.isclose(detected.angle_error,
                                   detected.detected_turn-detected.expected_turn).all())
        self.assertTrue(sim.loc[sim.missed==1, "angle_error"].isna().all())
        self.assertGreater(sim.peak_swallowed.sum(), 0)
        self.assertTrue(((sim.scale=="relative_width") & sim.peak_swallowed.eq(1)).any())
        self.assertTrue(((sim.simulation=="narrow_v") &
                         (sim.scale=="relative_width") & sim.peak_swallowed.eq(1)).any())

    def test_analytic_arc_quantiles_and_reverse(self):
        n, radius, total = 4001, 13., 13*np.pi
        step = total/(n-1)
        s = np.arange(n)*step
        points = radius*np.column_stack([np.cos(s/radius), np.sin(s/radius)])
        kappa = np.full(n, 1/radius)
        info = transition(kappa, points, step, 4., s=s)
        for key, fraction in (("s10", .1), ("s50", .5), ("s90", .9)):
            self.assertAlmostEqual(info[key], fraction*total, places=11)
        self.assertAlmostEqual(info["b"], .8*total, places=11)
        self.assertAlmostEqual(info["delta_b"], .8*np.pi, delta=1e-11)
        self.assertAlmostEqual(info["radius"], radius, places=10)
        self.assertAlmostEqual(info["radius_q95"], radius/4, places=12)
        self.assertAlmostEqual(info["asymmetry"], 0., places=12)
        reverse = transition(-kappa[::-1], points[::-1], step, 4., s=s)
        self.assertAlmostEqual(reverse["delta_b"], -info["delta_b"], delta=1e-11)
        self.assertAlmostEqual(reverse["radius"], info["radius"], places=10)
        self.assertAlmostEqual(reverse["b"], info["b"], places=11)
        self.assertAlmostEqual(reverse["s10"], total-info["s90"], places=11)

    def test_peak_window_matches_fractional_trapezoid(self):
        x = np.arange(101)
        kappa = np.exp(-.5*((x-50)/2)**2)
        events, _ = detect(kappa, 1., 4., .001)
        self.assertEqual(len(events), 1)
        event = events[0]
        u = np.arange(44., 56.01, .01)
        values = np.interp(u, x, kappa)
        self.assertEqual((event["lo"], event["hi"]), (44., 56.))
        self.assertAlmostEqual(event["delta"], np.trapezoid(values, u), places=12)
        self.assertAlmostEqual(event["absolute"], event["delta"], places=12)
        self.assertAlmostEqual(event["coherence"], 1., places=12)
        np.testing.assert_array_equal(_window(7, 3, 10, False), np.arange(4., 10.))

    def test_compare_requires_different_sigma_same_sign_and_width(self):
        from src.m5.turns import _compare
        n = 80
        s = np.arange(n, dtype=float)
        kappa = np.zeros(n)
        kappa[37:44] = .1
        def branch(sigma, k=kappa, raw_s=s):
            return dict(kappa=k, points=np.column_stack([s, np.zeros(n)]), xy=np.zeros((n, 2)),
                        step=1., closed=False, width=np.full(n, 4.), width_valid=np.ones(n, bool),
                        raw_s=raw_s, raw_length=79., valid=np.ones(n, bool), s=s,
                        sigma_samples=sigma, runs=[True])
        original = branch(1.5)
        def event():
            found, _ = _features(original, np.arange(n), .01)
            found[0].update(event_id="turn", sample_id="a", branch_id=2, segment_id="seg",
                            support=np.arange(34, 47), stable=0)
            return found[0]
        matched = event()
        rows, pairs = _compare(original, branch(2.5), [matched], "2.5", {"2.5":{"deadband":.01}})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(rows[0]["matched"], 1)
        self.assertEqual(matched["stable"], 1)
        same = event()
        _, pairs = _compare(original, branch(1.5), [same], "2.5", {"2.5":{"deadband":.01}})
        self.assertEqual(len(pairs), 1)
        self.assertEqual(same["stable"], 0)
        opposite, _ = _compare(original, branch(2.5, -kappa), [event()], "2.5",
                               {"2.5":{"deadband":.01}})
        self.assertEqual(opposite[0]["reason"], "opposite")
        shifted = np.zeros(n)
        shifted[43:50] = .1
        far, pairs = _compare(original, branch(2.5, shifted), [event()], "2.5",
                              {"2.5":{"deadband":.01}})
        self.assertFalse(pairs)
        self.assertEqual(far[0]["reason"], "far_or_taken")

    def test_reversed_indices_flip_signed_curvature(self):
        n = 80
        s = np.arange(n, dtype=float)
        kappa = np.zeros(n)
        kappa[37:44] = .1
        branch = dict(kappa=kappa, points=np.column_stack([s, np.zeros(n)]),
                      step=1., closed=False, width=np.full(n, 4.), width_valid=np.ones(n, bool),
                      raw_s=s, raw_length=79., s=s)
        forward, _ = _features(branch, np.arange(n), .01)
        reverse, _ = _features(branch, np.arange(n)[::-1], .01)
        self.assertEqual(len(forward), len(reverse))
        for key in ("radius", "b", "asymmetry", "delta_abs", *(
                "position_gap", "tangent_angle", "curvature_gap")):
            np.testing.assert_allclose(reverse[0][key], forward[0][key], rtol=1e-12, atol=1e-12,
                                       equal_nan=True)
        self.assertAlmostEqual(reverse[0]["delta"], -forward[0]["delta"])

    def test_threshold_reverse_matching_restores_original_orientation(self):
        from src.m5.turns import _threshold_pairs
        n = 80
        s = np.arange(n, dtype=float)
        kappa = np.zeros(n)
        kappa[37:44] = .1
        points = np.column_stack([s, np.zeros(n)])
        original = dict(kappa=kappa, points=points, xy=points, step=1., closed=False,
                        width=np.full(n, 4.), width_valid=np.ones(n, bool), raw_s=s,
                        raw_length=79., valid=np.ones(n, bool), s=s, sigma_samples=1.5)
        reversed_path = dict(original, points=points[::-1], xy=points[::-1],
                             kappa=-kappa[::-1], raw_s=79-s[::-1])
        event, _ = _features(original, np.arange(n), .01)
        event[0].update(stable=1, support=np.arange(34, 47))
        link = SimpleNamespace(branch_id=0, variant_branch_id=0, reverse=1, phase=0.)
        pairs = _threshold_pairs({0:original}, {0:event[0:1]}, {0:reversed_path}, [link],
                                 {"1.5":{"deadband":.01}})
        self.assertEqual(len(pairs), 1)
        self.assertAlmostEqual(pairs[0][0]["delta"], pairs[0][1]["delta"])
        self.assertGreater(pairs[0][1]["delta"], 0.)

    def test_scale_label_does_not_print_nan(self):
        from src.m5.turns import _scale_label
        self.assertEqual(_scale_label("relative_width", np.nan), "relative_width")
        self.assertEqual(_scale_label("relative_width", "nan"), "relative_width")
        self.assertEqual(_scale_label("2.5", 2.5), "2.5 σ=2.5")

    def test_strong_failures_include_relative_scale(self):
        from src.m5.turns import _strong_failures
        rows = [dict(event_id="a", scale="2.5", sigma=2.5, matched=0, common=1,
                     peak_lost=1, reason="no_peak"),
                dict(event_id="a", scale="relative_width", sigma=7.5, matched=0, common=1,
                     peak_lost=1, reason="no_accepted_peak"),
                dict(event_id="b", scale="2.5", sigma=2.5, matched=0, common=1,
                     peak_lost=1, reason="no_peak"),
                dict(event_id="b", scale="relative_width", sigma=np.nan, matched=0, common=0,
                     peak_lost=0, reason="outside_common"),
                dict(event_id="c", scale="1.5", sigma=1.5, matched=0, common=1,
                     peak_lost=1, reason="no_peak")]
        chosen = _strong_failures(pd.DataFrame(rows))
        self.assertEqual(len(chosen), 2)
        self.assertEqual(chosen.set_index("event_id").loc["a", "scale"], "relative_width")
        self.assertEqual(chosen.set_index("event_id").loc["b", "scale"], "2.5")
        self.assertEqual(chosen.peak_lost.sum(), 2)

    def test_recompute_includes_samples_without_events(self):
        from src.m5.turns import _recompute
        n = 81
        s = np.arange(n, dtype=float)
        points = np.column_stack([s, np.zeros(n)])
        branch = dict(kappa=np.zeros(n), points=points, step=1., width=np.full(n, 4.),
                      width_valid=np.ones(n, bool),
                      runs=[dict(eligible=True, indices=np.arange(n), closed=False,
                                 segment_id="line:0:1.5:0")])
        variants = pd.DataFrame([dict(sample_id="MESO_001_line", page_id="MESO_001",
                                      label="line", character_type="test", size_bin="mid",
                                      method="exact")])
        cfg = dict(degrees=[30, 20, 40], widths=[1.5, 1, 2])
        with tempfile.TemporaryDirectory() as tmp, patch(
                "src.m5.turns._load", return_value=({"1.5":{0:branch}}, np.zeros((1, 1), bool))):
            checks = Path(tmp)/"checks"
            empty = pd.DataFrame(columns=["sample_id", "segment_id", "threshold", "width_factor", "peak"])
            _recompute(empty, Path(tmp), variants, {"1.5":{"deadband":.01}}, checks, cfg)
            check = pd.read_csv(checks/"recompute.csv")
            self.assertEqual(len(check), 1)
            self.assertEqual(check.loc[0, "events"], 0)
            self.assertTrue(check.loc[0, "passed"])

    def test_recompute_covers_all_settings_and_radius(self):
        from src.m5.turns import _recompute
        n = 81
        s = np.arange(n, dtype=float)
        kappa = np.zeros(n)
        kappa[37:44] = .1
        points = np.column_stack([s, np.zeros(n)])
        branch = dict(kappa=kappa, points=points, xy=points, step=1., closed=False,
                      width=np.full(n, 4.), width_valid=np.ones(n, bool), raw_s=s,
                      raw_length=80., s=s, sigma_samples=1.5,
                      runs=[dict(eligible=True, indices=np.arange(n), closed=False,
                                 segment_id="sim:0:1.5:0")])
        cfg = dict(degrees=[30, 20, 40], widths=[1.5, 1, 2])
        rows = []
        for degree in cfg["degrees"]:
            for factor in cfg["widths"]:
                found, _ = _features(branch, np.arange(n), .01, (degree, factor))
                for event in found:
                    rows.append(dict(event, sample_id="MESO_001_sim", page_id="MESO_001",
                                     character_type="test", size_bin="mid",
                                     segment_id="sim:0:1.5:0", threshold=degree,
                                     width_factor=factor))
        events = pd.DataFrame(rows)
        variants = pd.DataFrame([dict(sample_id="MESO_001_sim", page_id="MESO_001",
                                      label="turn", character_type="test", size_bin="mid",
                                      method="exact")])
        noise = {"1.5":{"deadband":.01}}
        with tempfile.TemporaryDirectory() as tmp, patch(
                "src.m5.turns._load", return_value=({"1.5":{0:branch}}, np.zeros((1, 1), bool))):
            checks = Path(tmp)/"checks"
            error = _recompute(events, Path(tmp), variants, noise, checks, cfg)
            self.assertLessEqual(error, 1e-12)
            check = pd.read_csv(checks/"recompute.csv")
            self.assertEqual(len(check), 1)
            self.assertTrue(check.passed.all())
            corrupted = events.copy()
            corrupted.loc[corrupted.radius.notna(), "radius"] += .1
            with self.assertRaisesRegex(ValueError, "event recomputation"):
                _recompute(corrupted, Path(tmp), variants, noise, checks, cfg)


if __name__ == "__main__":
    unittest.main()
