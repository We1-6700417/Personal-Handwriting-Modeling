import unittest

import numpy as np

from src.m5.turns import detect, transition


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


if __name__ == "__main__":
    unittest.main()
