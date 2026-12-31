import unittest

import numpy as np

from src.m5.spectrum import fit_window, increments, paired_energy, spectral_metrics


class Spectrum(unittest.TestCase):
    def test_paired_energy_parseval_and_shift(self):
        c = np.zeros(64, complex)
        c[3] = 2
        c[-3] = 1
        c[8] = .5
        p = paired_energy(c)
        self.assertAlmostEqual(p.sum(), 1.)
        self.assertAlmostEqual(p[2], 5/5.25)
        shifted = paired_energy(np.fft.fft(np.roll(np.fft.ifft(c), 10)))
        np.testing.assert_allclose(p, shifted, atol=1e-12)
        self.assertAlmostEqual(spectral_metrics(p)["low_1_4"], 5/5.25)

    def test_power_law(self):
        orders = np.arange(2, 33)
        energy = 100*orders**-2.5
        fit = fit_window(orders, energy)
        self.assertAlmostEqual(fit["beta"], 2.5)
        self.assertGreater(fit["beta_r2"], .999)
        self.assertTrue(fit["power_supported"])

    def test_increments(self):
        t = np.arange(128)*2*np.pi/128
        points = np.column_stack([np.cos(t), np.sin(t)])
        rows = increments(points, [.125])
        self.assertAlmostEqual(rows[0]["S2"], abs(np.exp(2j*np.pi/8)-1)**2, places=6)


if __name__ == "__main__":
    unittest.main()
