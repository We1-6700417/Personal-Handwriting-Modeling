import tempfile
import unittest
from pathlib import Path

from src.profile_common import read_table
from src.verify_fusion import save


def row(**changes):
    value = {"file": "model", "samples": 2, "held": 1,
             "max_error": 0.0, "result": "passed"}
    value.update(changes)
    return value


class VerifyFusionAuditTests(unittest.TestCase):
    def test_original_is_preserved_and_latest_is_updated(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recompute.csv"
            save(path, [row()])
            save(path, [row(max_error=1e-15)])
            self.assertEqual(float(read_table(path)[0]["max_error"]), 0.0)
            latest = path.with_name("recompute_latest.csv")
            self.assertEqual(float(read_table(latest)[0]["max_error"]), 1e-15)

    def test_metadata_must_match_exactly(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recompute.csv"
            save(path, [row()])
            with self.assertRaises(AssertionError):
                save(path, [row(samples=3)])

    def test_numeric_drift_beyond_comparison_tolerance_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "recompute.csv"
            save(path, [row()])
            with self.assertRaises(AssertionError):
                save(path, [row(max_error=2e-12)])


if __name__ == "__main__":
    unittest.main()
