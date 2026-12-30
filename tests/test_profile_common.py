import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.profile_common import EXPECTED_CHECKPOINT, digest, read, table, read_table, write_json


class ProfileCommonTests(unittest.TestCase):
    def test_release_checkpoint_is_exact(self):
        root = Path(__file__).resolve().parents[1] / "data/meso_v2h"
        self.assertEqual(digest(root / "checkpoint.json"), EXPECTED_CHECKPOINT)

    def test_csv_round_trip_and_missing_values(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.csv"
            table(path, [{"sample_id": "a", "value": None}, {"sample_id": "b", "value": 2}])
            rows = read_table(path)
            self.assertEqual([r["sample_id"] for r in rows], ["a", "b"])
            self.assertEqual(rows[0]["value"], "")
            with self.assertRaises(FileExistsError):
                table(path, [{"sample_id": "a"}])

    def test_json_rejects_nonfinite_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "value.json"
            with self.assertRaises(ValueError):
                write_json(path, {"value": float(np.nan)})


if __name__ == "__main__":
    unittest.main()
