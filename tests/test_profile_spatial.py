import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.profile_common import read_table, table, write_json
from src.profile_spatial import (
    _ring_summaries, _select_examples, flatten_topology, pack_layout,
    run05, run11, validate_flattened,
)
from src.profile_topology import analyze_layout, build_topology


def square_ring(size=11):
    mask = np.zeros((size, size), bool)
    mask[0, :] = True
    mask[-1, :] = True
    mask[:, 0] = True
    mask[:, -1] = True
    return mask


def horizontal_line(length=17):
    mask = np.zeros((9, length), bool)
    mask[4, :] = True
    return mask


class SpatialTopologyTests(unittest.TestCase):
    def test_line_tables_and_array_foreign_keys(self):
        flattened = flatten_topology(build_topology(horizontal_line()))
        validate_flattened(flattened)
        self.assertEqual(len(flattened["nodes"]), 2)
        self.assertEqual(len(flattened["edges"]), 1)
        self.assertEqual(flattened["metrics"]["raw_cycle_rank"], 0)
        self.assertEqual(flattened["metrics"]["effective_endpoints"], 2)
        self.assertEqual(flattened["arrays"]["nodes"].shape, (2, 8))
        self.assertEqual(flattened["arrays"]["edges"].shape, (1, 6))
        for edge in flattened["edges"]:
            path = flattened["arrays"][edge["path_array_key"]]
            self.assertEqual(path.shape[1], 2)
            self.assertGreater(len(path), 1)

    def test_pure_cycle_preserves_virtual_node_and_closed_path(self):
        flattened = flatten_topology(build_topology(square_ring()))
        validate_flattened(flattened)
        self.assertEqual(flattened["metrics"]["raw_cycle_rank"], 1)
        self.assertEqual(flattened["metrics"]["cycle_virtual_nodes"], 1)
        self.assertTrue(flattened["branches"][0]["closed"])
        self.assertTrue(any(node["virtual"] for node in flattened["nodes"]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.npz"
            np.savez_compressed(path, **flattened["arrays"])
            with np.load(path, allow_pickle=False) as loaded:
                branch_key = flattened["edges"][0]["path_array_key"]
                np.testing.assert_array_equal(loaded[branch_key],
                                              flattened["arrays"][branch_key])
                self.assertEqual(loaded["skeleton"].dtype, np.dtype(bool))

    def test_pruning_retains_raw_graph_and_marks_effective_exclusion(self):
        mask = horizontal_line(21)
        mask[2:5, 10] = True
        flattened = flatten_topology(build_topology(mask, prune=True, prune_factor=2.0))
        validate_flattened(flattened)
        self.assertGreater(flattened["metrics"]["pruned_edge_count"], 0)
        self.assertEqual(flattened["metrics"]["raw_edge_count"], 3)
        self.assertLess(flattened["metrics"]["effective_edge_count"], 3)
        self.assertTrue(all(row["included_raw"] for row in flattened["pruning"]))
        self.assertTrue(any(not row["included_effective"] for row in flattened["pruning"]))
        self.assertEqual(len(flattened["branches"]), 3)

    def test_invalid_edge_cannot_validate(self):
        flattened = flatten_topology(build_topology(horizontal_line()))
        flattened["edges"][0]["target"] = 99
        with self.assertRaises(ValueError):
            validate_flattened(flattened)

    def test_fourier_ring_split_is_checked(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "exp03_fourier/tables").mkdir(parents=True)
            table(run / "exp03_fourier/tables/rings.csv", [
                {"sample_id": "MESO_007_A", "split": "test", "kind": "outer"}
            ])
            with self.assertRaises(ValueError):
                _ring_summaries(run)


class SpatialLayoutTests(unittest.TestCase):
    def test_projection_and_density_packing_preserves_keys_and_mass(self):
        masks = [np.ones((2, 3), bool), square_ring()]
        records = []
        for index, mask in enumerate(masks):
            records.append({"sample_id": f"S{index}", "layout": analyze_layout(mask)})
        records.append({"sample_id": "FAILED", "layout": None})
        projections, density = pack_layout(records)
        self.assertEqual(projections["projection_x"].shape, (3, 32))
        self.assertEqual(projections["projection_y"].shape, (3, 32))
        self.assertEqual(density["grid_mass"].shape, (3, 3, 3))
        np.testing.assert_array_equal(projections["valid"], [True, True, False])
        np.testing.assert_array_equal(density["hole_valid"], [False, True, False])
        for index in range(2):
            self.assertAlmostEqual(projections["projection_x"][index].sum(), 1.0)
            self.assertAlmostEqual(projections["projection_y"][index].sum(), 1.0)
            self.assertAlmostEqual(density["grid_mass"][index].sum(), 1.0)
        self.assertTrue(np.isnan(projections["projection_x"][2]).all())
        self.assertTrue((density["component_sample_index"][:density["component_count"][0].astype(int)] == 0).all())

    def test_example_selection_is_deterministic_and_keeps_special_cases(self):
        rows = []
        for index in range(80):
            rows.append({
                "sample_id": f"S{index:03d}", "page_id": f"P{index % 4}",
                "character_type": ["han", "digit"][index % 2],
                "special": index in (0, 1),
            })
        first = _select_examples(rows, 20, special=lambda row: row["special"])
        second = _select_examples(rows, 20, special=lambda row: row["special"])
        self.assertEqual([row["sample_id"] for row in first],
                         [row["sample_id"] for row in second])
        self.assertEqual(len(first), 20)
        self.assertTrue({row["sample_id"] for row in first if row["special"]} == {"S000", "S001"})

    def test_missing_dependency_stops_before_output(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                run05(Path(folder))
            with self.assertRaises(ValueError):
                run11(Path(folder))

    def test_synthetic_run_writes_closed_outputs(self):
        records = [
            ("S1", "P1", "A", "han", horizontal_line()),
            ("S2", "P2", "0", "digit", square_ring()),
        ]
        metadata = [
            {"sample_id": sid, "page_id": page, "character_label": label,
             "character_type": kind, "split": "train"}
            for sid, page, label, kind, mask in records
        ]
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            write_json(run / "config.json", {"seed": 59})
            write_json(run / "progress.json", {
                "last_passed": "A", "failed": [], "completed": [],
                "resume_command": "synthetic test",
            })
            (run / "inputs").mkdir()
            table(run / "inputs/train_ids.csv", metadata)
            (run / "exp01_qc/tables").mkdir(parents=True)
            write_json(run / "exp01_qc/done.json", {"status": "passed"})
            table(run / "exp01_qc/tables/samples.csv", metadata)
            def masks(_run):
                return iter([(dict(meta), mask.copy())
                             for meta, (_, _, _, _, mask) in zip(metadata, records)])
            with patch("src.profile_spatial.iter_training", side_effect=masks):
                run05(run)
                run11(run)
            self.assertTrue((run / "exp05_topology/done.json").is_file())
            self.assertTrue((run / "exp11_layout/done.json").is_file())
            self.assertEqual(
                len(list((run / "exp05_topology/arrays").glob("*.npz"))), 2,
                (run / "exp05_topology/tables/failed.csv").read_text(encoding="utf-8"),
            )
            branches = read_table(run / "exp05_topology/tables/branches.csv")
            self.assertTrue(all(row["array_path"] and row["points_key"] for row in branches))
            with np.load(run / branches[0]["array_path"]) as arrays:
                self.assertIn(branches[0]["points_key"], arrays.files)
                self.assertIn("junction_mask", arrays.files)
                self.assertEqual(arrays["junction_mask"].shape, arrays["skeleton"].shape)
            with np.load(run / "exp11_layout/arrays/projections.npz") as projections:
                self.assertEqual(projections["valid"].sum(), 2)
            with np.load(run / "exp11_layout/arrays/density.npz") as density:
                self.assertEqual(density["valid"].sum(), 2)
            for name in ("exp05_topology", "exp11_layout"):
                self.assertTrue((run / name / "figures").is_dir())
                self.assertTrue((run / name / "report.md").is_file())


if __name__ == "__main__":
    unittest.main()
