import unittest

import numpy as np

from src.profile_topology import (
    _aggregate_nodes,
    analyze_layout,
    build_pixel_graph,
    build_topology,
)


def horizontal_line(length=17):
    mask = np.zeros((9, length), dtype=bool)
    mask[4, :] = True
    return mask


def square_ring(size=11, thickness=1):
    mask = np.zeros((size, size), dtype=bool)
    mask[:thickness, :] = True
    mask[-thickness:, :] = True
    mask[:, :thickness] = True
    mask[:, -thickness:] = True
    return mask


class TopologyTests(unittest.TestCase):
    def test_line_and_edge_lengths(self):
        mask = horizontal_line()
        original = mask.copy()
        result = build_topology(mask)
        self.assertEqual(result["raw_edge_count"], 1)
        self.assertEqual(result["raw_graph_component_count"], 1)
        self.assertEqual(result["raw_cycle_rank"], 0)
        self.assertEqual(result["effective_endpoints"], 2)
        self.assertAlmostEqual(result["edges"][0]["length_px"], 16.0)
        self.assertEqual(result["euler"], 1)
        self.assertTrue(result["euler_consistent"])
        np.testing.assert_array_equal(mask, original)

    def test_t_and_cross_have_junction_nodes(self):
        tee = horizontal_line(15)
        tee[4:9, 7] = True
        result = build_topology(tee)
        self.assertEqual(result["effective_endpoints"], 3)
        self.assertEqual(result["junction_nodes"], 1)
        self.assertEqual(result["raw_edge_count"], 3)
        self.assertEqual(result["euler"], 1)

        cross = horizontal_line(15)
        cross[:15, 7] = True
        cross_result = build_topology(cross)
        self.assertEqual(cross_result["effective_endpoints"], 4)
        self.assertEqual(cross_result["junction_nodes"], 1)
        self.assertEqual(cross_result["raw_edge_count"], 4)
        self.assertEqual(cross_result["raw_cycle_rank"], 0)

    def test_diagonal_edges_use_euclidean_length(self):
        mask = np.zeros((7, 7), dtype=bool)
        np.fill_diagonal(mask, True)
        result = build_topology(mask)
        self.assertEqual(result["raw_edge_count"], 1)
        self.assertAlmostEqual(result["edges"][0]["length_px"], 6 * np.sqrt(2))

    def test_single_and_double_cycles_keep_virtual_nodes(self):
        single = build_topology(square_ring())
        self.assertEqual(single["foreground_components"], 1)
        self.assertEqual(single["holes"], 1)
        self.assertEqual(single["euler"], 0)
        self.assertEqual(single["raw_cycle_rank"], 1)
        self.assertEqual(single["cycle_virtual_nodes"], 1)
        self.assertEqual(single["effective_endpoints"], 0)
        self.assertEqual(single["raw_edge_count"], single["node_count"])
        self.assertTrue(any(
            node["virtual_reason"] == "pure_cycle_anchor"
            for node in single["nodes"]
        ))

        double = np.zeros((11, 25), dtype=bool)
        double[:11, :11] = square_ring()
        double[:11, 14:25] = square_ring()
        double_result = build_topology(double)
        self.assertEqual(double_result["foreground_components"], 2)
        self.assertEqual(double_result["holes"], 2)
        self.assertEqual(double_result["euler"], 0)
        self.assertEqual(double_result["raw_graph_component_count"], 2)
        self.assertEqual(double_result["raw_cycle_rank"], 2)
        self.assertEqual(double_result["cycle_virtual_nodes"], 2)
        self.assertAlmostEqual(
            double_result["raw_longest_component_length_share"], 0.5
        )

    def test_isolated_and_disconnected_points(self):
        mask = np.zeros((7, 9), dtype=bool)
        mask[2, 3] = True
        result = build_topology(mask)
        self.assertEqual(result["isolated_nodes"], 1)
        self.assertEqual(result["raw_edge_count"], 0)
        self.assertEqual(result["raw_cycle_rank"], 0)
        self.assertEqual(result["branch_length_quantiles"]["median"], None)

        mask[5, 7] = True
        disconnected = build_topology(mask)
        self.assertEqual(disconnected["raw_graph_component_count"], 2)
        self.assertEqual(disconnected["euler"], 2)

    def test_nested_component_matches_contour_tree(self):
        mask = square_ring(15, 2)
        mask[6:9, 6:9] = True
        result = build_topology(mask)
        self.assertEqual(result["foreground_components"], 2)
        self.assertEqual(result["holes"], 1)
        self.assertEqual(result["euler"], 1)
        self.assertEqual(result["contour_euler"], 1)
        self.assertTrue(any(row["kind"] == "hole" for row in result["contour_tree"]))

    def test_pruning_marks_only_short_leaf_and_keeps_raw_graph(self):
        mask = horizontal_line(21)
        mask[2:5, 10] = True
        original = mask.copy()
        unpruned = build_topology(mask)
        pruned = build_topology(mask, prune=True, prune_factor=2.0)
        self.assertGreater(pruned["pruned_edge_count"], 0)
        self.assertLess(pruned["edge_count"], pruned["raw_edge_count"])
        self.assertEqual(pruned["raw_edge_count"], unpruned["raw_edge_count"])
        self.assertEqual(len(pruned["branches"]), len(unpruned["branches"]))
        self.assertTrue(all(
            not edge["pruned"] or edge["prunable"] for edge in pruned["edges"]
        ))
        np.testing.assert_array_equal(mask, original)

    def test_junction_cluster_is_one_node(self):
        skeleton = np.zeros((9, 11), dtype=bool)
        skeleton[4, :] = True
        skeleton[:, 5] = True
        skeleton[3:6, 4:7] = True
        graph = build_pixel_graph(skeleton)
        roots, pixel_root, junction_pixels = _aggregate_nodes(graph)
        junction_roots = [
            root for root in roots if set(root["pixels"]) & junction_pixels
        ]
        self.assertEqual(len(junction_roots), 1)
        self.assertGreater(len(junction_roots[0]["pixels"]), 1)
        self.assertEqual(len(junction_roots[0]["pixels"]), len(junction_pixels))
        self.assertTrue(all(pixel in pixel_root for pixel in junction_pixels))
        self.assertTrue(all(
            neighbor in graph[pixel]
            for pixel, neighbors in graph.items() for neighbor in neighbors
        ))

    def test_redundant_diagonals_are_symmetric(self):
        skeleton = np.zeros((4, 4), dtype=bool)
        skeleton[1:3, 1:3] = True
        graph = build_pixel_graph(skeleton)
        for pixel, neighbors in graph.items():
            for neighbor in neighbors:
                self.assertIn(pixel, graph[neighbor])
        for pixel, neighbors in graph.items():
            for neighbor in neighbors:
                if pixel[0] != neighbor[0] and pixel[1] != neighbor[1]:
                    self.assertNotIn((pixel[0], neighbor[1]), graph)
                    self.assertNotIn((neighbor[0], pixel[1]), graph)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            build_topology(np.zeros((3, 3), dtype=bool))
        with self.assertRaises(ValueError):
            build_topology(horizontal_line(), prune=True, prune_factor=0)


class LayoutTests(unittest.TestCase):
    def test_projection_and_grid_mass_for_tiny_and_irregular_masks(self):
        masks = [
            np.ones((1, 1), dtype=bool),
            np.ones((2, 3), dtype=bool),
            np.array([[1, 0, 1], [0, 1, 0]], dtype=bool),
        ]
        for mask in masks:
            with self.subTest(shape=mask.shape):
                result = analyze_layout(mask)
                self.assertEqual(result["projection_x"].shape, (32,))
                self.assertEqual(result["projection_y"].shape, (32,))
                self.assertAlmostEqual(result["projection_x"].sum(), 1.0)
                self.assertAlmostEqual(result["projection_y"].sum(), 1.0)
                self.assertAlmostEqual(result["grid_mass"].sum(), 1.0)
                self.assertGreaterEqual(result["grid_mass"].min(), 0.0)
                ratios = [
                    result["top_ratio"], result["center_ratio"],
                    result["bottom_ratio"],
                ]
                self.assertAlmostEqual(sum(ratios), 1.0)
                self.assertAlmostEqual(
                    result["left_ratio"] + result["middle_ratio"]
                    + result["right_ratio"], 1.0
                )

    def test_uniform_projection_spans_all_bins(self):
        result = analyze_layout(np.ones((32, 32), dtype=bool))
        np.testing.assert_allclose(result["projection_x"], np.full(32, 1 / 32))
        np.testing.assert_allclose(result["projection_y"], np.full(32, 1 / 32))
        np.testing.assert_allclose(result["grid_mass"], np.full((3, 3), 1 / 9))
        self.assertAlmostEqual(result["center_cell_emptiness"], 8 / 9)

    def test_hole_area_and_relative_centroid(self):
        mask = square_ring(11)
        result = analyze_layout(mask)
        self.assertEqual(result["hole_area"], 81)
        self.assertAlmostEqual(result["hole_area_fraction"], 81 / 40)
        np.testing.assert_allclose(result["hole_centroid_relative"], [0.0, 0.0])
        self.assertAlmostEqual(
            result["center_cell_emptiness"], 1 - result["grid_mass"][1, 1]
        )

    def test_component_distances_are_normalized(self):
        mask = np.zeros((9, 21), dtype=bool)
        mask[4, 2] = True
        mask[4, 18] = True
        result = analyze_layout(mask)
        self.assertEqual(result["component_count"], 2)
        self.assertEqual(result["major_component_count"], 2)
        self.assertEqual(len(result["major_component_distances"]), 1)
        distance = result["major_component_distances"][0]
        self.assertAlmostEqual(distance["distance_px"], 16.0)
        self.assertAlmostEqual(distance["normalized_distance"], 16 / np.hypot(17, 1))

    def test_layout_can_reference_checked_topology(self):
        mask = square_ring()
        topology = build_topology(mask)
        result = analyze_layout(mask, topology)
        self.assertEqual(result["topology_euler_checked"], 0)


if __name__ == "__main__":
    unittest.main()
