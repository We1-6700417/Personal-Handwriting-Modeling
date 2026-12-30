import unittest

from src.outlier_review import rank


class OutlierReviewTest(unittest.TestCase):
    def test_rank_rejects_test_rows(self):
        with self.assertRaisesRegex(ValueError, "holdout"):
            rank([dict(sample_id="holdout", split="test", page_id="MESO_022",
                       character_label="流", aspect=1, area=1,
                       complexity=1, width_px=1)])

    def test_rank_requires_repeated_pages_and_enough_samples(self):
        rows = []
        for index in range(9):
            rows.append(dict(sample_id=f"s{index}", split="train",
                             page_id=f"MESO_{index:03d}",
                             character_label="流", aspect=1, area=1,
                             complexity=1, width_px=1))
        self.assertEqual(rank(rows), [])

        rows = []
        for page in range(2):
            for index in range(5):
                rows.append(dict(sample_id=f"s{page}_{index}", split="train",
                                 page_id=f"MESO_{page:03d}",
                                 character_label="流", aspect=1, area=1,
                                 complexity=1, width_px=1))
        self.assertEqual(rank(rows), [])

    def test_rank_orders_and_names_metric(self):
        rows = []
        for page in range(3):
            for index in range(4):
                rows.append(dict(sample_id=f"s{page}_{index}", split="train",
                                 page_id=f"MESO_{page:03d}",
                                 character_label="流", aspect=1, area=1,
                                 complexity=1, width_px=1))
        rows.append(dict(sample_id="odd", split="train", page_id="MESO_003",
                         character_label="流", aspect=100, area=1,
                         complexity=1, width_px=1))
        ranked = rank(rows)
        self.assertEqual(ranked[0][1], "odd")
        self.assertEqual(ranked[0][2], "aspect")
        self.assertGreater(ranked[0][0], ranked[-1][0])


if __name__ == "__main__":
    unittest.main()
