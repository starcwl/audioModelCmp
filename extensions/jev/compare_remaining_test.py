import csv
from pathlib import Path
import tempfile
import unittest

from extensions.jev.compare_remaining import load_rows


class CompareRemainingTest(unittest.TestCase):
    def test_requires_exactly_one_prediction_for_each_expected_input(self):
        key = ("clip", "clean")
        expected = {key: "complete"}
        row = dict(id=key[0], condition=key[1], expected="complete", digest="test-hash")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.csv"
            for entries in ([row], [], [row, row], [dict(row, expected="incomplete")]):
                with path.open("w", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(row))
                    writer.writeheader()
                    writer.writerows(entries)
                if entries == [row]:
                    self.assertEqual(load_rows(path, "digest", expected), ({key: row}, {key: "test-hash"}))
                else:
                    with self.assertRaises(ValueError):
                        load_rows(path, "digest", expected)
