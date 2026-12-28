"""Rules of learning from many runs. python -m unittest test_many"""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

import many


class Pieces(unittest.TestCase):
    def test_pieces_lie_apart_in_known_places(self):
        known = {"a": np.ones(500_000, np.uint8), "b": np.ones(30_000, np.uint8), "c": np.zeros(900_000, np.uint8)}
        got = many.pieces(known, 70_000, 2, 5)
        self.assertEqual(got, many.pieces(known, 70_000, 2, 5))
        self.assertEqual([b - a for _, a, b in got], [70_000] * 2)
        self.assertTrue(all(n == "a" for n, _, _ in got) and abs(got[0][1] - got[1][1]) >= 70_000)
        # A genome in small parts gives smaller pieces.
        got = many.pieces({str(i): np.ones(40_000, np.uint8) for i in range(9)}, 70_000, 2, 5)
        self.assertTrue(100_000 <= sum(b - a for _, a, b in got) <= 175_000)
        self.assertEqual(len(set(got)), len(got))
        self.assertEqual(many.pieces({"a": np.zeros(500_000, np.uint8)}, 70_000, 2, 5), [])

    def test_only_runs_without_fault_and_of_one_kind_count(self):
        run = lambda i, **more: {**dict(run=f"R{i}", part="open", kind="whole scale", why=[], seen=dict(cycles=301)), **more}
        runs = [run(0, part="sealed"), run(1), run(2, why=["cut"]), run(3, kind="other"), run(4, seen=dict(cycles=300)), run(5), dict(run="R6", part="open")]
        with mock.patch.object(many.gather, "book", return_value={"miseq": dict(runs=runs), "nextseq-2000": dict(runs=runs)}):
            self.assertEqual([r["run"] for r in many.usable("miseq", "whole scale")], ["R1", "R5"])
            self.assertEqual([r["run"] for r in many.usable("nextseq-2000", "whole scale")], ["R1", "R4", "R5"])
            learn, valid = many.parts("nextseq-2000", "whole scale")
            self.assertFalse({r["run"] for r in learn} & {r["run"] for r in valid})


class Judging(unittest.TestCase):
    def test_only_whole_reads_of_one_length_are_compared(self):
        read = lambda n, name="r": f"@{name}\n{'ACGT' * 40}\n+\n{'I' * 160}\n".replace("ACGT" * 40, ("ACGT" * 40)[:n]).replace("I" * 160, "I" * n)
        got = many.cut([(read(151), read(151)), (read(151), read(120)), (read(150), read(151))], 145)
        self.assertEqual([[len(t.split("\n")[k]) for t in m for k in (1, 3)] for m in got], [[145] * 4] * 2)
        self.assertTrue(got[0][0].startswith("@r\nACGT") and got[0][0].endswith("I\n"))

    def test_clipped_ends_are_left_out(self):
        read = lambda ops, reverse: SimpleNamespace(query_sequence="ACGT" * 50, query_qualities=[30] * 200, reference_start=10, is_reverse=reverse, cigartuples=ops)
        ref, known = np.tile([0, 1, 2, 3], 100), np.ones(400, bool)
        for reverse in (False, True):
            clipped = many.realism.describe(read([(4, 4), (0, 184), (4, 12)], reverse), ref, known)[2]
            self.assertEqual([clipped[i] for i in many.CLIPS], [12, 4] if reverse else [4, 12])

    def test_distance_in_standard_deviations(self):
        rng = np.random.default_rng(1)
        a, b = rng.normal(size=(6000, 3)), rng.normal(size=(6000, 3))
        self.assertLess(abs(many.apart(a, b)), 0.12)
        b[:, 0] += 2
        self.assertAlmostEqual(many.apart(a, b), 2, delta=0.15)
        self.assertLess(many.apart(a, a + 100), 6)

    def test_interval_covers_the_truth_and_sees_runs_as_units(self):
        rng, hit, width = np.random.default_rng(2), 0, []
        for _ in range(300):
            run = rng.normal(size=10)  # what is special about a run is in all of its pairs
            table = 0.1 + run[:, None] + 0.2 * rng.normal(size=(10, 10))
            np.fill_diagonal(table, np.nan)
            middle, low, high = many.interval(table)
            hit += low < 0.1 < high
            width.append(high - low)
        self.assertTrue(0.84 <= hit / 300 <= 0.95, hit / 300)
        self.assertGreater(np.mean(width), 0.8)

    def test_verdicts(self):
        self.assertEqual([many.verdict(-0.1, 0.2), many.verdict(0.1, 0.5), many.verdict(0.4, 0.5)], ["as close", "inconclusive", "further"])


if __name__ == "__main__":
    unittest.main()
