"""python -m unittest test_anatomy, in benchmark/"""
import gzip
import json
import random
import re
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pysam

import anatomy
import character
import portrait
import stability

HEADER = pysam.AlignmentHeader.from_dict(dict(HD=dict(VN="1.6"), SQ=[dict(SN="c", LN=400)]))


def read(seq, cigar, start=0, flag=0, quality=30):
    r = pysam.AlignedSegment(HEADER)
    r.query_name, r.query_sequence, r.flag, r.reference_id, r.reference_start, r.cigarstring = "r", seq, flag, 0, start, cigar
    r.query_qualities = pysam.qualitystring_to_array(chr(33 + quality) * len(seq)) if isinstance(quality, int) else quality
    return r


def numbers(text):
    return anatomy.CODE[np.frombuffer(text.encode(), np.uint8)]


class Anatomy(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.text = "".join("ACGT"[(i * 7 + i // 4) % 4] for i in range(400))
        self.ref, self.mask, self.rng = numbers(self.text), np.ones(400, bool), rng
        self.tables = {k: np.zeros(s, np.int64) for k, s in anatomy.TABLES.items()}

    def test_errors_of_a_read_are_counted_once(self):
        t = self.text
        wrong = "A" if t[50] != "A" else "C"
        # One wrong base, two extra ones, three missing and four clipped.
        r = read("GGGG" + t[:50] + wrong + t[51:80] + "TT" + t[80:120] + t[123:300], "4S80M2I40M3D177M")
        row, (_, errors, called) = anatomy.one(r, self.ref, self.mask, self.tables)
        self.assertEqual([row[k] for k in ("subs", "ins", "dels", "clipped", "known", "densest")], [1, 2, 3, 4, 297, 6])
        self.assertEqual((errors.tolist(), called), ([50], {50: numbers(wrong)[0]}))
        self.assertEqual(sum(row[f"e{i}"] for i in range(anatomy.PARTS)), 6)
        self.assertEqual(self.tables["quality"].sum(0).tolist(), [296, 1])
        # Places that cannot be judged hold no errors.
        self.mask[45:130] = False
        row, _ = anatomy.one(r, self.ref, self.mask, self.tables)
        self.assertEqual([row[k] for k in ("subs", "ins", "dels", "known")], [0, 0, 0, 297 - 82])

    def test_parts_follow_the_reading_direction(self):
        quality = pysam.qualitystring_to_array("+" * 30 + "I" * 270)
        for flag, first in ((0, 10), (16, 40)):
            row, _ = anatomy.one(read(self.text[:300], "300M", flag=flag, quality=quality), self.ref, self.mask, self.tables)
            self.assertAlmostEqual(row["q0"], first)

    def test_homopolymers_match_a_plain_count(self):
        ref = "".join(self.rng.choice(list("ACGT"), p=(0.5, 0.2, 0.2, 0.1), size=400))
        seq, place = [], []
        for i, b in enumerate(ref):
            x = self.rng.random()
            if x > 0.05:
                seq.append(b), place.append(i)
            if x > 0.95:
                seq.append(b), place.append(-1)
        fast, slow = np.zeros((anatomy.RUN + 1, 3), int), np.zeros((anatomy.RUN + 1, 3), int)
        self.mask[100:110] = False
        anatomy.homopolymers(numbers("".join(seq)), numbers(ref), self.mask, np.array(place), fast)
        at = {p: i for i, p in enumerate(place) if p >= 0}
        i, end = min(at), max(at) + 1
        while i < end:
            j = i
            while j < end and ref[j] == ref[i]:
                j += 1
            if i > min(at) and j < end and j - i >= 2 and self.mask[i - 1:j + 1].all() and i - 1 in at and j in at:
                k = at[j] - at[i - 1] - 1
                slow[min(j - i, anatomy.RUN), 0 if k == j - i else 1 if k < j - i else 2] += 1
            i = j
        self.assertGreater(slow[:, 1:].sum(), 5)
        self.assertEqual(fast.tolist(), slow.tolist())


class Portrait(unittest.TestCase):
    def test_curves_are_rates_where_events_are_weighted(self):
        x = np.repeat([1.0, 3.0], 200)
        edges = np.array([0, 2, 4.0])
        self.assertEqual(portrait.curve(x, x * 2, edges).tolist(), [2, 6])
        # Half the reads of the first bin have no known bases. The rate counts bases and not reads.
        known = np.where(np.arange(400) % 2 == 0, 1000.0, 0.0)
        self.assertEqual(portrait.curve(x, known / 100, edges, known).tolist(), [0.01, 0.01])
        self.assertTrue(np.isnan(portrait.curve(x[:250], x[:250], edges)[1]))

    def test_slips_of_the_sample_are_not_those_of_the_machine(self):
        events = [("c", 100, 30), ("c", 130, 20), ("c", 900, 30), ("c", 905, 7), ("d", 100, 30), ("c", 500, 2), ("c", 501, 2)]
        self.assertEqual(portrait.lonely(events), [False, False, True, True, True, True, True])


class Character(unittest.TestCase):
    def test_a_bend_is_found_again(self):
        usual = np.arange(1.0, 33) ** 2 * 100
        for change in ([0.5, -0.3], [0.0, 0.0], [-1.0, 0.4]):
            new = character.bent(usual, change, usual)
            self.assertAlmostEqual(new.sum(), usual.sum())
            np.testing.assert_allclose(character.bend(new, usual), change, atol=0.02)

    def test_new_characters_vary_as_the_known_ones_do(self):
        rng = np.random.default_rng(2)
        known = {i: np.array([a, 2 * a, b]) for i, (a, b) in enumerate(rng.normal(size=(6, 2)))}
        x = np.array(list(known.values()))
        new = np.array([character.fresh(known, rng) for _ in range(20_000)])
        np.testing.assert_allclose(new.mean(0), x.mean(0), atol=0.1)
        # Draws far beyond every known run are not used, which takes away a part of the spread.
        share = np.diag(np.cov(new.T)) / np.diag(np.cov(x.T))
        self.assertTrue(((share > 0.6) & (share < 7 / 6 + 0.05)).all(), share)
        room = np.ptp(x, 0) / 2 + 1e-6
        self.assertTrue(((new >= x.min(0) - room) & (new <= x.max(0) + room)).all())
        # What always goes together in real runs does so in every new one.
        np.testing.assert_allclose(new[:, 1] - 2 * new[:, 0], 0, atol=1e-9)

    def test_a_character_changes_only_the_small_tables(self):
        odds = np.ones((10, 14))
        p = dict(platform="nanopore", groups=[1 / 16] * 128, lengths=[1 / 200] * 200, odds=odds.ravel().tolist(), net="shared")
        character.dress(dict(profile=p), [0.4, 0, 0, 0, np.log(2), np.log(3), np.log(5)])
        new = np.array(p["odds"]).reshape(10, 14)
        # Shorter runs, longer ones, wrong bases and extra ones, as ordered in net.rs.
        np.testing.assert_allclose(new[0], [5, 5, 5, 1, 3, 3, 3, 1, 2, 1, 1, 1, 3, 3])
        groups = np.array(p["groups"]).reshape(8, 16)
        np.testing.assert_allclose(groups.sum(1), 1)
        self.assertGreater(groups[0, 15], groups[0, 0])
        np.testing.assert_allclose(p["lengths"], 1 / 200)
        self.assertEqual(p["net"], "shared")

    def test_levels_of_both_mates_reach_their_sums_together(self):
        rng = np.random.default_rng(4)
        level = rng.random((3, 5, 5)) + 3 * np.eye(5)
        level /= level.sum((1, 2), keepdims=True)
        share, one, two = np.array([0.5, 0.3, 0.2]), np.array([0.1, 0.1, 0.2, 0.3, 0.3]), np.array([0.3, 0.2, 0.2, 0.2, 0.1])
        new = character.fitted(level, share, one, two)
        np.testing.assert_allclose(np.einsum("s,sab->a", share, new), one, atol=1e-6)
        np.testing.assert_allclose(np.einsum("s,sab->b", share, new), two, atol=1e-6)

    def test_the_lean_of_depth_with_gc_is_found(self):
        rng = np.random.default_rng(5)
        gc = rng.uniform(0.3, 0.6, 5000)
        self.assertAlmostEqual(character.leaning(rng.poisson(50 * np.exp(2 * (gc - 0.45))), gc), 2, delta=0.1)
        self.assertEqual(character.leaning(np.ones(5), gc[:5]), 0)
        # A microbe of uneven GC tells the slope, one of even GC only a part of it, wherever its GC lies.
        for spread, part in ((0.09, 0.9), (0.03, 0.5)):
            gc = rng.normal(0.7, spread, 20_000)
            self.assertAlmostEqual(character.leaning(rng.poisson(50 * np.exp(2 * (gc - 0.45))), gc, own=True), 2 * part, delta=0.15)

    def test_the_score_rewards_the_right_spread(self):
        rng = np.random.default_rng(3)
        truth = rng.normal(size=400)
        score = lambda width: np.mean([character.miss(rng.normal(0, width, 40), t) for t in truth])
        self.assertLess(score(1.0), score(0.1))
        self.assertLess(score(1.0), score(3.0))


class Origin(unittest.TestCase):
    def test_a_set_of_another_model_is_not_used_again(self):
        written = []

        def fake(folder, *_):
            written.append(folder.name)

        def align(folder, *_):
            (folder / "map.sam").write_text("reads")

        with TemporaryDirectory() as tmp, patch.object(anatomy, "HOME", Path(tmp)), patch.object(anatomy, "align", align), patch("run.measure", fake), patch("workload.genomic", lambda *_: 1.0), \
                patch.object(anatomy, "sha", lambda p: Path(p).name + Path(p).read_text() if Path(tmp) in Path(p).parents else "program"):
            home = Path(tmp) / "ont-r10-sup"
            (home / "new-a").mkdir(parents=True)
            (home / "new-a/map.sam").write_text("@SQ\tSN:c\tLN:9\nr\t0\tc\t1\t60\t4M\t*\t0\t0\tACGT\tIIII\n")
            (home / "amount.json").write_text('{"amount": 9, "runs": ["new-a"]}')
            (home / "ref.fa").write_text(">c\nACGTACGTA\n")
            model = Path(tmp) / "m.mimik"
            for text, runs in (("one", 1), ("one", 1), ("two", 2)):
                model.write_text(text)
                anatomy.simulate("ont-r10-sup", "x", model, 1)
                self.assertEqual(len(written), runs, text)
            self.assertEqual(len([p for p in home.iterdir() if p.name.startswith("x-1@")]), 1)


class Joined(unittest.TestCase):
    MIMIK, MODEL = (Path(__file__).resolve().parent.parent / p for p in ("target/release/mimik", "data/models/sequel2-hifi.mimik"))

    @unittest.skipUnless(MIMIK.exists() and MODEL.exists(), "needs the program and a model")
    def test_both_molecules_come_from_where_the_header_says(self):
        rng = random.Random(1)
        genome = {c: "".join(rng.choices("ACGT", k=60_000)) for c in ("one", "two")}
        with gzip.open(self.MODEL) as f:
            model = json.load(f)
        model["profile"].update(glue=1.0, glued=[0.1, 0.5, 0.9])
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "g.fa").write_text("".join(f">{c}\n{x}\n" for c, x in genome.items()))
            (tmp / "m.mimik").write_bytes(gzip.compress(json.dumps(model).encode()))
            files = []
            for threads in ("1", "3"):
                subprocess.run([str(self.MIMIK), "dna", "--reference", str(tmp / "g.fa"), "--model", str(tmp / "m.mimik"), "--coverage", "4", "--seed", "1", "--threads", threads, "--output", str(tmp / threads)], check=True, capture_output=True)
                files.append((tmp / f"{threads}.fastq.gz").read_bytes())
        self.assertEqual(*files)
        lines = gzip.decompress(files[0]).decode().split("\n")
        self.assertGreater(len(lines), 80)
        for head, seq in zip(lines[::4], lines[1::4]):
            places, strands = (re.search(rf"{k}=(\S+)", head)[1].split(",") for k in ("ref", "strand"))
            self.assertEqual(len(places), 2)
            at = 0
            for place, strand in zip(places, strands):
                contig, start, end = re.fullmatch(r"(.+):(\d+)-(\d+)", place).groups()
                source = genome[contig][int(start) - 1:int(end)]
                if strand == "-":
                    source = source[::-1].translate(str.maketrans("ACGT", "TGCA"))
                part, known = seq[at:at + len(source)], {source[i:i + 15] for i in range(len(source))}
                at += len(source)
                self.assertGreater(np.mean([part[i:i + 15] in known for i in range(0, max(1, len(part) - 15), 5)]), 0.6)


class Crowded(unittest.TestCase):
    def test_classes_hold_as_many_errors_as_asked(self):
        clean = np.random.default_rng(5).dirichlet(np.array([80, 8, 3, 2, 2, 1, 1, 0.5, 0.2, 0.1]), 64)
        for factor in (0.7, 1.0, 1.4):
            new = character.crowded(clean, factor)
            np.testing.assert_allclose(new.sum(1), 1)
            self.assertAlmostEqual((new @ character.ERRORS).sum() / (clean @ character.ERRORS).sum(), factor, places=4)
        # Levels keep their order.
        a, b = clean @ character.ERRORS, character.crowded(clean, 1.4) @ character.ERRORS
        self.assertGreater(np.corrcoef(a, b)[0, 1], 0.95)


class Stability(unittest.TestCase):
    def test_a_change_counts_only_beyond_luck(self):
        self.assertEqual([stability.verdict(*x) for x in ((4.9, 0.7, 0.1), (0.7, 0.9, 0.1), (0.5, 0.9, 0.1))], ["better", "luck", "worse"])

    def test_the_spread_of_models_leaves_out_that_of_their_sets(self):
        rng = np.random.default_rng(7)
        found = np.array([stability.parts([rng.normal(m, 0.5, 4) for m in rng.normal(0, 1.0, 6)], 0.25) for _ in range(400)])
        self.assertAlmostEqual(np.sqrt((found[:, 0] ** 2).mean()), 1.0, delta=0.1)
        self.assertAlmostEqual(np.sqrt((found[:, 1] ** 2).mean()), 0.5, delta=0.03)
        # Models that differ by no more than their sets do count as equal.
        none = [stability.parts([rng.normal(0, 0.5, 4) for _ in range(6)], 0.25)[0] for _ in range(400)]
        self.assertLess(np.median(none), 0.15)


class Stored(unittest.TestCase):
    def test_a_model_learns_its_runs_and_keeps_everything_else(self):
        from label import know, label
        text = '{"format":21,"mimik":"0.2.0","about":{"limits":"a [b]"},"made":{"seed":1,"lengths":[1,2,3]},"profile":{"platform":"illumina","runs":[[9]],"x":0.1}}'
        told = know(text, [[0.5, -1.0], [0.0, 2.0]])
        self.assertEqual({**json.loads(text), "runs": [[0.5, -1.0], [0.0, 2.0]]}, json.loads(told))
        self.assertEqual(json.loads(know(told, [[1.0]]))["runs"], [[1.0]])  # replaced, not added
        self.assertEqual(know(told, []), text)
        new = json.loads(label(told, dict(limits="c")))
        self.assertEqual((new["about"], new["runs"], new["profile"]), (dict(limits="c"), [[0.5, -1.0], [0.0, 2.0]], json.loads(text)["profile"]))


class Study(unittest.TestCase):
    def test_runs_are_tied_by_what_they_share(self):
        from study import kinship, tied
        run = lambda library, donor, study: dict(library=library, donor=donor, study=study)
        a = run("L", "D", "S")
        self.assertEqual([tied(a, b) for b in (a, run("M", "D", "S"), run("M", "E", "S"), run("L", "D", "T"))],
                         ["same library", "same donor", "same study", "study differs"])
        # Seven flow cells of one library: no pair may count as anything else.
        import study
        cells = ["H2YVCBCXX", "H2YHCBCXX", "H2YVKBCXX"]
        kept, study.read = study.read, lambda profile, name: {"each": {f"train-{c}": {"x": i, "same": 1, "none": None} for i, c in enumerate(cells)}}
        try:
            row = kinship("hiseq-2500", "final")
        finally:
            study.read = kept
        self.assertEqual(row[:5], ["hiseq-2500", "3", "1", "1", "1"])
        self.assertEqual(row[5:], ["1.33 (3)", "-", "-", "-"])

    def test_runs_left_out_are_scored_by_distance_and_spread(self):
        import character
        # An average that is always the same misses a run by its distance. Values on both sides of it earn credit for their spread.
        self.assertAlmostEqual(character.miss([1.0, 1.0], 3.0), 2.0)
        narrow, wide = np.linspace(2, 4, 101), np.linspace(-3, 9, 101)
        self.assertLess(character.miss(narrow, 3.0), character.miss(wide, 3.0))
        self.assertGreater(character.miss(narrow, 8.0), character.miss(wide, 8.0))
        # Two numbers that always go together: only the joint score notices when they are drawn apart.
        rng = np.random.default_rng(3)
        x = rng.normal(size=(400, 1)) * [1, -1]
        apart = np.stack([rng.permutation(c) for c in x.T], 1)
        real = rng.normal(size=(200, 1)) * [1, -1]
        self.assertAlmostEqual(np.mean([character.miss(x[:, 0], r[0]) for r in real]), np.mean([character.miss(apart[:, 0], r[0]) for r in real]))
        self.assertLess(np.mean([character.afar(x, r) for r in real]), 0.95 * np.mean([character.afar(apart, r) for r in real]))


if __name__ == "__main__":
    unittest.main()
