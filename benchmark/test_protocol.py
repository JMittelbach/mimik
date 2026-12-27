"""Rules that keep training, judging and the final test apart, and saved results honest."""

import gzip
import json
import os
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import provenance
from workload import level, uneven


def record(name, size):
    return f"@{name}\n{'ACGT' * (size // 4)}{'A' * (size % 4)}\n+\n{'I' * size}\n"


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        out = redirect_stdout(StringIO())
        out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)

    def test_validation_run_never_shapes_what_models_learn_from(self):
        import pools
        W = [dict(chrom="c", dna="A" * 8, start=0)]
        for name, blind in (("a", 1), ("b", 2), ("v", 3)):
            np.savez_compressed(self.root / f"{name}.likely.npz", c=np.array([i != blind for i in range(8)], np.uint8))
        run = lambda name, donor: dict(run=name, donor=donor, file=f"{name}.bam", variants=[str(self.root / f"{name}.bam")])
        spec = dict(train=[run("a", "A"), run("b", "B"), dict(run="k", donor="K", file="k.bam")], valid=run("v", "V"), known=["K"])
        with patch.object(pools, "truth", return_value={"c": bytearray([1, 1, 1, 1, 2, 1, 1, 1])}):
            learn, judge = pools.sets(spec, W)
            self.assertEqual((learn["c"].tolist(), judge["c"].tolist()), ([1, 0, 0, 1, 0, 1, 1, 1], [1, 0, 0, 0, 0, 1, 1, 1]))
            np.savez_compressed(self.root / "shallow.likely.npz", c=np.zeros(8, np.uint8))
            spec["train"][1]["variants"] = [str(self.root / "shallow.bam")]
            with self.assertRaisesRegex(ValueError, "too shallow"):
                pools.sets(spec, W)
            spec["train"][0]["variants"] = [spec["valid"]["file"]]
            with self.assertRaisesRegex(ValueError, "validation run"):
                pools.sets(spec, W)

    def test_variants_of_validation_donors_only_count_for_judging(self):
        import regions
        W = [dict(chrom="c", dna="ACGT")]
        status = dict(A=[1, 1, 2, 1], B=[1, 0, 1, 1], V=[3, 1, 1, 1])
        items = [dict(sample=s, flowcell=f"FC{s}", validation=["FCV"]) for s in "ABV"]
        with patch.object(regions, "truth", side_effect=lambda s, w: {"c": bytearray(status[s])}):
            learn, judge = regions.masks(items, W)
        self.assertEqual((list(learn["c"]), list(judge["c"])), ([1, 0, 0, 1], [0, 0, 0, 1]))

    def test_registered_pools_keep_the_validation_run_out(self):
        pools = json.loads(Path(__file__).with_name("pools.json").read_text())
        for name, spec in pools.items():
            if name in ("note", "files"):
                continue
            train = [f for x in spec["train"] for f in [x.get("file"), *x.get("variants", [])] if f]
            self.assertNotIn(spec["valid"]["run"], [x["run"] for x in spec["train"]], name)
            self.assertFalse({spec["valid"].get("file", name)} & set(train), name)
            for x in [*spec["train"], spec["valid"]] if "known" in spec else []:
                self.assertTrue(x["donor"] in spec["known"] or x.get("variants"), (name, x["run"]))

    def test_haploid_masks_leave_out_the_validation_run(self):
        """The whole builder on toy strains, with everything that maps or draws reads replaced."""
        import haploid
        import pools
        genome = {"u": {"c": "ACGTACGTAC"}}
        blind = dict(t1=2, t2=4, v=6)
        spec = dict(train=[dict(run="t1", reference="u"), dict(run="t2", reference="u")], valid=dict(run="v", reference="u"))
        known = lambda bam, g: {"c": bytes(int(i != blind[Path(bam).stem]) for i in range(10))}

        def align(home, run):
            home.mkdir(parents=True)
            return home / f"{run}.bam"

        class Empty(list):
            __enter__, __exit__ = lambda s: s, lambda *a: None
        class Bam:
            AlignmentFile = staticmethod(lambda *a: Empty([type("R", (), dict(query_length=10, flag=4, query_name="q"))()]))
        with patch.object(pools, "ROOT", self.root / "train"), patch.object(pools.regions, "PANELS", self.root / "panel"), patch.object(haploid, "HOME", self.root / "h"), \
                patch.object(haploid, "reference", side_effect=lambda u, home: genome[u]), patch.object(haploid, "align", align), patch.object(haploid, "known", known), \
                patch.object(haploid, "mapped", side_effect=lambda bam: [(f"@{Path(bam).stem}.1\nACGT\n+\nIIII\n",) * 2]), patch.object(pools, "pysam", Bam), \
                patch.object(pools, "measure", side_effect=lambda root, cmd, out, label: [(root / x).touch() for x in [*cmd, out] if x.endswith((".bam", ".sam"))]):
            pools.strains("p", spec)
        masked = lambda name: (self.root / f"train/p-{name}/masked.fa").read_text().split("\n")[1]
        self.assertEqual([masked("one"), masked("many"), masked("judge")], ["ACNTNCGTAC", "ACNTNCGTAC", "ACNTNCNTAC"])
        self.assertEqual((self.root / "train/p-many/truth.bin").read_bytes(), bytes([1, 1, 0, 1, 0, 1, 0, 1, 1, 1]))

    def test_real_runs_are_cut_to_one_amount(self):
        pairs = lambda n, size, short=0: [(record(f"{i}/1", size), record(f"{i}/2", 35 if i < short else size)) for i in range(n)]
        out, wanted, left = level(dict(a=pairs(100, 151, 5), b=pairs(80, 150), c=pairs(30, 151), d=pairs(100, 100)), 100, True)
        self.assertEqual((wanted, sorted(out)), (dict(cycles=150, pairs=80), ["a", "b"]))
        self.assertEqual({(len(x), len(r.split("\n")[1]), len(r.split("\n")[3])) for x in out.values() for p in x for r in p}, {(80, 150, 150)})
        self.assertIn("30 pairs", left["c"])
        self.assertIn("reads of 100", left["d"])
        self.assertEqual(level(dict(a=pairs(9, 250)), 9, True, 249)[1], dict(cycles=249, pairs=9))
        long = lambda *sizes: [(record(str(i), n),) for i, n in enumerate(sizes)]
        out, wanted, left = level(dict(a=long(*[100] * 20), b=long(*[300] * 5), c=long(100)), 1800, False)
        self.assertEqual((wanted, {k: len(v) for k, v in out.items()}, list(left)), (dict(bases=1500), dict(a=15, b=5), ["c"]))
        with self.assertRaisesRegex(ValueError, "no run"):
            level(dict(c=long(100)), 1800, False)
        rows = {n: dict(reads=10, bases=10 * size, length_counts={str(size): 10}) for n, size in (("good", 100), ("poor", 80))}
        self.assertEqual(uneven(rows, dict(bases=1000)), ["poor"])

    def test_a_panel_with_unequal_real_runs_is_not_published(self):
        from score import publish
        for name, size in (("a", 1000), ("b", 700)):
            (self.root / name).mkdir()
            (self.root / name / "metrics.json").write_text(json.dumps(dict(reads=10, bases=size, length_counts={str(size // 10): 10})))
        with self.assertRaisesRegex(ValueError, "unmatched workload"):
            publish(self.root, "map-ont", ["a", "b"], [], target=dict(bases=1000))
        self.assertFalse((self.root / "panel.json").exists())
        publish(self.root, "map-ont", ["a"], [], target=dict(bases=1000))
        publish(self.root, "map-ont", ["b"], [], target=dict(bases=700))
        self.assertEqual(len(list(self.root.glob("panel.json@*"))), 1)

    def test_saved_results_need_the_same_origin(self):
        folder = self.root / "run"
        self.assertFalse(provenance.current(folder, dict(x=1)))
        folder.mkdir()
        (folder / "metrics.json").write_text("{}")
        provenance.stamp(folder, dict(x=1, y=("a",)))
        self.assertTrue(provenance.current(folder, dict(x=1, y=["a"])))
        with patch.object(provenance, "code", return_value="other"):
            self.assertFalse(provenance.current(folder, dict(x=1, y=["a"])))
        self.assertFalse(folder.exists())
        self.assertEqual(len(list(self.root.glob("run@*/metrics.json"))), 1)
        # Results from before origins were recorded are never trusted, and never lost.
        folder.mkdir()
        (folder / "metrics.json").write_text("old")
        self.assertFalse(provenance.current(folder, dict(x=1)))
        self.assertEqual(sorted(p.read_text() for p in self.root.glob("run@*/metrics.json")), ["old", "{}"])

    def test_scoring_again_keeps_earlier_numbers(self):
        folder = self.root / "candidate-m"
        for text in ("first", "second"):
            folder.mkdir()
            (folder / "metrics.json").write_text(text)
            (folder / "map.sam").write_text("large")
            os.utime(folder / "metrics.json", (0, len(text) * 1e6))
            provenance.numbers(folder)
            self.assertFalse(folder.exists())
        self.assertEqual(sorted(p.read_text() for p in self.root.glob("earlier/*/*")), ["first", "second"])

    def test_every_panel_goes_to_its_builder(self):
        import windows
        with patch.object(windows, "again") as again, patch.object(windows, "build") as build:
            for name in ("hiseq-2500", "hiseq-2500:HG002", "hiseq-2500:HG001", "hiseq-2500:HG004", "revio-hifi"):
                windows.route(name)
        self.assertEqual([c.args for c in again.call_args_list], [("hiseq-2500",)] * 2)
        self.assertEqual([c.args for c in build.call_args_list], [("hiseq-2500", "HG001"), ("hiseq-2500", "HG004"), ("revio-hifi", "HG002")])

    def test_pooled_panel_runs_with_and_without_rivals(self):
        import regions
        source = self.root / "train/novaseq-6000-many"
        source.mkdir(parents=True)
        (source / "ref.fa").write_text(">c\n" + "ACGT" * 100 + "\n")
        (source / "truth.bin").write_bytes(bytes([1]) * 400)
        for split in ("train", "valid"):
            for mate in "12":
                (source / f"{split}_{mate}.fq").write_text("".join(record(f"{split}{i}", 40) for i in range(12)))
        (source / "cells.json").write_text(json.dumps({f"{s}{i}": "FC1" if s == "train" else "FC2" for s in ("train", "valid") for i in range(12)}))

        def score(folder, files, preset, ref, junctions, mask, *, wanted, made):
            self.assertEqual(wanted, dict(cycles=40, pairs=10))
            (folder / "metrics.json").write_text(json.dumps(dict(reads=20, bases=800, length_counts={"40": 20})))
        rivals = [], ["art-11"], (300, 50), 40
        with patch.object(regions, "ROOT", self.root / "train"), patch.object(regions, "PANELS", self.root / "panel"), patch.object(regions, "measure"), \
                patch("windows.TRAINED", self.root / "train"), patch("windows.evaluate", score), patch("windows.compete", return_value=rivals) as compete, patch.dict(os.environ, CONDA_PREFIX="/x/y"):
            regions.panel("novaseq-6000-many", pairs=10, rivals=False)
            info = lambda: json.loads((self.root / "panel/novaseq-6000-many-train/panel.json").read_text())
            self.assertEqual((info()["real"], info()["cycles"], info()["baselines"]), (["train-FC1", "valid-FC2"], 40, []))
            compete.assert_not_called()
            regions.panel("novaseq-6000-many", pairs=10)
            self.assertEqual((info()["failed"], info()["insert"]), (["art-11"], [300, 50]))

    def test_final_test_stays_shut_until_frozen(self):
        import freeze
        import windows
        with patch.object(freeze, "FILE", self.root / "freeze.json"), patch.object(windows, "fetch") as fetch:
            for step in (windows.unseal, lambda: windows.route("hiseq-2500:HG001"), lambda: windows.route("ont-r10-sup:HG001")):
                with self.assertRaisesRegex(SystemExit, "sealed"):
                    step()
            with patch.object(freeze, "now", return_value=dict(code="a", tools="b")):
                (self.root / "freeze.json").write_text(json.dumps(dict(state=dict(code="a", tools="b"))))
                freeze.frozen()
                (self.root / "freeze.json").write_text(json.dumps(dict(state=dict(code="a", tools="c"))))
                with self.assertRaisesRegex(SystemExit, "tools"):
                    freeze.frozen()
                with self.assertRaisesRegex(SystemExit, "Already frozen"):
                    freeze.write()
            fetch.assert_not_called()

    def test_downloads_need_a_checksum(self):
        import acquire
        with patch.object(acquire, "download") as download, self.assertRaisesRegex(ValueError, "no checksum"):
            acquire.fetch(dict(file="x.bam", url="u"))
        download.assert_not_called()

    def test_shorter_panels_use_the_simulator_itself(self):
        import hg002
        root = self.root / "p-lab"
        root.mkdir()
        (root / "ref.fa").write_text(">c\n" + "ACGT" * 100 + "\n")
        (root / "panel.json").write_text(json.dumps(dict(preset="sr", cycles=148, pairs=10, real=["r"], baselines=[])))
        (root / "r").mkdir()
        (root / "r/metrics.json").write_text(json.dumps(dict(reads=20, bases=2960, length_counts={"148": 20})))
        with gzip.open(self.root / "m", "wt") as f:
            json.dump(dict(profile=dict(insert=[0] * 300 + [1], lengths=[249])), f)
        with patch.object(hg002, "PANELS", self.root), patch.object(hg002, "candidate", side_effect=StopIteration) as candidate, self.assertRaises(StopIteration):
            hg002.main("p-lab", self.root / "m")
        command = candidate.call_args.args[-1]
        self.assertEqual(command[command.index("--read-length") + 1], "148")


if __name__ == "__main__":
    unittest.main()
