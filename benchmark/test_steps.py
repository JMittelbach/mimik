"""Experiments must notice a failed step, and repeat it after a stop."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "research"))  # last, as both folders have a scaling.py
from steps import run, whole


class StepsTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_failure_inside_a_pipe_counts(self):
        run(f"printf 'a\\nb\\n' | tail -1 > {self.root}/x")
        self.assertEqual((self.root / "x").read_text(), "b\n")
        for cmd in ("false | tail -1", "echo x | false | cat", "false; true"):
            with self.assertRaises(subprocess.CalledProcessError, msg=cmd):
                run(cmd)

    def test_an_interrupted_step_does_not_look_finished(self):
        for folder in (False, True):
            path = self.root / ("card-a-1" if folder else "auc.json")
            fill = lambda t, text: ((t / "metrics.json") if folder else t).write_text(text)
            with self.assertRaisesRegex(ValueError, "export"):
                with whole(path, folder) as t:
                    fill(t, "half")
                    raise ValueError("export failed")
            self.assertFalse(path.exists())
            with whole(path, folder) as t:
                self.assertFalse(folder and any(t.iterdir()), "leftovers of the first try")
                fill(t, "all")
            self.assertEqual(((path / "metrics.json") if folder else path).read_text(), "all")
            self.assertEqual([p.name for p in self.root.iterdir()], [path.name])
            shutil.rmtree(path) if folder else path.unlink()


class Label(unittest.TestCase):
    def test_description_is_added_or_replaced_and_tables_stay(self):
        import label
        tables = '"profile":{"platform":"illumina","reads":3,"lift":[1.10,2e-3]}}'
        plain = '{"format":20,"mimik":"0.1.0",' + tables
        once = label.label(plain, {"instrument": "A"})
        self.assertEqual(once, '{"format":20,"mimik":"0.1.0","about":{"instrument": "A"},' + tables)
        self.assertEqual(label.label(once, {"licence": "B"}), label.label(plain, {"licence": "B"}))
        # Newer models also hold what their training recorded.
        made = plain.replace('"profile"', '"made":{"seed":1,"lengths":[1,2,3]},"profile"', 1)
        self.assertEqual(label.label(label.label(made, {"instrument": "A"}), {"licence": "B"}), label.label(made, {"licence": "B"}))
        self.assertEqual(json.loads(label.label(made, {"licence": "B"}))["made"]["seed"], 1)


if __name__ == "__main__":
    unittest.main()
