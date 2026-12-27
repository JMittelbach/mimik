"""Score Mimik with two seeds beside competitors. Every use of HG002 is logged in hg002.tsv, of HG004 and of runs from
other labs in lab.tsv, of HG001 in final.tsv.

Panels that end in -train hold HG005 or HG003 runs and serve model development.

python benchmark/hg002.py PANEL MODEL [NOTE]
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import pysam

from score import PANELS, baselines, candidate, show, table, wanted
from workload import genomic

SEEDS = ("11", "23")
MORE = ("31", "41")  # few very poor reads hold many errors, so development uses more seeds


def main(panel, model, note=""):
    root = PANELS / panel
    info = dict(json.loads((root / "panel.json").read_text()), profile=panel)
    load = lambda name: json.loads((root / name / "metrics.json").read_text())
    with pysam.FastxFile(str(root / "ref.fa")) as f:
        size = sum(len(r.sequence) for r in f)
    illumina = info["preset"] == "sr"
    ask, groups = wanted(root, info), baselines(root, info)
    bases = 2 * ask["pairs"] * ask["cycles"] * genomic(model, ask["cycles"]) if illumina else ask["bases"]
    exe, files = Path("target/release/mimik").resolve(), ["m_R1.fastq.gz", "m_R2.fastq.gz"] if illumina else ["m.fastq.gz"]
    seeds = SEEDS + MORE * panel.endswith("-train")
    for seed in seeds:
        candidate(root, info, f"mimik-{seed}", files, [
            str(exe), "dna", "--reference", "../ref.fa", "--model", str(Path(model).resolve()), "--coverage", f"{bases / size:.6f}",
            "--seed", seed, "--threads", "2", "--output", "m", *(["--read-length", str(ask["cycles"])] if illumina else [])])
    groups["mimik"] = [load(f"candidate-mimik-{s}") for s in seeds]
    rows = table([load(n) for n in info["real"]], groups)
    text = show(rows, info)
    (root / "mimik.md").write_text(text + "\n")
    print(text)
    if panel.endswith("-train"):
        return
    score = {n: f"{sum(bool(r['tools'][n]['close']) for r in rows)}/{sum(r['tools'][n]['close'] is not None for r in rows)}" for n in groups}
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    # Panels that end in -lab hold runs from other labs and other species.
    log = Path(__file__).with_name("final.tsv" if panel.endswith("-HG001") else "lab.tsv" if panel.endswith(("-lab", "-HG004")) else "hg002.tsv")
    fresh = not log.exists()
    with log.open("a") as out:
        if fresh:
            print("time\tcommit\tpanel\tseeds\tendpoints within real variation\tnote", file=out)
        print(time.strftime("%Y-%m-%d %H:%M"), commit, panel, ",".join(SEEDS), " ".join(f"{k} {v}" for k, v in score.items()), note, sep="\t", file=out)


if __name__ == "__main__":
    main(*sys.argv[1:])
