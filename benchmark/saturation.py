"""Would more training data help, and which kind? Four questions, each with everything else held still:

diversity   more runs, the same number of reads in all
volume      more reads, from the same runs in the same shares. The network's effort grows with them, as it learns from a fixed
            number of places and would not notice them otherwise
effort      the same reads, looked at longer
capacity    a larger network, on the same reads. Needs a program built with another MEMORY, named by STUDY_LARGE

Every arm is trained several times with other seeds and, for diversity, other choices of runs. All are judged by how well
they predict reads of a run that none of them saw. Building blocks come from data/train/PROFILE-many, whose runs hold equal
amounts.

python benchmark/saturation.py plan PROFILE           print the arms
python benchmark/saturation.py run PROFILE [CORES [QUESTION ...]]    train what is missing, one arm after another
python benchmark/saturation.py report [PROFILE ...]
"""

import json
import os
import random
import subprocess
import sys
from collections import defaultdict
from itertools import combinations
from math import log
from pathlib import Path
from statistics import mean, stdev

import pysam
from scipy.stats import t as student

from provenance import aside, sha
from regions import preset_of

HOME, TRAIN = Path("data/saturation"), Path("data/train")
STUDY = Path(os.environ.get("STUDY", "research/target/release/study"))
LARGE = os.environ.get("STUDY_LARGE")
SEEDS = (1, 2, 3)
# A gain counts if it lowers the loss on unseen reads by this share. Smaller ones cannot be seen in the reads: on HAC the two
# ways to write qualities differed by 0.5% of the loss, which moved the classifier by less than its noise.
WORTH = 0.01


def arms(runs):
    """Every arm as name, chosen runs, share of the reads of each run, effort and seed. One unit is what a single run holds."""
    n, out = len(runs), []
    unit = 1 / n  # effort for one unit, so that all reads get the effort of the released models
    sizes = sorted({1, 2, n} | ({4} if n > 4 else set()))
    for k in sizes:
        # Few of the possible choices, spread evenly so that every run takes part.
        picks = list(combinations(range(n), k))
        picks = picks if len(picks) <= 4 else [picks[round(i * (len(picks) - 1) / 3)] for i in range(4)]
        for i, pick in enumerate(picks):
            for seed in SEEDS if len(picks) == 1 else SEEDS[:1]:
                out.append(dict(question="diversity", level=k, runs=[runs[j] for j in pick], share=1 / k, budget=unit, seed=seed, name=f"runs{k}-{i}-s{seed}"))
    for units in sorted({0.25, 0.5, 2, n}):
        if units <= n:
            out += [dict(question="volume", level=units, runs=list(runs), share=units / n, budget=unit * units, seed=s, name=f"volume{units:g}-s{s}") for s in SEEDS]
    full = dict(level=2, runs=list(runs), share=1)
    out += [dict(full, question="effort", budget=2, seed=s, name=f"effort2-s{s}") for s in SEEDS]
    if LARGE:
        out += [dict(full, question="capacity", budget=1, seed=s, name=f"capacity2-s{s}") for s in SEEDS]
    return out


def subset(source, target, cells, chosen, share):
    """Reads of some runs, the same share of each. The choice depends on names only, so smaller sets lie inside larger ones."""
    kept = defaultdict(int)
    with pysam.AlignmentFile(str(source)) as a, pysam.AlignmentFile(str(target), "wb", template=a) as b:
        for r in a.fetch(until_eof=True):
            run = cells.get(r.query_name)
            if run in chosen and random.Random(r.query_name).random() < share:
                b.write(r)
                kept[run] += not r.is_secondary and not r.is_supplementary
    pysam.index(str(target))
    return dict(kept)


def platform(profile):
    return {"sr": "illumina", "map-ont": "nanopore"}.get(preset_of(profile), "pacbio")


def sources(profile):
    root = TRAIN / f"{profile}-many"
    cells = json.loads((root / "cells.json").read_text())
    unseen = next(p for p in (root / "valid.bam", TRAIN / f"{profile}-judge/valid.bam") if p.exists())
    runs = json.loads((root / "runs.json").read_text())
    return root, cells, unseen, sorted(runs.get("train", runs))


def run(profile, cores="0-3", *questions):
    """Trains what is missing. Models are kept, so that their reads can be compared later."""
    root, cells, unseen, runs = sources(profile)
    home = HOME / profile
    home.mkdir(parents=True, exist_ok=True)
    origin = dict(study=sha(STUDY), reads=sha(root / "train.bam"), reference=sha(root / "masked.fa"), unseen=sha(unseen))
    wanted = [a for a in arms(runs) if not questions or a["question"] in questions]
    for arm in sorted(wanted, key=lambda a: (home / f"{a['name']}.json").exists()):
        done, model, program = home / f"{arm['name']}.json", home / f"{arm['name']}.mimik", Path(LARGE) if arm["question"] == "capacity" else STUDY
        if done.exists():
            if json.loads(done.read_text())["origin"] == origin and model.exists():
                continue
            aside(done, "learned from other reads or by another program, or its model was not kept")
        bam = home / f"lane-{cores}.bam"
        kept = subset(root / "train.bam", bam, cells, set(arm["runs"]), arm["share"])
        command = ["nice", "taskset", "-c", cores, str(program), platform(profile), str(root / "masked.fa"), str(bam), str(home / f"lane-{cores}.partial"),
                   f"unseen={unseen}", f"seed={arm['seed']}", f"budget={arm['budget']}", "threads=4", *(["guided=yes"] if platform(profile) == "nanopore" else [])]
        r = subprocess.run(command, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"{arm['name']} failed: {r.stderr[-400:]}")
        (home / f"lane-{cores}.partial").replace(model)
        done.write_text(json.dumps(dict(arm, kept=kept, origin=origin, result=json.loads(r.stdout))))
        print(profile, arm["name"], json.loads(r.stdout)["unseen"], flush=True)


def gain(before, after, level=0.05):
    """Share of the loss that disappears between two arms, with the interval of Welch for the difference of logarithms."""
    a, b = [log(x) for x in before], [log(x) for x in after]
    change = mean(a) - mean(b)
    if min(len(a), len(b)) < 2:
        return change, None, None
    va, vb = stdev(a) ** 2 / len(a), stdev(b) ** 2 / len(b)
    if va + vb == 0:
        return change, change, change
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    half = student.ppf(1 - level / 2, df) * (va + vb) ** 0.5
    return change, change - half, change + half


def verdict(low, high, worth=WORTH):
    """Not seeing a gain is no sign of saturation. That needs an interval which rules a worthwhile gain out."""
    if low is None:
        return "too few trainings"
    return "helps" if low > 0 and high > worth and (low + high) / 2 > worth else "saturated" if high < worth else "helps a little" if low > 0 else "unclear"


def report(profiles):
    lines = ["| Platform | Question | From | To | Loss on errors falls by | 95% interval | Loss on qualities falls by | 95% interval | Verdict on errors, qualities |", "|---|---|---:|---:|---:|---|---:|---|---|"]
    for profile in profiles:
        rows = [json.loads(p.read_text()) for p in sorted((HOME / profile).glob("*.json"))]
        groups = defaultdict(list)
        for r in rows:
            groups[r["question"], r["level"]].append(r["result"]["unseen"])
        # The arm with one unit from all runs belongs to both questions.
        top = max((level for q, level in groups if q == "diversity"), default=None)
        if top:
            groups["volume", 1] = groups["diversity", top]
            # All reads at the usual effort are the start of the other two questions.
            groups["effort", 1] = groups["volume", top]
            groups["capacity", 1] = groups["volume", top]
        for question in ("diversity", "volume", "effort", "capacity"):
            levels = sorted(level for q, level in groups if q == question and groups[q, level])
            for a, b in zip(levels, levels[1:]):
                cells = [gain([x[i] for x in groups[question, a]], [x[i] for x in groups[question, b]]) for i in (0, 1)]
                text = [f"{100 * c:+.1f}% | {f'{100 * lo:+.1f} to {100 * hi:+.1f}' if lo is not None else '-'}" for c, lo, hi in cells]
                lines.append(f"| {profile} | {question} | {a:g} | {b:g} | {text[0]} | {text[1]} | {verdict(*cells[0][1:])}, {verdict(*cells[1][1:])} |")
    return "\n".join(lines)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "plan":
        for arm in arms(sources(rest[0])[3]):
            print(arm["name"], arm["question"], f"level {arm['level']:g}", ", ".join(arm["runs"]), f"share {arm['share']:.3f} effort {arm['budget']:g}")
    elif what == "run":
        run(*rest)
    else:
        print(report(rest or sorted(p.name for p in HOME.iterdir())))
