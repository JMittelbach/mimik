"""How much does a result change when nothing but chance changes? Three sources, each with the other two held still:

data         models trained on other choices of runs, the same number of reads in all (the arms of saturation.py)
seed         models trained on the same reads with another seed, which starts the network and picks its reads
simulation   sets written by one model with other seeds

Every set holds as many reads as every real run in data/anatomy/PROFILE and goes through the same measurements: a classifier
against a run that no model saw, characteristics of the whole run, extreme reads and relationships. An improvement smaller
than these differences may be luck.

python benchmark/stability.py PROFILE [SOURCE=NAME=MODEL ...]     as JSON and table
"""

import json
import sys
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import anatomy
import realism
from anatomy import HOME
from portrait import Set, bins, curves, apart, names, stats, windows
from regions import preset_of

warnings.filterwarnings("ignore")
WRITTEN = {"data": (1, 2), "seed": (1, 2), "simulation": (1, 2, 3, 4)}


def kept(profile):
    """Models of the data study: every choice of half the runs, and every seed with all of them."""
    home = Path("data/saturation") / profile
    found = [(int(p.stem.split("-")[0][4:]), p) for p in sorted(home.glob("runs*.mimik"))]
    most = max(n for n, _ in found)
    half = max([n for n, _ in found if n < most and n > 1], default=1)
    return [("data" if n == half else "seed", p.stem, p) for n, p in found if n in (half, most)]


def parts(values, written):
    """Spread between models beyond that of the sets they wrote. `values` maps models to the numbers of their sets."""
    groups = [np.asarray(v, float) for v in values]
    free = sum(len(g) - 1 for g in groups)
    inside = sum(((g - g.mean()) ** 2).sum() for g in groups) / free if free else 0.0
    means = np.array([g.mean() for g in groups])
    between = means.var(ddof=1) if len(means) > 1 else 0.0
    return float(np.sqrt(max(0.0, between - written / np.mean([len(g) for g in groups])))), float(np.sqrt(inside))


def one(job):
    profile, label, model, seed, held = job
    anatomy.simulate(profile, label, model, seed)
    name = f"{label}-{seed}"
    ref, mask = anatomy.reference(Path("data") / anatomy.BASE[profile])
    paired, sizes = preset_of(profile) == "sr", [len(s) for s in ref.values()]
    sets = [realism.load(HOME / profile / n, ref, mask, paired) for n in (held, name)]
    told = realism.tell(sets[0], sets[1], sizes, "all")
    gc = windows(profile)
    s = Set(profile, name)
    return label, seed, dict(stats(s, gc), auc=told["auc"])


def study(profile, chosen=(), cores=3):
    real, _ = names(profile, "mimik")
    held = next(n for n in real if n.startswith("new-"))
    models = [tuple(x.split("=")) for x in chosen] or [(a, b, str(c)) for a, b, c in kept(profile)]
    first = next(m for m in models if m[0] == "seed")
    jobs = [(profile, f"arm-{name}", model, seed, held) for source, name, model in models for seed in WRITTEN["simulation" if name == first[1] else source]]
    with ProcessPoolExecutor(cores) as pool:
        done = list(pool.map(one, jobs))
    gc = windows(profile)
    R = [Set(profile, n) for n in real]
    unit = {k: np.std([v for r in R if (v := stats(r, gc)[k]) is not None], ddof=1) for k in stats(R[0], gc)}
    edges = bins(R)
    A = [curves(r, edges, gc) for r in R]
    values = defaultdict(lambda: defaultdict(list))
    for label, seed, x in done:
        s = Set(profile, f"{label}-{seed}")
        c = curves(s, edges, gc)
        x = {f"run: {k}" if k != "auc" else "classifier": v for k, v in x.items()}
        # Distance to the unseen run in units of the distance between two real ones.
        for k in c:
            between = np.nanmean([apart(a[k], b[k]) for i, a in enumerate(A) for b in A[:i]])
            if between > 0:
                x[f"tie: {k}"] = apart(c[k], A[real.index(held)][k]) / between
        for k, v in x.items():
            if v is not None and np.isfinite(v):
                values[k][label].append(v)
    source = {f"arm-{name}": s for s, name, _ in models}
    out = {}
    for k, by in values.items():
        written = parts([v for v in by.values()], 0)[1] ** 2
        scale = unit.get(k[5:], 1.0) if k.startswith("run: ") else 1.0
        if not scale > 0:
            continue
        row = {s: parts([v for m, v in by.items() if source[m] == s], written)[0] / scale for s in ("data", "seed")}
        out[k] = dict(row, simulation=written ** 0.5 / scale, mean=float(np.mean([x for v in by.values() for x in v])))
    return dict(profile=profile, held=held, models=[list(m) for m in models], sets=len(done), rows=out)


def show(d):
    lines = [f"{d['profile']}: {len(d['models'])} models, {d['sets']} simulated sets, judged against {d['held']}", "",
             "| Measure | Mean | Other data | Other training seed | Other simulation seed |", "|---|---:|---:|---:|---:|"]
    for k, r in d["rows"].items():
        lines.append(f"| {k} | {r['mean']:.3g} | {r['data']:.3f} | {r['seed']:.3f} | {r['simulation']:.3f} |")
    for kind, title in (("run: ", "Characteristics of a run, in standard deviations between real runs"), ("tie: ", "Relationships, in distances between two real runs")):
        part = [r for k, r in d["rows"].items() if k.startswith(kind)]
        lines.append(f"| **{title}, median** | | " + " | ".join(f"{np.median([r[s] for r in part]):.3f}" for s in ("data", "seed", "simulation")) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    profile, *chosen = sys.argv[1:]
    result = study(profile, chosen)
    (HOME / profile / "stability.json").write_text(json.dumps(result, indent=1))
    print(show(result))
