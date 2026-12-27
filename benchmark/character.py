"""A prototype: every simulated experiment gets a run character of its own, instead of the average of all runs.

Sequencing runs differ, and what differs hangs together: a run with poorer reads also has more errors. The character of a run is
a handful of numbers, measured against all training runs together: how the share of good and poor reads is tilted, how lengths or
fragments are, and how many errors reads hold beyond what their quality tells. A new character is the average run plus a random
blend of the distances of the training runs from it. The blend is drawn once for each experiment, so everything moves together
as it does between real runs, with the same variances and correlations. The network is shared and nothing is trained.

python benchmark/character.py measure PROFILE MODEL              the characters of the training runs
python benchmark/character.py draw PROFILE MODEL LABEL N         N experiments, each with its own character and seed
python benchmark/character.py copy PROFILE MODEL                 experiments with the character of every run, to test the idea
python benchmark/character.py judge PROFILE LABEL OTHER          which of two ways predicts unseen runs better
"""

import gzip
import json
import sys

import numpy as np

import anatomy
from anatomy import HOME
from portrait import Set, names, stats, windows

GROUPS, LEVELS, SPANS, INSERTS = 16, 32, 8, 16


def cuts(values, n):
    """Edges between quality groups as the trainer sets them, finer at the bottom (bam.rs, split)."""
    return np.quantile(values, (np.arange(1, n) / n) ** 2)


def bend(seen, usual):
    """Smooth change of a histogram against the usual one: a slope and a curvature in the logarithm, over the rank of each bin.
    Single bins of one run hold too few reads to be trusted."""
    usual = usual / usual.sum()
    rank = np.cumsum(usual) - usual / 2
    basis = np.stack([np.ones(len(rank)), 2 * rank - 1, (2 * rank - 1) ** 2], 1)
    want, weight = np.log((seen + 0.5) / (usual * seen.sum() + 0.5)), np.sqrt(usual * seen.sum() + 0.5)
    return np.linalg.lstsq(basis * weight[:, None], want * weight, rcond=None)[0][1:]


def bent(table, change, usual):
    """The histogram of a model after such a change."""
    usual = usual / usual.sum()
    rank = np.cumsum(usual) - usual / 2
    new = table * np.exp((2 * rank - 1) * change[0] + (2 * rank - 1) ** 2 * change[1])
    return new * table.sum() / new.sum()


def characters(profile, runs, pool=None):
    """One row of numbers for every run, measured against the runs in `pool`."""
    pool = pool or runs
    sets = {n: Set(profile, n) for n in {*runs, *pool}}
    paired, mates = next(iter(sets.values())).paired, (1, 2) if next(iter(sets.values())).paired else (1,)
    n, size = (LEVELS, "insert") if paired else (GROUPS, "length")
    every = lambda f, m: np.concatenate([getattr(sets[p], f)[(sets[p].mate == m) & np.isfinite(getattr(sets[p], f))] for p in pool])
    edges, sizes = {m: cuts(every("quality", m), n) for m in mates}, np.quantile(every(size, 1), np.arange(1, 40) / 40)
    hist = lambda x, e: np.bincount(np.searchsorted(e, x, "right"), minlength=len(e) + 1).astype(float)
    usual = {m: hist(every("quality", m), edges[m]) for m in mates}
    long_ = hist(every(size, 1), sizes)
    # Errors that a read of each quality usually holds.
    rate = {}
    for m in mates:
        g = np.concatenate([np.searchsorted(edges[m], sets[p].quality[sets[p].mate == m], "right") for p in pool])
        known = np.bincount(g, np.concatenate([sets[p].known[sets[p].mate == m] for p in pool]), n)
        rate[m] = {k: np.bincount(g, np.concatenate([getattr(sets[p], k)[sets[p].mate == m] for p in pool]), n) / np.maximum(1, known) for k in ("subs", "ins", "dels")}
    out = {}
    for r in runs:
        s, row = sets[r], []
        for m in mates:
            row += [*bend(hist(s.quality[s.mate == m], edges[m]), usual[m])]
        x = getattr(s, size)[(s.mate == 1) & np.isfinite(getattr(s, size))]
        row += [*bend(hist(x, sizes), long_)]
        for k in ("subs", "ins", "dels"):
            expected = sum((s.known[s.mate == m] * rate[m][k][np.searchsorted(edges[m], s.quality[s.mate == m], "right")]).sum() for m in mates)
            row.append(np.log((getattr(s, k).sum() + 1) / (expected + 1)))
        out[r] = np.array(row)
    return out


def titles(paired):
    return [*(["quality 1 slope", "quality 1 curve", "quality 2 slope", "quality 2 curve", "fragment slope", "fragment curve"] if paired else ["quality slope", "quality curve", "length slope", "length curve"]),
            "substitutions", "insertions", "deletions"]


def fresh(known, rng):
    """The character of a run that nobody has seen. Mean and covariance are those of the training runs, a little wider because both
    were estimated from few runs. Every relationship between characteristics is kept, as only whole runs are blended."""
    x = np.array(list(known.values()))
    n = len(x)
    return x.mean(0) + rng.normal(0, np.sqrt((1 + 1 / n) / (n - 1)), n) @ (x - x.mean(0))


def dress(model, character):
    """A model with this character. Only its small tables change."""
    p, c = model["profile"], np.asarray(character)
    table = lambda k, *shape: np.array(p[k], float).reshape(*shape)
    if p["platform"] == "illumina":
        level, insert = table("level", INSERTS, LEVELS, LEVELS), table("insert", -1)
        one, two = level.sum((0, 2)), level.sum((0, 1))
        change = lambda usual, by: bent(usual, by, usual) / np.maximum(1e-12, usual)
        p["level"] = (level * change(one, c[0:2])[None, :, None] * change(two, c[2:4])[None, None, :]).ravel().tolist()
        p["insert"] = bent(insert, c[4:6], insert).tolist()
        p["lift"] = [x * float(np.exp(c[6])) for x in p["lift"]]
        for k, by in (("ins", c[7]), ("del", c[8])):
            p[k] = np.minimum(np.array(p[k], float) * np.exp(by), 0.5).tolist()
    else:
        groups, lengths, odds = table("groups", SPANS, GROUPS), table("lengths", -1), table("odds", 10, -1)
        usual = groups.sum(0)
        p["groups"] = np.stack([bent(g, c[0:2], usual) for g in groups]).ravel().tolist()
        p["lengths"] = bent(lengths, c[2:4], lengths).tolist()
        exact, called = OUTCOMES
        odds[:, exact + 1:called] *= np.exp(c[5])
        odds[:, FOREIGN:] *= np.exp(c[5])
        odds[:, :exact] *= np.exp(c[6])
        odds[:, called + 1] *= np.exp(c[4])
        p["odds"] = odds.ravel().tolist()
    return model


# Outcomes of a run (net.rs, PARTS): shorter ones, `exact`, longer ones, from `called` on the right base and the wrong one, and from
# FOREIGN on one or more extra bases behind it.
OUTCOMES, FOREIGN = (3, 7), 12


def read(path):
    with gzip.open(path) as f:
        return json.load(f)


def write(model, path):
    path.write_bytes(gzip.compress(json.dumps(model).encode(), 6, mtime=0))
    return path


def draw(profile, source, label, n, runs=None):
    from pathlib import Path
    real, _ = names(profile, "mimik")
    known = characters(profile, runs or [r for r in real if r.startswith("train-")] or real)
    folder = HOME / profile / "models"
    folder.mkdir(exist_ok=True)
    for i in range(1, int(n) + 1):
        model = write(dress(read(Path(source)), fresh(known, np.random.default_rng([i, 7]))), folder / f"{label}-{i}.mimik")
        anatomy.simulate(profile, label, model, i)
        print(profile, label, i, len(anatomy.load(profile, f"{label}-{i}")["data"]), "reads", flush=True)


def copy(profile, source):
    """Every run once, imitated by nothing but its character."""
    from pathlib import Path
    real, _ = names(profile, "mimik")
    pool = [r for r in real if r.startswith("train-")] or real
    folder = HOME / profile / "models"
    folder.mkdir(exist_ok=True)
    for i, (run, c) in enumerate(characters(profile, real, pool).items(), 1):
        model = write(dress(read(Path(source)), c), folder / f"as-{i}.mimik")
        anatomy.simulate(profile, "as", model, i)
        anatomy.load(profile, f"as-{i}")
        print(profile, "as", i, run, np.round(c, 2), flush=True)


def miss(ensemble, value):
    """Continuous ranked probability score: how far a set of predictions is from what came, with credit for the right spread."""
    x = np.asarray(ensemble, float)
    return np.abs(x - value).mean() - np.abs(x[:, None] - x).sum() / (2 * len(x) * (len(x) - 1))


def judge(profile, *labels):
    """Score of each way on unseen runs, in units of the usual spread between real runs. Lower is better."""
    gc, real = windows(profile), names(profile, "mimik")[0]
    R = {n: stats(Set(profile, n), gc) for n in real}
    keys = [k for k in next(iter(R.values())) if all(r[k] is not None for r in R.values()) and np.std([r[k] for r in R.values()]) > 0]
    unit = {k: np.std([r[k] for r in R.values()], ddof=1) for k in keys}
    out = {}
    for label in labels:
        S = [stats(Set(profile, n), gc) for n in names(profile, label)[1]]
        out[label] = {n: {k: float(miss([s[k] for s in S], R[n][k]) / unit[k]) for k in keys if all(s[k] is not None for s in S)} for n in real}
    return out


if __name__ == "__main__":
    what, profile, *rest = sys.argv[1:]
    if what == "measure":
        real, _ = names(profile, "mimik")
        found = characters(profile, real, [r for r in real if r.startswith("train-")] or real)
        print("| Run | " + " | ".join(titles(len(next(iter(found.values()))) == 9)) + " |")
        for n, c in found.items():
            print(f"| {n} | " + " | ".join(f"{x:+.2f}" for x in c) + " |")
    elif what == "judge":
        found = judge(profile, *rest)
        for label, runs in found.items():
            for n, x in runs.items():
                print(f"{label:10s} {n:32s} {np.mean(list(x.values())):.3f}")
        (HOME / profile / "judge.json").write_text(json.dumps(found))
    else:
        dict(draw=draw, copy=copy)[what](profile, *rest)
