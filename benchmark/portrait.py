"""Do simulated reads hang together like real ones? Built on the rows of anatomy.py.

python benchmark/portrait.py spread PROFILE [LABEL]    how much runs differ, real against simulated
python benchmark/portrait.py tails PROFILE [LABEL]     rare and extreme reads, run by run
python benchmark/portrait.py ties PROFILE [LABEL]      relationships between properties, largest discrepancy first
python benchmark/portrait.py gaps PROFILE [LABEL]      long insertions and deletions by size
python benchmark/portrait.py told PROFILE LABEL ...    how well a classifier tells sets from runs that no model saw
python benchmark/portrait.py plots PROFILE [LABEL]     figures of both, in data/anatomy/PROFILE

Runs are the units everywhere. A discrepancy is given in units of the usual distance between two real runs: 1 means that
simulated reads differ from a real run as much as another real run does.
"""

import json
import sys
import warnings
from functools import lru_cache
from itertools import combinations

import numpy as np

import anatomy
from anatomy import HOME, PARTS, RUN

warnings.filterwarnings("ignore", category=RuntimeWarning)
BEYOND = (0.01, 0.05, 0.95, 0.99)


@lru_cache(maxsize=None)
def judged(profile):
    """For every piece of the reference how many bases up to each place can be judged."""
    return sums(anatomy.reference(anatomy.Path("data") / anatomy.BASE[profile])[1])


def sums(mask):
    return [np.concatenate([[0], np.cumsum(m)]) for m in mask.values()]


def inside(judged, contig, start, end):
    """Whether at least half of the bases under a read can be judged. Pieces of reference are cut with margins where no real read
    lies and nothing counts. Simulated reads lie there too and would all seem free of errors."""
    out = np.zeros(len(contig), bool)
    for c, sums in enumerate(judged):
        k = contig == c
        a, b = start[k].astype(int), end[k].astype(int)
        out[k] = sums[b] - sums[a] >= 0.5 * (b - a)
    return out


class Set:
    """One run or one simulation, with named columns. Runs that lie on genomes of their own bring their rows and places along."""

    def __init__(self, profile, name, rows=None, places=None):
        r = rows or anatomy.load(profile, name)
        self.name, self.tables, self.depth = name, {k: r[k] for k in anatomy.TABLES}, r["depth"]
        fields = [str(f) for f in r["fields"]]
        data = r["data"][inside(places or judged(profile), *(r["data"][:, fields.index(f)] for f in ("contig", "start", "end")))]
        for i, f in enumerate(fields):
            setattr(self, f, data[:, i])
        self.errors = self.subs + self.ins + self.dels
        enough = self.known >= np.minimum(50, 0.5 * self.length)
        self.rate = np.where(enough, self.errors / np.maximum(1, self.known), np.nan)
        self.cut = self.clipped / self.length
        # Quality that the bases promise minus the quality that they turn out to have, both as Phred of the mean error.
        self.boast = -10 * np.log10(self.promised) + 10 * np.log10((self.errors + 0.5) / (self.known + 1))
        self.boast[~enough] = np.nan
        self.paired = np.isfinite(self.insert).any()
        self.along = [np.stack([getattr(self, f"{c}{i}") for i in range(PARTS)], 1) for c in "qen"]


def names(profile, label):
    home = HOME / profile
    real = json.loads((home / "amount.json").read_text())["runs"]
    done = lambda n: (home / n / "rows.npz").exists()
    return [n for n in real if done(n)], sorted((p.name for p in home.glob(f"{label}-*") if "@" not in p.name and done(p.name)), key=lambda n: int(n.rsplit("-", 1)[1]))


def rank(x, y):
    from scipy.stats import spearmanr
    ok = np.isfinite(x) & np.isfinite(y)
    return float(spearmanr(x[ok], y[ok])[0]) if ok.sum() > 50 and np.ptp(x[ok]) > 0 and np.ptp(y[ok]) > 0 else None


def stats(s, gc):
    """Characteristics of a whole run as single numbers."""
    known, first = s.known.sum(), s.mate == 1
    q, runs = s.tables["quality"], s.tables["runs"]
    per = lambda x: 1e6 * x.sum() / known
    worst, depth = np.sort(s.errors)[::-1], s.depth[np.isfinite(gc)]
    out = {"substitutions /Mb": per(s.subs), "inserted bases /Mb": per(s.ins), "deleted bases /Mb": per(s.dels),
           "mean quality": (s.quality * s.length).sum() / s.length.sum(), "Q30 %": 100 * q[30:].sum() / q.sum(), "error-free reads %": 100 * np.nanmean(s.errors == 0),
           "quality promised minus kept": -10 * np.log10((s.promised * s.length).sum() / s.length.sum()) + 10 * np.log10(s.errors.sum() / known),
           "clipped bases %": 100 * s.clipped.sum() / s.length.sum(), "reads clipped by a tenth %": 100 * (s.cut > 0.1).mean(),
           "errors in the worst 5% of reads %": 100 * worst[:max(1, len(worst) // 20)].sum() / max(1, worst.sum()),
           "spread of read quality": np.std(s.quality), "coverage CV 1 kb": depth.std() / depth.mean(), "coverage and GC, r": rank(gc, s.depth),
           "read quality and errors, r": rank(s.quality, s.rate), "errors late / early": s.along[1][:, -3:].sum() / max(1, s.along[2][:, -3:].sum()) / max(1e-9, s.along[1][:, :3].sum() / s.along[2][:, :3].sum()),
           "quality late - early": np.nanmean(s.along[0][:, -3:].mean(1) - s.along[0][:, :3].mean(1)),
           "indel in runs of 4 to 6 %": 100 * runs[4:7, 1:].sum() / max(1, runs[4:7].sum()), "indel in runs from 7 on %": 100 * runs[7:, 1:].sum() / max(1, runs[7:].sum())}
    if s.paired:
        ok = first & np.isfinite(s.insert)
        lap = first & (s.overlap > 0)
        out |= {"median insert": np.median(s.insert[ok]), "spread of insert": np.subtract(*np.percentile(s.insert[ok], (84, 16))) / 2, "adapter reads %": 100 * s.adapter.mean(),
                "insert and quality, r": rank(s.insert[ok], s.quality[ok]), "quality of both mates, r": rank(s.quality[ok], s.other[ok]),
                "errors shared by both mates /Mb": 1e6 * s.both[lap].sum() / s.overlap[lap].sum() if s.overlap[lap].sum() > 1e5 else None}
    else:
        out |= {"mean read length": s.length.mean(), "spread of read length": s.length.std(), "read length and errors, r": rank(s.length, s.rate), "read length and quality, r": rank(s.length, s.quality)}
    return {k: None if v is None or not np.isfinite(v) else float(v) for k, v in out.items()}


def windows(profile):
    """GC share of the places of 1 kb for which anatomy.py counts reads. Only the middle half of every stretch of reference counts:
    real reads that reached over an end were left out when the stretches were cut, so the ends are empty for no biological reason."""
    from pathlib import Path
    return shares(anatomy.reference(Path("data") / anatomy.BASE[profile])[0])


def shares(ref):
    out = []
    for s in ref.values():
        n = len(s) // anatomy.DEPTH + 1
        x = np.array([np.isin(s[i * anatomy.DEPTH:(i + 1) * anatomy.DEPTH], (1, 2)).mean() if i * anatomy.DEPTH < len(s) else 0 for i in range(n)])
        x[:n // 4], x[n - n // 4:] = np.nan, np.nan
        out.append(x[1:-1])
    return np.concatenate(out)


def spread(profile, label="mimik"):
    """Standard deviation between runs, real and simulated, and where the unseen runs lie."""
    gc, (real, ours) = windows(profile), names(profile, label)
    if len(real) < 2 or len(ours) < 2:
        raise SystemExit(f"{profile} has {len(real)} real runs and {len(ours)} simulations so far")
    R, S = ([stats(Set(profile, n), gc) for n in x] for x in (real, ours))
    out = {}
    for k in R[0]:
        r, s = (np.array([x[k] for x in y], float) for y in (R, S))
        if np.isnan(r).any() or np.isnan(s).any():
            continue
        new = np.array([n.startswith("new-") for n in real])
        out[k] = dict(real=[float(r.mean()), float(r.std(ddof=1)), float(r.min()), float(r.max())], ours=[float(s.mean()), float(s.std(ddof=1)), float(s.min()), float(s.max())],
                      ratio=float(s.std(ddof=1) / r.std(ddof=1)) if r.std() > 0 else None, inside=float(((r[new] >= s.min()) & (r[new] <= s.max())).mean()) if new.any() else None,
                      off=float((s.mean() - r.mean()) / r.std(ddof=1)) if r.std() > 0 else None)
    return dict(profile=profile, label=label, real=real, ours=ours, rows=out, each=dict(zip(real, R)))


TAILS = {"read length": "length", "mean quality": "quality", "observed error rate": "rate", "errors in the worst 100 bases": "densest", "clipped share": "cut", "quality promised minus kept": "boast"}
# Which end of a property is the bad one.
BAD = {"mean quality": 0.01, "observed error rate": 0.99, "errors in the worst 100 bases": 0.99, "clipped share": 0.99, "quality promised minus kept": 0.99}


def tails(profile, label="mimik"):
    """Quantiles for each run, and reads beyond a limit that the training runs set together: how many, and with how many of all errors."""
    real, ours = names(profile, label)
    sets = {n: Set(profile, n) for n in [*real, *ours]}
    pool = [n for n in real if n.startswith("train-")] or real
    out = dict(profile=profile, label=label, quantiles={}, extreme={})
    for title, column in TAILS.items():
        x = {n: getattr(s, column)[np.isfinite(getattr(s, column))] for n, s in sets.items()}
        if column == "length" and next(iter(sets.values())).paired:
            continue
        out["quantiles"][title] = {n: dict(reads=len(v), beyond=int(0.01 * len(v)), values=[float(q) for q in np.quantile(v, (0.01, 0.05, 0.5, 0.95, 0.99))]) for n, v in x.items()}
        if title in BAD:
            low = BAD[title] < 0.5
            limit = float(np.quantile(np.concatenate([x[n] for n in pool]), BAD[title]))
            far = lambda s: (getattr(s, column) < limit) if low else (getattr(s, column) > limit)
            out["extreme"][title] = dict(limit=limit, sets={n: dict(reads=int(far(s).sum()), share=float(100 * far(s).mean()), errors=float(100 * s.errors[far(s)].sum() / max(1, s.errors.sum()))) for n, s in sets.items()})
    return out


SIZES = (1, 3, 6, 12, 20, 50, 100)


def slips(profile, name, ref, mask):
    """Insertions and deletions of one set as (contig, place, size), and the judged bases that were read."""
    import pysam
    clear, out, known = {c: np.concatenate([[0], np.cumsum(~m)]) for c, m in mask.items()}, {1: [], 2: []}, 0
    with pysam.AlignmentFile(str(HOME / profile / name / "map.sam")) as bam:
        for r in bam:
            if r.flag & 0x904:
                continue
            c, at = r.reference_name, r.reference_start
            hidden = clear[c]
            known += r.reference_length - int(hidden[r.reference_end] - hidden[at])
            for op, n in r.cigartuples:
                if op == 1 and mask[c][at] or op == 2 and hidden[at + n] == hidden[at]:
                    out[op].append((c, at, n))
                at += n * (op in (0, 2, 7, 8))
    return out, known


def lonely(events, least=10, near=60):
    """Events of the machine. A long one of which others show at least half at the same place belongs to the sample."""
    big = {}
    for c, at, n in events:
        if n >= least / 2:
            big.setdefault(c, []).append((at, n))
    big = {c: np.array(sorted(v)) for c, v in big.items()}
    def alone(c, at, n):
        x = big[c][np.searchsorted(big[c][:, 0], at - near, "right"):np.searchsorted(big[c][:, 0], at + near)]
        return (x[:, 1] >= n / 2).sum() == 1
    return [n < least or alone(c, at, n) for c, at, n in events]


def gaps(profile, label="mimik"):
    """Insertions and deletions of at least each size in a million judged bases. Real ones are compared over all runs."""
    from pathlib import Path
    ref, mask = anatomy.reference(Path("data") / anatomy.BASE[profile])
    real, ours = names(profile, label)
    found, out = {n: slips(profile, n, ref, mask) for n in [*real, *ours]}, {}
    for op, title in ((1, "inserted"), (2, "deleted")):
        flat = [e for n in real for e in found[n][0][op]]
        single = iter(lonely(flat))
        for n in [*real, *ours]:
            events = [e[2] for e in found[n][0][op] if n in ours or next(single)]
            out.setdefault(title, {})[n] = [1e6 * sum(x >= k for x in events) / found[n][1] for k in SIZES]
    return dict(profile=profile, label=label, sizes=SIZES, rows=out)


def compared(job):
    import realism
    profile, a, b, group = job
    ref, mask = anatomy.reference(anatomy.Path("data") / anatomy.BASE[profile])
    sets = [realism.load(HOME / profile / n, ref, mask, paired(profile)) for n in (a, b)]
    return b, group, realism.tell(*sets, [len(x) for x in ref.values()], group)["auc"]


def told(profile, *labels, cores=4):
    """Area under the curve against every unseen run, for the training runs and for each way to simulate. A training run shows
    what another real run would get."""
    from concurrent.futures import ProcessPoolExecutor
    import realism
    real, _ = names(profile, labels[0])
    new = [n for n in real if n.startswith("new-")]
    sets = {"other real runs": [n for n in real if n not in new], **{x: names(profile, x)[1][:4] for x in labels}}
    kind = {n: k for k, v in sets.items() for n in v}
    # Features are measured once, before several comparisons ask for them.
    with ProcessPoolExecutor(cores) as pool:
        list(pool.map(ready, [(profile, n) for n in [*new, *kind]]))
        found = list(pool.map(compared, [(profile, a, b, g) for a in new for b in kind for g in realism.GROUPS]))
    out = {k: {g: [x for b, h, x in found if kind[b] == k and h == g] for g in realism.GROUPS} for k in sets}
    return dict(profile=profile, label="-".join(labels), runs=new, rows=out)


def paired(profile):
    from regions import preset_of
    return preset_of(profile) == "sr"


def ready(job):
    import realism
    profile, n = job
    realism.load(HOME / profile / n, *anatomy.reference(anatomy.Path("data") / anatomy.BASE[profile]), paired(profile))


def curve(x, y, edges, weight=None, log=False, least=100):
    """Mean of y in bins of x. With `weight`, y counts events and the mean is a rate."""
    ok = np.isfinite(x) & np.isfinite(y)
    b = np.clip(np.searchsorted(edges, x[ok], "right") - 1, 0, len(edges) - 2)
    n = len(edges) - 1
    w = np.ones(ok.sum()) if weight is None else weight[ok]
    total, count = np.bincount(b, w, n), np.bincount(b, minlength=n)
    value = np.bincount(b, y[ok], n) / np.maximum(1e-12, total)
    value = np.log2(np.maximum(value, 1e-7)) if log else value
    return np.where(count >= least, value, np.nan)


def curves(s, edges, gc):
    """Every relationship as a curve over common bins. Rates are logarithms, so that a step of 1 means twice as much."""
    q, runs, context = s.tables["quality"].astype(float), s.tables["runs"].astype(float), s.tables["context"].astype(float)
    known, share = s.known, lambda a, b, least: np.where(b >= least, np.log2(np.maximum(a, 0.5) / np.maximum(b, 1)), np.nan)
    five = q[:60].reshape(12, 5, 2).sum(1)
    miss = context[..., 1].ravel() / np.maximum(1, context.sum(-1).ravel())
    out = {"read position and errors": share(s.along[1].sum(0), s.along[2].sum(0), 1000), "read position and quality": np.nanmean(s.along[0], 0),
           "reported quality and errors": share(five[:, 1], five.sum(1), 20000), "sequence context and errors": np.log2(np.maximum(miss, 1e-7) / (context[..., 1].sum() / context.sum())),
           "homopolymer length and indels": share(runs[2:, 1:].sum(1), runs[2:].sum(1), 100), "GC and coverage": curve(gc, s.depth / s.depth[np.isfinite(gc)].mean(), edges["gc"], least=10),
           "read quality and errors": curve(s.quality, s.errors, edges["quality"], known, log=True, least=100 if s.paired else 30), "errors in the worst 100 bases": np.log2(np.maximum(0.5, [(s.densest >= k).sum() for k in (1, 2, 3, 5, 8, 12, 20, 30)]) / len(s.densest))}
    if s.paired:
        ok = s.mate == 1
        pick = lambda f, y, e, **k: curve(getattr(s, f)[ok], y[ok], e, **k)
        out |= {"insert size and quality": pick("insert", (s.quality + s.other) / 2, edges["insert"]), "insert size and adapter": pick("insert", s.adapter, edges["insert"]),
                "insert size and errors": pick("insert", s.errors, edges["insert"], weight=known[ok], log=True), "quality of mate 1 and mate 2": pick("quality", s.other, edges["quality"])}
        lap = s.overlap[ok] > 0
        out["errors in overlapping mates (shared, single)"] = share(np.array([s.both[ok][lap].sum(), s.alone[ok][lap].sum()]), np.full(2, s.overlap[ok][lap].sum()), 1e5)
    else:
        out |= {"read length and errors": curve(s.length, s.errors, edges["length"], known, log=True, least=30), "read length and quality": curve(s.length, s.quality, edges["length"], least=30)}
    return out


def bins(sets):
    """Common bins, from all real runs together."""
    x = lambda f: np.concatenate([getattr(s, f)[np.isfinite(getattr(s, f))] for s in sets])
    cut = lambda v, n: np.unique(np.quantile(v, np.linspace(0, 1, n + 1)))
    out = dict(gc=np.arange(0.25, 0.75, 0.05), quality=cut(x("quality"), 12))
    return out | (dict(insert=cut(x("insert"), 10)) if sets[0].paired else dict(length=cut(x("length"), 8)))


def apart(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.abs(a[ok] - b[ok]).mean()) if ok.any() else np.nan


def ties(profile, label="mimik"):
    """Distance between the curves of simulated and real runs, in units of the distance between two real runs."""
    gc, (real, ours) = windows(profile), names(profile, label)
    R, S = ([Set(profile, n) for n in x] for x in (real, ours))
    edges = bins(R)
    A, B = ([curves(s, edges, gc) for s in x] for x in (R, S))
    out = {}
    for k in A[0]:
        between = [apart(a[k], b[k]) for a, b in combinations(A, 2)]
        each = [np.nanmean([apart(b[k], a[k]) for a in A]) for b in B]
        unit = np.nanmean(between)
        out[k] = dict(real=float(unit), ours=float(np.nanmean(each)), ratio=float(np.nanmean(each) / unit) if unit > 0 else None, seeds=[float(x) for x in each],
                      curve=dict(real=[np.round(a[k], 4).tolist() for a in A], ours=np.round(np.nanmean([b[k] for b in B], 0), 4).tolist()))
    return dict(profile=profile, label=label, real=real, ours=ours, edges={k: v.tolist() for k, v in edges.items()}, rows=out)


INK, SOFT, GRID, REAL, OURS, OTHER = "#191919", "#666666", "#e4e4e4", "#257de0", "#f47230", "#00b894"


def panels(count, across=3, height=2.7):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.titlesize": 9, "axes.titlelocation": "left",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.solid_capstyle": "round"})
    down = -(-count // across)
    fig, axes = plt.subplots(down, across, figsize=(3.6 * across, height * down + 0.7), squeeze=False)
    for ax in axes.flat[count:]:
        ax.axis("off")
    return fig, axes.flat


def finish(fig, axes, title, kinds, path):
    import matplotlib.pyplot as plt
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=INK)
    fig.legend([plt.Line2D([], [], color=c, lw=2, ls=l) for _, c, l in kinds], [n for n, _, _ in kinds], loc="upper right", frameon=False, ncols=len(kinds), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.32 / fig.get_figheight()))
    fig.savefig(path, dpi=130, facecolor="white")
    plt.close(fig)
    print(path)


def line(ax, x, y, **k):
    """A curve over the bins that hold enough, with dots where few do."""
    ok = np.isfinite(y)
    ax.plot(x[:len(y)][ok], y[ok], marker="o" if ok.sum() < 6 else None, ms=4, **k)


KINDS = [("real run used for training", REAL, "-"), ("real run never used", REAL, (0, (3, 2))), ("simulated", OURS, "-")]


def plots(profile, label="mimik"):
    """Cumulative curves with their tails, and all relationships. One line for each run and each simulation."""
    real, ours = names(profile, label)
    sets = {n: Set(profile, n) for n in [*real, *ours[:4]]}
    look = lambda n: dict(color=OURS if n in ours else REAL, ls=(0, (3, 2)) if n.startswith("new-") else "-", lw=1.4, alpha=0.75)
    home, shown = HOME / profile, [t for t in TAILS if not (TAILS[t] == "length" and next(iter(sets.values())).paired)]
    fig, axes = panels(2 * len(shown), 4)
    for i, title in enumerate(shown):
        whole, tail = axes[2 * i], axes[2 * i + 1]
        low = BAD.get(title, 0.99) < 0.5
        every = {n: np.sort(getattr(s, TAILS[title])[np.isfinite(getattr(s, TAILS[title]))]) for n, s in sets.items()}
        for n, x in every.items():
            up = np.arange(1, len(x) + 1) / len(x)
            whole.plot(x, 100 * up, **look(n))
            tail.plot(x, 100 * (up if low else 1 - up + 1 / len(x)), **look(n))
        pool = np.concatenate([every[n] for n in real])
        whole.set(title=title, ylabel="reads up to here, %", xlim=np.quantile(pool, (0.001, 0.995)) if np.ptp(pool) else None)
        ends = np.quantile(pool, (0, 0.05) if low else (0.95, 1))
        tail.set(title=f"{'lowest' if low else 'highest'} 5%, enlarged", ylabel="reads beyond here, %", yscale="log", ylim=(100 / max(map(len, every.values())), 6), xlim=ends if ends[1] > ends[0] else None)
    finish(fig, axes, f"{profile}: whole distributions and their tails", KINDS, home / f"tails-{label}.png")

    d = json.loads((home / f"ties-{label}.json").read_text())
    order = sorted(d["rows"].items(), key=lambda x: -(x[1]["ratio"] or 0))
    fig, axes = panels(len(order))
    place = {"read quality and errors": ("quality", "mean quality of the read"), "GC and coverage": ("gc", "GC share of 1 kb"), "read length and errors": ("length", "read length"), "read length and quality": ("length", "read length"),
             "insert size and quality": ("insert", "insert size"), "insert size and adapter": ("insert", "insert size"), "insert size and errors": ("insert", "insert size"), "quality of mate 1 and mate 2": ("quality", "quality of mate 1")}
    plain = {"read position and errors": (np.arange(PARTS) + 0.5) * 100 / PARTS, "read position and quality": (np.arange(PARTS) + 0.5) * 100 / PARTS, "reported quality and errors": np.arange(12) * 5 + 2, "homopolymer length and indels": np.arange(2, RUN + 1), "errors in the worst 100 bases": np.array((1, 2, 3, 5, 8, 12, 20, 30))}
    axis = {"read position and errors": "position in the read, %", "read position and quality": "position in the read, %", "reported quality and errors": "reported quality", "homopolymer length and indels": "length of the run of equal bases", "errors in the worst 100 bases": "at least so many errors"}
    for ax, (k, r) in zip(axes, order):
        if k in place:
            e = np.array(d["edges"][place[k][0]])
            # The outermost bins reach to rare extremes, so they are drawn at their inner edge.
            x, name = np.concatenate([[e[1]], (e[2:-1] + e[1:-2]) / 2, [e[-2]]]) if len(e) > 3 else (e[1:] + e[:-1]) / 2, place[k][1]
        else:
            x, name = plain.get(k, np.arange(len(r["curve"]["ours"]))), axis.get(k, "")
        rate = "error" in k or "indel" in k
        value = lambda v: 2.0 ** np.array(v, float) if rate and k != "sequence context and errors" else np.array(v, float)
        if k == "sequence context and errors":
            mean = np.nanmean(np.array(r["curve"]["real"], float), 0)
            ax.plot(mean, r["curve"]["ours"], "o", ms=3.5, color=OURS, mec="white", mew=0.5)
            ends = [np.nanmin(mean), np.nanmax(mean)]
            ax.plot(ends, ends, color=SOFT, lw=1.2, ls=(0, (6, 4)))
            ax.set(title=f"{k} ({r['ratio']:.1f})", xlabel="real, log2 of the rate against the mean", ylabel="simulated")
            continue
        for n, v in zip(d["real"], r["curve"]["real"]):
            line(ax, x, value(v), **look(n))
        line(ax, x, value(r["curve"]["ours"]), color=OURS, lw=2.2)
        ax.set(title=f"{k} ({r['ratio']:.1f})" if r["ratio"] else k, xlabel=name, yscale="log" if rate else "linear")
        if "shared" in k:
            ax.set_xticks([0, 1], ["shared by both", "in one mate"])
    finish(fig, axes, f"{profile}: relationships (1 = as far apart as two real runs)", KINDS, home / f"ties-{label}.png")


def show(what, d):
    f = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.3g}" if abs(x) < 1000 else f"{x:,.0f}"
    if what == "spread":
        lines = ["| Property of a run | Real, mean (range) | Simulated, mean (range) | Spread, simulated / real | Mean off by, in real SDs |", "|---|---|---|---:|---:|"]
        lines += [f"| {k} | {f(r['real'][0])} ({f(r['real'][2])} to {f(r['real'][3])}) | {f(r['ours'][0])} ({f(r['ours'][2])} to {f(r['ours'][3])}) | {f(r['ratio'])} | {f(r['off'])} |" for k, r in d["rows"].items()]
        ratios = [r["ratio"] for r in d["rows"].values() if r["ratio"] is not None]
        return "\n".join([*lines, "", f"{len(d['real'])} real runs, {len(d['ours'])} simulations. Median spread, simulated / real: {np.median(ratios):.2f}"])
    if what == "ties":
        lines = ["| Relationship | Real against real | Simulated against real | Ratio |", "|---|---:|---:|---:|"]
        return "\n".join([*lines, *(f"| {k} | {f(r['real'])} | {f(r['ours'])} | {f(r['ratio'])} |" for k, r in sorted(d["rows"].items(), key=lambda x: -(x[1]["ratio"] or 0)))])
    if what == "told":
        lines = [f"| {d['profile']}, against {', '.join(d['runs'])} | sequence | quality | alignment | all |", "|---|---:|---:|---:|---:|"]
        return "\n".join([*lines, *(f"| {k} | " + " | ".join(f"{np.mean(v):.3f} ({min(v):.3f} to {max(v):.3f})" for v in x.values()) + " |" for k, x in d["rows"].items())])
    if what == "gaps":
        lines = [f"| Per million bases, of at least | {' | '.join(map(str, d['sizes']))} |", "|---|" + "---:|" * len(d["sizes"])]
        return "\n".join([*lines, *(f"| {title}, {n} | " + " | ".join(f"{x:.2f}" if x < 10 else f"{x:,.0f}" for x in v) + " |" for title, sets in d["rows"].items() for n, v in sets.items())])
    lines = ["| Property | Set | Reads | 1% | 5% | Median | 95% | 99% | Reads beyond 1% or 99% |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, sets in d["quantiles"].items():
        lines += [f"| {k} | {n} | {v['reads']} | " + " | ".join(f(x) for x in v["values"]) + f" | {v['beyond']} |" for n, v in sets.items()]
    lines += ["", "| Extreme reads | Limit | Set | Reads | Share of reads % | Share of all errors % |", "|---|---:|---|---:|---:|---:|"]
    for k, e in d["extreme"].items():
        lines += [f"| {k} | {f(e['limit'])} | {n} | {v['reads']} | {v['share']:.2f} | {v['errors']:.1f} |" for n, v in e["sets"].items()]
    return "\n".join(lines)


if __name__ == "__main__":
    what, profile, *rest = sys.argv[1:]
    if what == "plots":
        sys.exit(plots(profile, *rest))
    result = dict(spread=spread, tails=tails, ties=ties, gaps=gaps, told=told)[what](profile, *rest)
    (HOME / profile / f"{what}-{result['label']}.json").write_text(json.dumps(result))
    print(show(what, result))
