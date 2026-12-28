"""The same amount of reads for every real run and every tool. Unequal amounts would show up as differences in quality."""

import gzip
import json
from collections import Counter

import pysam

SLACK = 0.03  # of the reads or bases asked for


def of(info, real=None):
    """What a panel asks from every tool: read length and pairs, or bases. Old panels took the bases of their first real run."""
    if info["preset"] == "sr":
        return dict(cycles=info["cycles"], pairs=info["pairs"])
    return dict(bases=info.get("target", {}).get("bases") or real["bases"])


def amount(paths):
    """Reads, bases and read lengths of FASTQ files."""
    lengths = Counter()
    for path in paths:
        with pysam.FastxFile(str(path)) as f:
            lengths.update(len(r.sequence) for r in f)
    return dict(reads=sum(lengths.values()), bases=sum(n * x for n, x in lengths.items()), length_counts=lengths)


def check(name, summary, wanted):
    """Refuses reads that are not what was asked for. A tool can write fewer or shorter reads and still exit zero."""
    lengths = {int(n): x for n, x in summary["length_counts"].items()}
    if "cycles" in wanted and set(lengths) != {wanted["cycles"]}:
        found = f"{min(lengths)} to {max(lengths)}" if len(lengths) > 1 else str(*lengths)
        raise ValueError(f"unmatched workload: {name} has reads of {found} bases instead of {wanted['cycles']}")
    found = dict(reads=summary["reads"], pairs=summary["reads"] / 2, bases=summary["bases"])
    for unit in found.keys() & wanted.keys():
        # Long-read tools stop after the read that reaches the total.
        slack = max(SLACK * wanted[unit], max(lengths) if unit == "bases" else 0)
        if abs(found[unit] - wanted[unit]) > slack:
            raise ValueError(f"unmatched workload: {name} has {found[unit]:.0f} {unit} instead of {wanted[unit]:.0f}")


def level(runs, most, paired, cap=None, share=0.5):
    """Cuts real runs to one amount, the most that all of them can give, up to `most` pairs or bases. Runs with less than this
    share of it are left out, and so are those of clearly shorter reads. `runs` holds lists of FASTQ records of one or two
    mates in random order. Tools cannot write more than `cap` bases per read. Returns the reads, the amount that every tool then
    has to write, and why runs were left out."""
    size = lambda record: len(record.split("\n", 2)[1])
    out, left, cycles = dict(runs), {}, None
    if paired:
        # The longest length that nine in ten pairs of a run have. Trimmed runs hold reads of several lengths.
        native = {r: sorted(min(map(size, x)) for x in reads)[len(reads) // 10] for r, reads in out.items()}
        longest = max(native.values())
        for r in [r for r in out if native[r] < 0.95 * longest]:
            left[r] = f"reads of {native[r]} bases where others have {longest}"
            del out[r]
        cycles = min([native[r] for r in out] + [cap] * bool(cap))
        out = {r: [x for x in reads if min(map(size, x)) >= cycles] for r, reads in out.items()}
    amount = {r: len(x) if paired else sum(size(y) for m in x for y in m) for r, x in out.items()}
    for r in [r for r in out if amount[r] < share * most]:
        left[r] = f"{amount[r]:,} {'pairs' if paired else 'bases'} where {most:,} are wanted"
        del out[r]
    if not out:
        raise ValueError(f"no run is large enough: {left}")
    target = min([most, *(amount[r] for r in out)])
    for r, reads in out.items():
        if paired:
            cut = lambda record: "\n".join(line[:cycles] if i % 2 else line for i, line in enumerate(record.split("\n")))
            out[r] = [tuple(map(cut, x)) for x in reads[:target]]
            continue
        n = total = 0
        while total < target:
            total += sum(map(size, reads[n]))
            n += 1
        out[r] = reads[:n]
    return out, dict(cycles=cycles, pairs=target) if paired else dict(bases=target), left


def uneven(rows, wanted):
    """Names of saved results that do not hold the amount asked for. Panels built before real runs were cut have some."""
    out = []
    for name, row in rows.items():
        try:
            check(name, row, wanted)
        except ValueError:
            out.append(name)
    return out


def genomic(model, cycles):
    """Share of the read bases that Mimik's depth counts. Adapters behind short fragments are not genome."""
    with gzip.open(model) as f:
        insert = json.load(f)["profile"]["insert"]
    pairs = list(enumerate(insert))[1:]
    return sum(min(size, cycles) * x for size, x in pairs) / cycles / sum(x for _, x in pairs)
