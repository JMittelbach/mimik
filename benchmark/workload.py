"""The same amount of reads for every tool. Unequal amounts would show up as differences in quality."""

import gzip
import json
from collections import Counter

import pysam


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
        slack = max(0.02 * wanted[unit], max(lengths) if unit == "bases" else 0)
        if abs(found[unit] - wanted[unit]) > slack:
            raise ValueError(f"unmatched workload: {name} has {found[unit]:.0f} {unit} instead of {wanted[unit]:.0f}")


def genomic(model, cycles):
    """Share of the read bases that Mimik's depth counts. Adapters behind short fragments are not genome."""
    with gzip.open(model) as f:
        insert = json.load(f)["profile"]["insert"]
    pairs = list(enumerate(insert))[1:]
    return sum(min(size, cycles) * x for size, x in pairs) / cycles / sum(x for _, x in pairs)
