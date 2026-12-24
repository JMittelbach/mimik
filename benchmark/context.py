"""Small-sample diagnostics for mapped sequence and library structure."""

import re
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, pstdev


def quantiles(values):
    ordered = sorted(values)
    return (
        {str(p): ordered[round((len(ordered) - 1) * p / 100)] for p in (0, 1, 10, 50, 90, 99, 100)}
        if ordered
        else {}
    )


def correlation(s):
    n, x, y, xx, yy, xy = s
    den = (n * xx - x * x) * (n * yy - y * y)
    return (n * xy - x * y) / sqrt(den) if den > 0 else None


class Context:
    def __init__(self):
        self.spectrum = Counter()
        self.context = Counter()
        self.indels = Counter()
        self.gaps = Counter()
        self.blocks = Counter()
        self.depth = Counter()
        self.runs = Counter()
        self.loci = defaultdict(set)
        self.pairs = Counter()
        self.mates = {}
        self.flags = Counter()
        self.inserts = []
        self.by_length = defaultdict(list)
        self.joint = defaultdict(list)
        self.by_quality = defaultdict(list)

    def alignment(self, read, ref, ops, identity, mask=None):
        chrom = read.reference_name
        query = read.query_sequence
        self.by_length[len(query).bit_length() - 1].append(identity)
        if read.query_qualities is not None:
            quality = round(sum(read.query_qualities) / len(query))
            self.by_quality[quality].append(identity)
            self.joint[f"{len(query).bit_length()-1}/{quality}"].append(identity)
        self.flags["near_perfect_aligned"] += int(identity >= 0.99)
        self.flags["perfect_aligned"] += int(identity == 1)
        self.flags["split_alignment"] += read.has_tag("SA")
        if read.is_read1 and read.is_proper_pair:
            length = abs(read.template_length)
            self.inserts.append(length)
            self.pairs[chrom, min(read.reference_start, read.next_reference_start), length] += 1
            self.flags["short_insert"] += length < len(query)
        if read.is_proper_pair:
            if read.query_name in self.mates:
                start, end = self.mates.pop(read.query_name)
                self.flags["overlap"] += max(start, read.reference_start) < min(
                    end, read.reference_end
                )
            else:
                self.mates[read.query_name] = read.reference_start, read.reference_end
        previous = None
        q, pos = 0, read.reference_start
        # A reference-to-query map lets flanking anchors include inserted bases.
        anchors = {}
        for op, size in read.cigartuples:
            if op in (0, 7, 8):
                for i in range(size):
                    p = pos + i
                    a, b = ref[p], query[q + i]
                    anchors[p] = q + i
                    self.spectrum[a + b] += 1
                    self.depth[chrom, p // 100] += 1
                    key = f"{chrom}/{p // 10000}"
                    self.blocks[key, "aligned"] += 1
                    if p and p + 1 < len(ref) and (mask is None or mask[p] == 1):
                        self.context[ref[p - 1 : p + 2], a != b] += 1
                    if a != b:
                        self.blocks[key, "error"] += 1
                        if previous is not None:
                            self.gaps[p - previous] += 1
                        previous = p
            elif op in (1, 2):
                self.indels["ID"[op - 1] + str(size)] += 1
                if previous is not None:
                    self.gaps[pos - previous] += 1
                previous = pos
            elif op == 3:
                previous = None
                anchors.clear()
            if op in (0, 1, 4, 7, 8):
                q += size
            if op in (0, 2, 3, 7, 8):
                pos += size
        if not ops["known_skip"] and not ops["other_skip"]:
            self.repeats(chrom, ref, query, anchors, read.reference_start, pos, mask)

    def repeats(self, chrom, ref, query, anchors, start, end, mask):
        for m in re.finditer(r"([ACGT])\1{2,}|([ACGT])(?!\2)([ACGT])(?:\2\3){2,}", ref[start:end]):
            left, right = start + m.start() - 1, start + m.end()
            if left not in anchors or right not in anchors:
                continue
            # Where truth exists, a repeat near a known variant says nothing about sequencing.
            if mask is not None and any(c != 1 for c in mask[left:right + 1]):
                continue
            if query[anchors[left]] != ref[left] or query[anchors[right]] != ref[right]:
                continue
            unit = m[1] or m[2] + m[3]
            expected = len(m[0]) // len(unit)
            seq = query[anchors[left] + 1 : anchors[right]]
            count = len(seq) // len(unit)
            observed = count if seq == unit * count else "interrupted"
            key = f"{unit}/{expected}"
            self.runs[key, observed] += 1
            self.loci[key].add((chrom, left + 1))

    def result(self, reference):
        by_size = {}
        for width in (100, 1000, 10000):
            windows = []
            for chrom, seq in reference.items():
                for p in range(0, len(seq), width):
                    total = sum(self.depth[chrom, i // 100] for i in range(p, p + width, 100))
                    windows.append(total / min(width, len(seq) - p))
            by_size[width] = dict(n=len(windows), mean=mean(windows), sd=pstdev(windows))
        direction=Counter()
        lengths, wrong = Counter(), Counter()
        for (key, obs), n in self.runs.items():
            unit, expected = key.split("/")
            if len(unit) == 1:
                change = "interrupted" if isinstance(obs,str) else "over" if obs>int(expected) else "under" if obs<int(expected) else "exact"
                direction[f"{key}/{change}"]+=n
                lengths[expected] += n
                wrong[expected] += n * (obs != int(expected))

        def flatten(table):
            return {f"{a}/{b}": n for (a, b), n in table.items()}

        def summary(groups):
            return {k: [len(v), mean(v)] for k, v in groups.items()}

        return dict(
            spectrum=self.spectrum,
            substitution_rates={a+b:[self.spectrum[a+b],sum(self.spectrum[a+c] for c in "ACGT")] for a in "ACGT" for b in "ACGT" if a!=b},
            run_direction=direction,
            joint_identity=summary(self.joint),
            context=flatten(self.context),
            indels=self.indels,
            spacing=self.gaps,
            clustered=sum(n for g, n in self.gaps.items() if g <= 5),
            blocks=flatten(self.blocks),
            depth=by_size,
            runs=flatten(self.runs),
            distinct_loci={k: len(v) for k, v in self.loci.items()},
            run_error=sum(wrong.values()) / sum(lengths.values()) if lengths else None,
            balanced_run_error=mean(wrong[k] / n for k, n in lengths.items()) if lengths else None,
            flags=self.flags,
            insert=quantiles(self.inserts),
            coordinate_duplicates=sum(n - 1 for n in self.pairs.values()),
            length_identity=summary(self.by_length),
            quality_identity=summary(self.by_quality),
        )
