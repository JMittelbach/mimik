"""Independent checks for small development datasets."""

from collections import Counter, defaultdict
from itertools import zip_longest
from statistics import mean

import pysam
from context import Context, correlation, quantiles

# Exact transposase and ligation read-through motifs. A library uses one kit.
ADAPTERS = dict(truseq="AGATCGGAAGAGC", nextera="CTGTCTCTTATA")


def reads(paths):
    if len(paths) not in (1, 2):
        raise ValueError("supply one read stream or a pair")
    lengths, names = [], set()
    quality_hist, read_q, mate_q = Counter(), Counter(), defaultdict(Counter)
    lengths_hist = Counter()
    gc = canonical = 0
    cycles = defaultdict(lambda: [0, 0])
    sums = [0] * 6
    adapters = Counter(dict.fromkeys(ADAPTERS, 0))
    streams = [pysam.FastxFile(str(path)) for path in paths]
    try:
        for group in zip_longest(*streams):
            if any(record is None for record in group):
                raise ValueError("missing mate")
            if len(group) == 2 and (group[0].name.endswith("/2") or group[1].name.endswith("/1")):
                raise ValueError("mate order mismatch")
            name = group[0].name.removesuffix("/1") if len(group) == 2 else group[0].name
            if len(group) == 2 and group[1].name.removesuffix("/2") != name:
                raise ValueError("mate ID mismatch")
            if name in names:
                raise ValueError("duplicate ID")
            names.add(name)
            for mate, record in enumerate(group, 1):
                if not record.sequence or (
                    record.quality is not None and len(record.quality) != len(record.sequence)
                ):
                    raise ValueError("invalid sequence or quality length")
                for kit, motif in ADAPTERS.items():
                    adapters[kit] += motif in record.sequence
                n = len(record.sequence)
                lengths_hist[n] += 1
                gc += record.sequence.count("G") + record.sequence.count("C")
                canonical += sum(record.sequence.count(b) for b in "ACGT")
                total_q = 0
                prev = None
                for cycle, char in enumerate(record.quality or "", 1):
                    q = ord(char) - 33
                    if not 0 <= q <= 93:
                        raise ValueError("invalid Phred+33")
                    quality_hist[q] += 1
                    total_q += q
                    mate_q[mate][q] += 1
                    if len(group) == 2 or cycle <= 300:
                        entry = cycles[f"{mate}/{cycle}"]
                        entry[0] += q
                        entry[1] += 1
                    if prev is not None:
                        sums[0] += 1
                        sums[1] += prev
                        sums[2] += q
                        sums[3] += prev * prev
                        sums[4] += q * q
                        sums[5] += prev * q
                    prev = q
                if record.quality is not None:
                    read_q[round(total_q/n)] += 1
                lengths.append(n)
    finally:
        for stream in streams:
            stream.close()
    if not lengths:
        raise ValueError("empty input")
    bases = sum(lengths)
    cumulative = 0
    for length in sorted(lengths, reverse=True):
        cumulative += length
        if cumulative * 2 >= bases:
            break
    return dict(
        reads=len(lengths),
        bases=bases,
        n50=length,
        lengths=quantiles(lengths),
        length_counts=lengths_hist,
        gc_fraction=gc/canonical if canonical else None,
        qualities=quality_hist,
        read_phred=read_q,
        mate_phred=mate_q,
        mean_phred=sum(q*n for q,n in quality_hist.items())/sum(quality_hist.values()) if quality_hist else None,
        q30=sum(n for q,n in quality_hist.items() if q>=30)/sum(quality_hist.values()) if quality_hist else None,
        cycles=dict(cycles),
        adapter_hits=max(adapters.values()),
        adapter_kits=adapters,
        neighbour_r=correlation(sums),
    )


def mask_region(sequence, offset, intervals, variants, flank=5):
    """Local per-base status from absolute BED intervals and zero-based VCF REF spans."""
    status = bytearray(len(sequence))
    end=offset+len(sequence)
    for a,b in intervals:
        lo,hi=max(a,offset)-offset, min(b,end)-offset
        if lo<hi:
            status[lo:hi]=bytes([1])*(hi-lo)
    for start,ref in variants:
        stop=start+len(ref)
        lo,hi=max(offset,start),min(stop,end)
        if lo<hi and sequence[lo-offset:hi-offset] != ref[lo-start:hi-start]:
            raise ValueError(f"VCF REF mismatch at {start+1}")
        for p in range(max(offset,start-flank),min(end,stop+flank)):
            if status[p-offset]:
                if start<=p<stop:
                    status[p-offset]=2
                elif status[p-offset]!=2:
                    status[p-offset]=3
    return status


def alignments(path, reference, junctions=(), mask=None):
    counts, quality, errors = Counter(), Counter(), Counter()
    identities = []
    masked=defaultdict(lambda:[0,0])
    masked_quality=defaultdict(lambda:[0,0])
    masked_spectrum=Counter()
    masked_indels=Counter()
    masked_reads=Counter()
    identity_hist=Counter()
    recurrent_masked={}
    wrong={}
    junction_support=Counter()
    cycle_errors=defaultdict(lambda:[0,0])
    details = Context()
    # Include uncovered sequence in the denominator of each GC bin.
    bins, available, coverage = {}, Counter(), Counter()
    for name, sequence in reference.items():
        for start in range(0, len(sequence), 100):
            window = sequence[start : start + 100]
            gc = round(100 * (window.count("G") + window.count("C")) / len(window))
            bins[name, start // 100] = gc
            available[gc] += len(window)
    with pysam.AlignmentFile(str(path), "r") as sam:
        if any(len(reference.get(k,""))!=n for k,n in zip(sam.references,sam.lengths)):
            raise ValueError("SAM reference dictionary mismatch")
        for read in sam:
            if read.is_secondary or read.is_supplementary:
                counts["secondary_or_supplementary"] += 1
                counts["supplementary"] += read.is_supplementary
                counts["secondary"] += read.is_secondary
                continue
            counts["primary"] += 1
            if read.is_unmapped:
                counts["unmapped"] += 1
                continue
            counts["reverse"] += read.is_reverse
            counts["mapq0"] += read.mapping_quality == 0
            ref = reference[read.reference_name]
            seq, qual = read.query_sequence, read.query_qualities
            pos, q = read.reference_start, 0
            name=read.query_name
            chrom=read.reference_name
            if read.reference_end>len(ref):
                raise ValueError("alignment exceeds reference")
            confidence = None if mask is None else mask[chrom]
            unique = 20<=read.mapping_quality<255
            ops = Counter()
            before = masked["clean"][0] + sum(masked_indels.values()), masked["clean"][1]
            mate=2 if read.is_read2 else 1
            reverse=read.is_reverse
            hard = read.cigartuples[-1 if reverse else 0]
            offset=hard[1] if hard[0]==5 else 0
            for op, size in read.cigartuples:
                if op in (0, 7, 8):
                    for i in range(size):
                        p = pos + i
                        coverage[bins[read.reference_name, p // 100]] += 1
                        base = seq[q + i]
                        mismatch = base != ref[p]
                        ops["sub" if mismatch else "match"] += 1
                        cycle=offset+(len(seq)-q-i if reverse else q+i+1)
                        if cycle<=300:
                            entry=cycle_errors[mate,cycle]
                            entry[0]+=mismatch
                            entry[1]+=1
                        if qual is not None:
                            quality[qual[q + i]] += 1
                            errors[qual[q + i]] += mismatch
                        if confidence is not None:
                            if not unique:
                                category="low_or_unknown_mapq"
                            elif base not in "ACGT" or ref[p] not in "ACGT":
                                category="ambiguous"
                            else:
                                category=("outside","clean","variant","flank")[confidence[p]]
                            cell=masked[category]
                            cell[0]+=int(mismatch)
                            cell[1]+=1
                            if category=="clean":
                                masked_spectrum[ref[p]+base]+=1
                                if qual is not None:
                                    cell=masked_quality[qual[q+i]]
                                    cell[0]+=int(mismatch)
                                    cell[1]+=1
                                if mismatch:
                                    key=(chrom,p,base)
                                    if recurrent_masked.setdefault(key,name)!=name:
                                        recurrent_masked[key]=None
                        if mismatch:
                            key=(chrom,p,base)
                            if wrong.setdefault(key,name)!=name:
                                wrong[key]=None
                            if ref[p : p + 2] == ref[p] * 2 or (p and ref[p - 1] == ref[p]):
                                ops["run_sub"] += 1
                    pos += size
                    q += size
                elif op in (1, 4):
                    ops["ins" if op == 1 else "soft_clip"] += size
                    ops["large_indel"] += size * (op == 1 and size >= 50)
                    if op == 1 and unique and confidence is not None and 0 < pos < len(ref) and confidence[pos-1] == confidence[pos] == 1:
                        masked_indels[f"I{size}"] += 1
                    q += size
                elif op in (2, 3):
                    if op == 3:
                        known = (read.reference_name, pos, pos + size) in junctions
                        junction_support[f"{chrom}/{pos}/{pos+size}"]+=1
                        ops["known_skip" if known else "other_skip"] += 1
                    else:
                        ops["del"] += size
                        ops["large_indel"] += size * (size >= 50)
                        if unique and confidence is not None and all(c == 1 for c in confidence[pos:pos+size]):
                            masked_indels[f"D{size}"] += 1
                    pos += size
                elif op == 5:
                    ops["hard_clip"] += size
                else:
                    raise ValueError(f"unsupported CIGAR operation {op}")
            aligned = sum(ops[key] for key in ("match", "sub", "ins", "del"))
            if not aligned:
                raise ValueError("mapped record without aligned sequence")
            details.alignment(read, ref, ops, ops["match"] / aligned, confidence)
            if masked["clean"][1] > before[1]:
                masked_reads[masked["clean"][0] + sum(masked_indels.values()) - before[0]] += 1
            identities.append(ops["match"] / aligned)
            identity_hist[round(identities[-1]*10000)]+=1
            counts["perfect_full"]+=int(ops["match"]==aligned and not (ops["hard_clip"] or ops["soft_clip"] or read.has_tag("SA")))
            counts["clipped_reads"]+=bool(ops["hard_clip"] or ops["soft_clip"])
            counts["multi_junction"]+=ops["known_skip"]+ops["other_skip"]>=2
            counts.update(ops)
            counts["aligned"] += aligned
    return dict(
        details=details.result(reference),
        counts=counts,
        mean_identity=mean(identities) if identities else None,
        identity=counts["match"] / counts["aligned"] if identities else None,
        # Excludes insertions and deletions of at least 50 bp, which are mostly structural variation.
        small_event_identity=counts["match"] / (counts["aligned"] - counts["large_indel"]) if counts["match"] else None,
        identities=quantiles(identities),
        identity_basis_points=identity_hist,
        junction_support=junction_support,
        masked=dict(categories=dict(masked),quality=dict(masked_quality),spectrum=masked_spectrum,indels=masked_indels,errors_per_read=masked_reads,
                    recurrent=sum(x is None for x in recurrent_masked.values())) if mask is not None else None,
        recurrent=sum(x is None for x in wrong.values()),
        cycle_errors={f"{m}/{c}":v for (m,c),v in cycle_errors.items()},
        gc_depth={k: coverage[k] / n for k, n in available.items()},
        quality={k: (errors[k], n) for k, n in quality.items()},
    )
