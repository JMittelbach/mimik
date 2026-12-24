"""Isoform and concentration recovery on SIRV-Set 3 with a matched simulated control."""

import csv
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from math import log2
from pathlib import Path
from statistics import NormalDist, mean, median
from tempfile import mkdtemp
from zipfile import ZipFile

import pysam
from scipy.stats import spearmanr

from acquire import DATA, acquire
from metrics import ADAPTERS, reads
from run import measure
from spikes import sheet
from transfer import sample

FRAGMENT = 250, 25  # Polyester defaults, also used for its effective lengths


def annotation(lines):
    """Exons per molecule in zero-based half-open coordinates. ERCC uses its gene ID."""
    exons, strand = defaultdict(list), {}
    for line in lines:
        f = line.split("\t")
        if len(f) < 9 or f[2] != "exon":
            continue
        gene, tx = (re.search(k + ' "([^"]+)"', f[8])[1] for k in ("gene_id", "transcript_id"))
        name = gene if gene.startswith("ERCC") else tx
        exons[name].append((int(f[3]) - 1, int(f[4])))
        if strand.setdefault(name, (f[0], f[6])) != (f[0], f[6]):
            raise ValueError(f"{name} spans contigs or strands")
    return {k: (*strand[k], sorted(v)) for k, v in exons.items()}


def spliced(sequence, strand, exons):
    dna = "".join(sequence[a:b] for a, b in exons)
    return dna if strand == "+" else dna.translate(str.maketrans("ACGT", "TGCA"))[::-1]


def informative(models):
    """Exonic positions covered by transcripts on exactly one strand."""
    strands = defaultdict(set)
    for contig, strand, exons in models.values():
        for a, b in exons:
            for p in range(a, b):
                strands[contig, p].add(strand)
    return {k: next(iter(v)) for k, v in strands.items() if len(v) == 1}


def recovery(expected, estimate):
    """Molar fractions within a module. Zeros are counted, never imputed or hidden."""
    a, b = sum(expected.values()), sum(estimate.get(k, 0) for k in expected)
    if not b:
        raise ValueError("no signal in module")
    folds = {k: log2(estimate[k] / b / (v / a)) for k, v in expected.items() if estimate.get(k, 0) > 0}
    result = dict(
        n=len(expected),
        zeros=sorted(set(expected) - set(folds)),
        median_abs_log2=median(map(abs, folds.values())),
        within_twofold=sum(abs(v) <= 1 for v in folds.values()) / len(expected),
        total_variation=sum(abs(estimate.get(k, 0) / b - v / a) for k, v in expected.items()) / 2,
        log2_folds=folds,
    )
    if len(set(expected.values())) > 1:
        keys = sorted(expected)
        result["rho"] = float(
            spearmanr([expected[k] for k in keys], [estimate.get(k, 0) for k in keys]).statistic
        )
    return result


def sampled(folder, source, limit=20000):
    """Per-base summaries on a uniform sample of complete pairs. Quantification uses all pairs."""
    with pysam.FastxFile(str(source[0])) as a, pysam.FastxFile(str(source[1])) as b:
        total, _, _, records = sample([a, b], True, limit)
    paths = [folder / f"sample{m}.txt" for m in (1, 2)]
    for path, mate in zip(paths, zip(*records)):
        path.write_text("".join(f"{r}\n" for r in mate))
    return dict(total_pairs=total, **reads(paths))


def trim(source, target):
    """Cut at the first exact Nextera motif and keep mates synchronised."""
    motif, cut, short = ADAPTERS["nextera"], 0, 0
    names = [open(p, "w") for p in target]
    try:
        with pysam.FastxFile(str(source[0])) as a, pysam.FastxFile(str(source[1])) as b:
            for pair in zip(a, b, strict=True):
                ends = [r.sequence.find(motif) for r in pair]
                ends = [len(r.sequence) if e < 0 else e for r, e in zip(pair, ends)]
                cut += any(e < len(r.sequence) for r, e in zip(pair, ends))
                if min(ends) < 31:  # shorter than one pseudoalignment k-mer
                    short += 1
                    continue
                for r, e, out in zip(pair, ends, names):
                    print(f"@{r.name}\n{r.sequence[:e]}\n+\n{r.quality[:e]}", file=out)
    finally:
        for out in names:
            out.close()
    return dict(adapter_pairs=cut, discarded_short_pairs=short)


def bodies(path, lengths):
    """R1 five-prime to three-prime midpoint deciles on single-isoform controls."""
    table = defaultdict(Counter)
    with pysam.AlignmentFile(str(path)) as sam:
        for r in sam:
            if (r.is_unmapped or r.is_secondary or r.is_supplementary or not r.is_read1
                    or r.mapping_quality < 20 or not r.reference_name.startswith("ERCC")):
                continue
            n = lengths[r.reference_name]
            table["<700" if n < 700 else "700+"][(r.reference_start + r.reference_end) * 5 // n] += 1
    return table


def genomic(path, sites):
    """Single pass over primary records. Identity uses NM, so skips never count as deletions."""
    counts, strands, support = Counter(), Counter(), Counter()
    with pysam.AlignmentFile(str(path)) as sam:
        for r in sam:
            if r.is_secondary or r.is_supplementary:
                continue
            counts["primary"] += 1
            if r.is_unmapped:
                counts["unmapped"] += 1
                continue
            pos = r.reference_start
            for op, n in r.cigartuples:
                if op == 3:
                    support[r.reference_name, pos, pos + n] += 1
                if op in (0, 1, 2, 7, 8):
                    counts["aligned"] += n
                if op == 4:
                    counts["soft_clip"] += n
                if op in (0, 2, 3, 7, 8):
                    pos += n
            counts["edits"] += r.get_tag("NM")
            if r.is_read1 and r.mapping_quality >= 20:
                strand = sites.get((r.reference_name, r.reference_start))
                if strand is None or sites.get((r.reference_name, r.reference_end - 1)) != strand:
                    strands["uninformative"] += 1
                else:
                    strands["forward" if (strand == "-") == r.is_reverse else "reverse"] += 1
    return counts, strands, support


def score(folder, files, models, truth, sites, env):
    fasta = files[0].endswith("fasta")
    junctions = {(c, a[1], b[0]) for c, _, ex in models.values() for a, b in zip(ex, ex[1:])}
    measure(folder, ["minimap2", "-t", "1", "-ax", "splice:sr", "../genome.fa", *files], "map.sam", "map")
    counts, strands, support = genomic(folder / "map.sam", sites)
    lengths = {k: sum(b - a for a, b in ex) for k, (_, _, ex) in models.items()}
    measure(folder, ["minimap2", "-t", "1", "-ax", "sr", "../tx.fa", *files], "tx.sam", "transcript")
    measure(folder, ["kallisto", "quant", "-t", "1", "-i", "../tx.idx", "-o", "kallisto", *files], "k.txt", "kallisto")
    cmd = ["rsem-calculate-expression", "--bowtie2", "--paired-end", "-p", "1", "--seed", "42", "--no-bam-output"]
    cost = measure(folder, [str(env / "bin" / cmd[0]), *cmd[1:], *(["--no-qualities"] if fasta else []),
                            *files, "../rsem", "rsem"], "rsem.txt", "rsem")
    estimates = {}
    with (folder / "kallisto/abundance.tsv").open() as f:
        estimates["kallisto"] = {r["target_id"]: float(r["tpm"]) for r in csv.DictReader(f, delimiter="\t")}
    with (folder / "rsem.isoforms.results").open() as f:
        estimates["rsem"] = {r["transcript_id"]: float(r["TPM"]) for r in csv.DictReader(f, delimiter="\t")}
    result = dict(
        name=folder.name, **sampled(folder, [folder / f for f in files]), counts=counts,
        identity=1 - counts["edits"] / counts["aligned"],
        orientation=strands, bodies=bodies(folder / "tx.sam", lengths),
        junctions=dict(annotated=len(junctions), novel_sites=len(set(support) - junctions),
                       novel_reads=sum(n for k, n in support.items() if k not in junctions),
                       known_reads=sum(n for k, n in support.items() if k in junctions),
                       recovered={t: sum(support.get(j, 0) >= t for j in junctions) for t in (1, 3, 10)}),
        rsem_cost=cost, quantification={})
    for method, values in estimates.items():
        gene_truth, gene_values = {}, Counter()
        for k, v in truth["SIRV"].items():
            g = models[k][0]
            gene_truth[g] = gene_truth.get(g, 0) + v
            gene_values[g] += values.get(k, 0)
        result["quantification"][method] = dict(
            isoform=recovery(truth["SIRV"], values), gene=recovery(gene_truth, gene_values),
            ercc=recovery(truth["ERCC"], values),
            sirv_molar_share=sum(values.get(k, 0) for k in truth["SIRV"]) / sum(values.values()))
    (folder / "sirv.json").write_text(json.dumps(result))
    return result


def effective(length):
    """Mean fragment start opportunities under the simulated size distribution."""
    d = NormalDist(*FRAGMENT)
    return mean(max(length - d.inv_cdf((i + 0.5) / 200) + 1, 1) for i in range(200))


def main():
    items = [i for i in acquire() if i.get("panel") == "sirv"]
    root = Path(mkdtemp(prefix="sirv-", dir="data"))
    print(root, flush=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent / "competitors"
    os.environ["PATH"] += os.pathsep + str(env / "bin")
    with ZipFile(DATA / "sirv.zip") as z:
        names = {Path(n).name: n for n in z.namelist()}
        (root / "genome.fa").write_bytes(z.read(names["SIRV_ERCC_multi-fasta_20210507.fasta"]))
        models = annotation(z.read(names["SIRV_ERCC_multi-fasta_20210507.gtf"]).decode().splitlines())
    with pysam.FastxFile(str(root / "genome.fa")) as f:
        genome = {r.name: r.sequence.upper() for r in f}
    tx = {k: spliced(genome[c], s, ex) for k, (c, s, ex) in models.items()}
    truth = dict(
        SIRV={r["C"]: float(r["U"]) for r in sheet(DATA / "sirv-input.xlsx", 2)
              if r.get("C", "").startswith("SIRV") and re.fullmatch(r"[\d.]+", r.get("U", ""))},
        ERCC={r["B"]: float(r["F"]) for r in sheet(DATA / "sirv-input.xlsx", 3) if r.get("B", "").startswith("ERCC-")})
    if set(truth["SIRV"]) | set(truth["ERCC"]) != set(tx) or [len(v) for v in truth.values()] != [69, 92]:
        raise ValueError("design and annotation disagree")
    (root / "tx.fa").write_text("".join(f">{k}\n{v}\n" for k, v in tx.items()))
    measure(root, ["kallisto", "index", "-i", "tx.idx", "tx.fa"], "index.txt", "index")
    measure(root, [str(env / "bin/rsem-prepare-reference"), "--bowtie2", "tx.fa", "rsem"], "rsem.txt", "rsem-index")
    sites = informative(models)
    everything = {**truth["SIRV"], **truth["ERCC"]}

    def real(run):
        folder = root / run
        folder.mkdir()
        source = [DATA / i["file"] for i in sorted((i for i in items if i["run"] == run), key=lambda i: i["mate"])]
        raw = sampled(folder, source)
        summary = trim(source, [folder / f"r{m}.fq" for m in (1, 2)])
        summary.update(raw_pairs=raw["total_pairs"], sampled_adapter_kits=raw["adapter_kits"], raw_q30=raw["q30"])
        return dict(source=summary, **score(folder, ["r1.fq", "r2.fq"], models, truth, sites, env))

    with ThreadPoolExecutor(2) as pool:  # stages are subprocesses, one thread each
        rows = list(pool.map(real, sorted({i["run"] for i in items})))
    pairs = min(r["total_pairs"] for r in rows)
    weights = {k: everything[k] * effective(len(tx[k])) for k in tx}

    def control(seed):
        folder = root / f"polyester-{seed}"
        folder.mkdir()
        counts = [round(pairs * weights[k] / sum(weights.values())) for k in tx]
        (folder / "counts.txt").write_text("\n".join(map(str, counts)) + "\n")
        measure(folder, ["Rscript", "-e", 'n=scan("counts.txt",quiet=TRUE);polyester::simulate_experiment_countmat('
                         f'fasta="../tx.fa",readmat=matrix(n,ncol=1),readlen=100,seed={seed})'], "g.txt", "generate")
        return dict(source=dict(requested_pairs=sum(counts), requested_zero=sum(c == 0 for c in counts)),
                         **score(folder, ["sample_01_1.fasta", "sample_01_2.fasta"], models, truth, sites, env))

    with ThreadPoolExecutor(2) as pool:
        rows.extend(pool.map(control, (11, 23)))
    (root / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print("\n" + r["name"], r["source"], "orientation", dict(r["orientation"]), "junctions", r["junctions"])
        print("  counts", {k: r["counts"][k] for k in ("primary", "unmapped", "soft_clip", "aligned")}, "identity", r["identity"])
        print("  bodies", {k: [v[i] for i in range(10)] for k, v in r["bodies"].items()})
        for m, q in r["quantification"].items():
            for level in ("isoform", "gene", "ercc"):
                v = q[level]
                print(" ", m, level, {k: (len(v[k]) if k == "zeros" else round(v[k], 3)) for k in
                                      ("n", "zeros", "median_abs_log2", "within_twofold", "total_variation", "rho") if k in v})
            print("  sirv share", round(q["sirv_molar_share"], 3))


if __name__ == "__main__":
    main()
