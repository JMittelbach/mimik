"""Orthogonal mapping, assembly and transcript abundance checks."""

import csv
import json
import re
from collections import Counter, defaultdict

import pysam
from metrics import alignments
from run import measure


def transcripts(parent, seq):
    spans, meta = defaultdict(list), {}
    for line in (parent / "genes.gtf").read_text().splitlines():
        fields = line.split("\t")
        if len(fields) < 9 or fields[2] != "exon":
            continue
        tx = re.search('transcript_id "([^"]+)"', fields[8])[1]
        gene = re.search('gene_id "([^"]+)"', fields[8])[1]
        spans[tx].append((int(fields[3]) - 11000001, int(fields[4]) - 11000000))
        meta[tx] = (gene, fields[6])
    junctions = set()
    with (parent / "tx.fa").open("w") as out:
        for tx, intervals in spans.items():
            intervals.sort()
            junctions.update(("chr", a[1], b[0]) for a, b in zip(intervals, intervals[1:]))
            if not all(0 <= a < b <= len(seq) for a, b in intervals):
                raise ValueError(f"exon outside reference for {tx}")
            dna = "".join(seq[a:b] for a, b in intervals)
            if meta[tx][1] == "-":
                dna = dna.translate(str.maketrans("ACGT", "TGCA"))[::-1]
            meta[tx] += (len(dna),)
            if len(dna) >= 500:
                print(f">{tx}\n{dna}", file=out)
    measure(parent, ["kallisto", "index", "-i", "tx.idx", "tx.fa"], "index.txt", "index")
    (parent / "meta.json").write_text(json.dumps(meta))
    return junctions


def polyester(folder, seed):
    command = [
        "Rscript",
        "-e",
        'n=length(Biostrings::readDNAStringSet("../tx.fa"));'
        "counts=rep(c(5,25,100,300),length.out=n);"
        'writeLines(as.character(counts),"requested.txt");'
        'polyester::simulate_experiment_countmat(fasta="../tx.fa",'
        f"readmat=matrix(counts,ncol=1),readlen=63,seed={seed})",
    ]
    measure(folder, command, "generate.txt", "generate")
    return ["sample_01_1.fasta", "sample_01_2.fasta"]


def quantify(folder, files):
    meta = json.loads((folder.parent / "meta.json").read_text())
    measure(
        folder,
        ["kallisto", "quant", "-t", "1", "-i", "../tx.idx", "-o", "quant", *files],
        "quant.txt",
        "quant",
    )
    genes, estimates = Counter(), {}
    with (folder / "quant/abundance.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            tx = row["target_id"]
            estimates[tx] = float(row["est_counts"])
            genes[meta[tx][0]] += estimates[tx]
    result = dict(genes=genes, estimates=estimates, **transcript_alignment(folder, files, meta))
    if (folder / "requested.txt").exists():
        requested = list(map(int, (folder / "requested.txt").read_text().split()))
        ids = [tx for tx in meta if meta[tx][2] >= 500]
        actual, deciles = Counter(), Counter()
        with pysam.FastxFile(str(folder / files[0])) as records:
            for read in records:
                tx = read.name.split(";")[0].split("/")[1]
                actual[tx] += 1
                start = int(read.name.split("mate1:")[1].split("-")[0])
                deciles[(start - 1) * 10 // meta[tx][2]] += 1
        errors = defaultdict(list)
        for tx in ids:
            errors[actual[tx]].append(abs(estimates[tx] - actual[tx]))
        result["mae_by_actual_count"] = {k: sum(v) / len(v) for k, v in errors.items()}
        result.update(
            requested=dict(zip(ids, requested, strict=True)), actual=actual, r1_deciles=deciles
        )
    if (folder / "out.sim.isoforms.results").exists():
        with (folder / "out.sim.isoforms.results").open() as stream:
            actual = {
                r["transcript_id"]: int(float(r["count"]))
                for r in csv.DictReader(stream, delimiter="\t")
            }
        result.update(
            actual=actual,
            input_tpm=1e6 / len(actual),
            mae=sum(abs(estimates[k] - v) for k, v in actual.items()) / len(actual),
        )
    (folder / "expression.json").write_text(json.dumps(result))


def assembly(folder, files, preset):
    with (folder / "reads.fq").open("wb") as out:
        for f in files:
            out.write((folder / f).read_bytes())
    measure(
        folder,
        [
            "minimap2",
            "-t",
            "2",
            "-x",
            "ava-ont" if preset == "map-ont" else "ava-pb",
            "reads.fq",
            "reads.fq",
        ],
        "overlaps.paf",
        "overlap",
    )
    measure(folder, ["miniasm", "-f", "reads.fq", "overlaps.paf"], "unitigs.gfa", "layout")
    lengths = []
    with (folder / "unitigs.fa").open("w") as out:
        for line in (folder / "unitigs.gfa").read_text().splitlines():
            if line.startswith("S\t"):
                _, name, seq, *_ = line.split()
                lengths.append(len(seq))
                print(f">{name}\n{seq}", file=out)
    cumulative, n50 = 0, None
    for length in sorted(lengths, reverse=True):
        cumulative += length
        if cumulative * 2 >= sum(lengths):
            n50 = length
            break
    measure(
        folder,
        ["minimap2", "-t", "2", "-cx", "asm20", "../ref.fa", "unitigs.fa"],
        "layout.paf",
        "placement",
    )
    (folder / "assembly.json").write_text(
        json.dumps(
            dict(
                lengths=lengths,
                n50=n50,
                **layout((folder/"layout.paf").read_text().splitlines(),sum(len(line) for line in (folder.parent/"ref.fa").read_text().splitlines() if not line.startswith(">"))),
            )
        )
    )


def remap(folder, files, ref, mask=None):
    measure(folder, ["bwa", "mem", "-t", "2", "../ref.fa", *files], "bwa.sam", "bwa")
    result = alignments(folder / "bwa.sam", ref, mask=mask)
    (folder / "bwa.json").write_text(json.dumps(result))


def transcript_alignment(folder, files, meta):
    """Report R1 deciles only for unique transcript placements."""
    measure(
        folder,
        ["minimap2", "-t", "2", "-ax", "sr", "--secondary=yes", "../tx.fa", *files],
        "tx.sam",
        "transcript",
    )
    flags, positions = Counter(), Counter()
    with pysam.AlignmentFile(str(folder / "tx.sam")) as stream:
        for record in stream:
            if not record.is_read1 or record.is_secondary or record.is_supplementary:
                continue
            if record.is_unmapped:
                flags["unmapped"] += 1
            elif record.mapping_quality < 20:
                flags["ambiguous"] += 1
            else:
                tx = record.reference_name
                flags["reverse" if record.is_reverse else "forward"] += 1
                positions[record.reference_start * 10 // meta[tx][2]] += 1
                if (folder / "requested.txt").exists():
                    source = record.query_name.split(";")[0].split("/")[1]
                    flags["wrong_transcript"] += tx != source
    return dict(orientation=flags, mapped_deciles=positions)

def layout(lines, reference_bases):
    """High-confidence PAF span union and strand/order conflicts."""
    pieces, spans = defaultdict(list), defaultdict(list)
    matches=columns=0
    for line in lines:
        f=line.split()
        if int(f[11])<20 or int(f[10])<1000 or int(f[9])<0.7*int(f[10]) or "tp:A:S" in f[12:]:
            continue
        matches+=int(f[9])
        columns+=int(f[10])
        spans[f[5]].append((int(f[7]),int(f[8])))
        pieces[f[0]].append((int(f[2]),int(f[3]),f[4],f[5],int(f[7])))
    covered=0
    for intervals in spans.values():
        end=0
        for a,b in sorted(intervals):
            covered+=max(0,b-max(end,a))
            end=max(b,end)
    conflicts=[]
    for name,blocks in pieces.items():
        blocks.sort()
        for a,b in zip(blocks,blocks[1:]):
            if a[1]<=b[0] and (a[2:4]!=b[2:4] or (b[4]-a[4])*(1 if a[2]=="+" else -1)<0):
                conflicts.append(name)
                break
    return dict(split_candidates=[k for k,v in pieces.items() if len(v)>1],
                order_conflicts=conflicts,reference_span_fraction=covered/reference_bases,
                aligned_identity=matches/columns if columns else None,columns=columns)
