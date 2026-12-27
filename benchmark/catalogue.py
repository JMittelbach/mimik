"""Which sequencing runs may serve for what, and why. manifest.json lists every run ever considered, with its part and all
reasons against it. The rules below are the only way to be refused, and none of them looks at how accurate a run is.

python benchmark/catalogue.py                 check the manifest and show how each platform is covered
python benchmark/catalogue.py measure RUN ..  read platform, amounts and adapters from the files of a run
python benchmark/catalogue.py damage FOLDER   damage of the DNA in every run of a set of read pairs
python benchmark/catalogue.py draw PROFILE N  draw N further runs at random from the public archive, one per study. With
                                              `keep` they enter the manifest, which can be done once. With `further`
                                              it looks among strains that the first draws did not ask for
"""

import csv
import hashlib
import io
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

FILE = Path(__file__).with_name("manifest.json")
PARTS = ("training", "validation", "calibration", "development", "final")
# Reads tell their instrument by their name and by the quality values it can write. Archive labels are sometimes wrong.
PLATFORMS = {
    "hiseq-2500": dict(instrument="HiSeq 2500", names=r"D00\d+|HISEQ\d*|H2Y\w+", values=None),
    "miseq": dict(instrument="MiSeq", names=r"M\d{5}|MISEQ\d*", values=None),
    "nextseq-2000": dict(instrument="NextSeq 2000", names=r"VH\d+", values=(2, 12, 26, 34)),
    "novaseq-6000": dict(instrument="NovaSeq 6000", names=r"A\d{5}", values=(2, 11, 25, 37)),
    "novaseq-x": dict(instrument="NovaSeq X", names=r"LH\d+", values=(2, 12, 24, 40)),
    "ont-r10-hac": dict(instrument="PromethION", names=r".*hac@v5\.0\.0", values=None),
    "ont-r10-sup": dict(instrument="PromethION", names=r".*sup@v5\.0\.0", values=None),
    "revio-hifi": dict(instrument="Revio", names=r"m84\d{3}", values=(3, 10, 17, 22, 27, 35, 40)),
    "sequel2-hifi": dict(instrument="Sequel II", names=r"m64\d{3}", values=None),
    "sequel2-hifi-20kb": dict(instrument="Sequel II", names=r"m64\d{3}", values=None),
}
NEEDED = ("run", "profile", "donor", "source", "licence", "part")
WISHED = ("library", "lab", "machine", "chemistry", "study", "history")
UNKNOWN = (None, "", "unknown")
LEAST = dict(pairs=20_000, bases=20_000_000)
# Letters that damage changes in the first mate, and so their complements in the second: oxidised G, and C that lost its amine.
DAMAGE = {"oxidised": ("G", "T"), "deaminated": ("C", "T")}


def verdict(row):
    """Reasons to refuse a run, and remarks that do not count against it."""
    seen, platform = row.get("seen", {}), PLATFORMS.get(row.get("profile"))
    against, remarks = list(row.get("against", [])), list(row.get("remarks", []))
    against += [f"{k} not known" for k in NEEDED if k != "part" and row.get(k) in UNKNOWN]
    missing = [k for k in WISHED if row.get(k) in UNKNOWN]
    if missing:
        remarks.append(f"not recorded: {', '.join(missing)}")
    if platform and seen.get("names") and not re.fullmatch(platform["names"], seen["names"]):
        against.append(f"reads named {seen['names']} do not come from a {platform['instrument']}")
    if platform and platform["values"] and seen.get("values") and not set(seen["values"]) <= set(platform["values"]):
        against.append(f"quality values {seen['values']} are not those of a {platform['instrument']}")
    if platform and not seen.get("names"):
        remarks.append("platform taken from the archive, reads kept no names")
    if seen.get("adapter", 0) >= 0.5:
        against.append(f"{seen['adapter']:.0%} of reads run into the adapter")
    if seen.get("damage", 0) >= 0.5 and row.get("part") not in ("calibration", "final"):  # the final test takes runs as they come
        against.append(f"{seen['damage']:.0%} of the confident errors are damage of the DNA, not of the machine")
    if seen.get("lengths", 1) > 1 and platform and platform["instrument"].split()[0] in ("MiSeq", "NovaSeq", "NextSeq", "HiSeq"):
        remarks.append(f"reads of {seen['lengths']} lengths, so adapters were cut before deposit")
    for key, least in LEAST.items():
        if key in seen and seen[key] < least:
            against.append(f"only {seen[key]:,} {key}")
    if row.get("changed"):
        against.append(f"changed after sequencing: {row['changed']}")
    return against, remarks


def ties(row):
    """What a run shares with others, from the strongest tie to the weakest."""
    known = lambda *keys: None if any(row.get(k) in UNKNOWN for k in keys) else tuple(row[k] for k in keys)
    return {"the same reads": row.get("same", row["run"]), "flow cell": known("flowcell"), "library": known("lab", "library"), "machine": known("machine"), "lab": known("lab"), "donor": known("donor")}


STRONG = ("the same reads", "flow cell", "library")


def shared(row, others):
    """Ties of one run to any of the others."""
    mine = ties(row)
    return [k for k, v in mine.items() if v is not None and any(ties(o)[k] == v for o in others)]


def check(rows):
    """All breaches of the rules. Runs of different parts may share a donor, a lab or a machine, which is reported, but never
    a library, a flow cell or reads. Validation and development runs that do carry `dependent`. They tell nothing about new
    libraries, and calibration and the final test may not have any."""
    out, seen = [], set()
    for row in rows:
        name = f"{row.get('profile')} {row.get('run')}"
        if name in seen:
            out.append(f"{name} is listed twice")
        seen.add(name)
        against, _ = verdict(row)
        if row.get("part") not in (*PARTS, "none"):
            out.append(f"{name} has no valid part")
        if against and row.get("part") != "none":
            out.append(f"{name} is used in spite of: {'; '.join(against)}")
        if not against and row.get("part") == "none" and not row.get("idle"):
            out.append(f"{name} is left out without a reason")
    groups = defaultdict(list)
    for row in rows:
        if row.get("part") in PARTS:
            groups[row["profile"]].append(row)
    for profile, members in groups.items():
        for row in members:
            others = [o for o in members if PARTS.index(o["part"]) < PARTS.index(row["part"])]
            strong = [t for t in shared(row, others) if t in STRONG]
            if strong and not row.get("dependent"):
                out.append(f"{profile} {row['run']} for {row['part']} shares {', '.join(strong)} with earlier parts")
            if row.get("dependent") and (not strong or row["part"] not in ("validation", "development")):
                out.append(f"{profile} {row['run']} is wrongly marked as dependent")
    return out


def tests(rows, profile):
    """Runs that may judge a platform before the final test: neither learned from nor tied to what was."""
    return [r["run"] for r in rows if r["profile"] == profile and r["part"] == "development" and not r.get("dependent")]


def trained(rows, root):
    """Runs that a training set holds but the manifest does not give to training, or not to validation."""
    out = []
    for folder in sorted(p for p in root.iterdir() if p.name in PLATFORMS and (p / "runs.json").exists()):
        table = json.loads((folder / "runs.json").read_text())
        held = {p: set(table.get(p, {})) for p in ("train", "valid")} if "train" in table else dict(train=set(table), valid=set())
        for split, part in (("train", "training"), ("valid", "validation")):
            listed = {r.get("flowcell", r["run"]) for r in rows if r["profile"] == folder.name and r["part"] == part} | {r["run"] for r in rows if r["profile"] == folder.name and r["part"] == part}
            out += [f"{folder.name} {split} set holds {run}, which the manifest does not give to {part}" for run in sorted(held[split] - listed)]
    return out


def measure(run):
    """Facts from the reads themselves."""
    import pysam
    names, values, lengths, adapter, n, bases = Counter(), Counter(), Counter(), 0, 0, 0
    with pysam.FastxFile(f"data/haploid/{run}_1.fastq") as f:
        for r in f:
            n += 1
            bases += len(r.sequence)
            parts = f"{r.name} {r.comment or ''}".split()
            names[next((p.split(":")[0].lstrip("@") for p in parts if p.count(":") >= 4), "")] += 1
            if n % 20 == 0:
                values.update(r.get_quality_array())
                lengths[len(r.sequence)] += 1
                adapter += "AGATCGGAAGAGC" in r.sequence or "CTGTCTCTTATA" in r.sequence
    name = names.most_common(1)[0][0]
    return dict(pairs=n, names=name or None, values=sorted(values) if len(values) < 12 else None, lengths=len(lengths), cycles=max(lengths), adapter=round(adapter / sum(lengths.values()), 3))


def damage(reads, ref, least=30):
    """Share of the confident errors that come from damaged DNA. Damage sits on one strand of a molecule, so the first mate shows
    G as T and the second C as A. The machine does not know which mate it reads, so its errors show the opposite as often. Only
    the excess counts, however many errors there are."""
    flip, letters, errors = str.maketrans("ACGT", "TGCA"), Counter(), Counter()
    for r in reads:
        if r.flag & 0xF04 or not r.is_paired or r.mapping_quality < 20:
            continue
        dna, seq, q, back = ref[r.reference_name], r.query_sequence, r.query_qualities, r.is_reverse != r.is_read2
        for i, j in r.get_aligned_pairs(matches_only=True):
            if q[i] >= least and dna[j] != "N":
                a, b = (dna[j].translate(flip), seq[i].translate(flip)) if back else (dna[j], seq[i])  # as the first mate would show it
                letters[a] += 1
                errors[a, b] += a != b
    excess = 0
    for a, b in DAMAGE.values():
        x, y = a.translate(flip), b.translate(flip)
        excess += max(0, errors[a, b] - errors[x, y] * letters[a] / max(1, letters[x]))
    return excess / max(1, sum(errors.values()))


ARCHIVE = "https://www.ebi.ac.uk/ena/portal/api/search"
FIELDS = "run_accession,study_accession,tax_id,sample_accession,instrument_model,library_name,library_selection,library_construction_protocol,center_name,scientific_name,strain,read_count,base_count,first_public"
# Haploid or fully inbred strains with a complete reference, so every difference is an error.
STRAINS = {511145: "U00096.3", 83333: "U00096.3", 559292: "R64-1-1", 208964: "AE004091.2", 83332: "AL123456.3", 316435: "CP022686.1", 284812: "ASM294v2", 224308: "AL009126.3",
           93061: "CP000253.1", 99287: "AE006468.2", 160488: "AE015451.2", 469008: "CP001509.3", 565050: "CP001340.1"}
# Further ones, for a platform whose independent runs are all given out. They serve for training only.
FURTHER = {679895: "CP009273.1", 316407: "AP009048.1", 413997: "CP000819.1", 243277: "GCF_000006745.1", 169963: "AL591824.1", 367830: "CP000255.1", 246196: "CP000480.1", 208963: "CP000438.1", 192222: "AL111168.1",
           85962: "AE000511.1", 171101: "AE007317.1", 170187: "AE005672.3", 373153: "CP000410.2", 300852: "GCF_000091545.1", 243230: "GCF_000008565.1", 1140: "CP000100.1", 1148: "BA000022.2", 100226: "AL645882.2",
           272634: "U00089.2", 226186: "AE015928.1"}
FURTHER_NAMED = {(562, "BW25113"): "CP009273.1", (562, "W3110"): "AP009048.1", (562, "REL606"): "CP000819.1", (666, "N16961"): "GCF_000006745.1", (1639, "EGD-e"): "AL591824.1", (1280, "USA300"): "CP000255.1",
                 (1772, "155"): "CP000480.1", (287, "PA14"): "CP000438.1", (197, "11168"): "AL111168.1", (210, "26695"): "AE000511.1", (1313, "TIGR4"): "AE005672.3", (1313, "D39"): "CP000410.2",
                 (1902, "A3(2)"): "AL645882.2", (818, "5482"): "AE015928.1", (1148, "6803"): "BA000022.2"}
# Many runs are filed under the species, with the strain in a field of its own.
NAMED = {(562, "MG1655"): "U00096.3", (562, "Nissle"): "CP022686.1", (562, "BL21(DE3)"): "CP001509.3", (287, "PAO1"): "AE004091.2", (1773, "H37Rv"): "AL123456.3", (4932, "S288C"): "R64-1-1",
         (4896, "972"): "ASM294v2", (1423, "168"): "AL009126.3", (1280, "NCTC 8325"): "CP000253.1", (28901, "LT2"): "AE006468.2", (303, "KT2440"): "AE015451.2", (155892, "NA1000"): "CP001340.1"}
MODELS = {"miseq": ("Illumina MiSeq",), "nextseq-2000": ("NextSeq 2000",), "novaseq-x": ("Illumina NovaSeq X", "Illumina NovaSeq X Plus"),
          "novaseq-6000": ("Illumina NovaSeq 6000",), "hiseq-2500": ("Illumina HiSeq 2500",)}
CYCLES = {"miseq": (290, 305), "nextseq-2000": (149, 152), "novaseq-x": (149, 152), "novaseq-6000": (149, 152), "hiseq-2500": (245, 252)}


def lab(row):
    """The laboratory as far as the archive tells. Many entries hold only the number of a submission. The Joint Genome Institute
    leaves the field empty and files every library as a study of its own, under a code of four or five capitals."""
    centre = row.get("center_name", "").strip()
    if centre and not re.fullmatch(r"SUB\d+", centre):
        return centre.lower()
    return "jgi" if not centre and re.fullmatch(r"[A-Z]{4,5}", row.get("library_name", "")) else None


def order(rows, seed):
    """Runs in random order, none of which shares study, laboratory or day of release with an earlier one. The hash of a name
    does not change when the archive grows."""
    rank = lambda x: hashlib.sha256(f"{seed}:{x}".encode()).hexdigest()
    taken, out = set(), []
    for r in sorted(rows, key=lambda r: (rank(r["study_accession"]), rank(r["run_accession"]))):
        keys = {("study", r["study_accession"]), ("lab", lab(r)), ("day", r.get("first_public"))} - {("lab", None), ("day", None), ("day", "")}
        if not keys & taken:
            taken |= keys
            out.append(r)
    return out


def reference(row):
    """Reference of the strain that the archive names."""
    if not row["tax_id"].isdigit():  # empty, or a mixture
        return None
    return {**STRAINS, **FURTHER}.get(int(row["tax_id"])) or next((r for (t, s), r in {**NAMED, **FURTHER_NAMED}.items() if str(t) == row["tax_id"] and s.lower() in row["strain"].lower()), None)


def eligible(row, profile):
    """Whether the archive record alone allows a run. Read length follows from its counts."""
    pairs, bases = int(row["read_count"] or 0), int(row["base_count"] or 0)
    if not reference(row):
        return "no reference of the strain"
    if pairs < 300_000:
        return "too few reads"
    lo, hi = CYCLES[profile]
    if not lo <= bases / pairs / 2 <= hi:
        return f"reads of {bases / pairs / 2:.0f} bases"
    if row["library_selection"] not in ("RANDOM", "PCR", "RANDOM PCR", "size fractionation", "unspecified"):
        return f"selection {row['library_selection']}"
    return None


def draw(profile, wanted, seed="mimik-1", known=(), strains=STRAINS, named=NAMED):
    """Runs at random among all that fit, no matter how good they are. Returns them and the number refused for each reason."""
    models, strains = " OR ".join(f'instrument_model="{m}"' for m in MODELS[profile]), " OR ".join([f"tax_eq({t})" for t in strains] + [f'(tax_eq({t}) AND strain="*{s}*")' for t, s in named])
    query = dict(result="read_run", format="tsv", limit=0, fields=FIELDS, query=f'({models}) AND ({strains}) AND library_strategy="WGS" AND library_layout="PAIRED"')
    ask = urllib.request.Request(f"{ARCHIVE}?{urllib.parse.urlencode(query)}", headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(ask, timeout=120) as reply:
        found = list(csv.DictReader(io.StringIO(reply.read().decode()), delimiter="\t"))
    refused, good = Counter(), []
    for row in found:
        why = "study already used" if row["study_accession"] in known else eligible(row, profile)
        refused.update([re.sub(r"\d+", "N", why)] if why else [])
        good += [row] * (not why)
    return order(good, seed)[:wanted], dict(found=len(found), fit=len(good), studies=len({r["study_accession"] for r in good}), independent=len(order(good, seed)), refused=dict(refused.most_common()))


def share(found, each=12, most=48):
    """Parts of drawn runs by their random rank, settled before a single read is seen. Runs are compared on one genome only, and
    many genomes with few runs prove little (fidelity.py power). So the most common genomes give up to six pairs of a calibration
    and a final run each, until there are twelve pairs. The rest may train."""
    part, pairs = {}, 0
    for genome, _ in Counter(map(reference, found)).most_common():
        mine = [r["run_accession"] for r in found if reference(r) == genome]
        for a, b in list(zip(mine[::2], mine[1::2]))[:min(6, each - pairs)]:
            part[a], part[b], pairs = "calibration", "final", pairs + 1
    rows = [[r["run_accession"], r["study_accession"], reference(r), part.get(r["run_accession"], "training"), lab(r), int(r["read_count"])] for r in found]
    drawn = [r for r in rows if r[3] != "training"]
    return drawn + [r for r in rows if r[3] == "training"][:most - len(drawn)]


def check_draws(draws, rows):
    """A study may serve only one part, and none that is already in use. A laboratory gives one run to a platform. A drawn run that
    has been read is listed among `rows` too, and serves for what it was drawn for or for nothing."""
    drawn = {r[0]: r[3] for d in draws.values() for r in d["runs"]}
    used = {r["study"]: "in use" for r in rows if r.get("study") and r["run"] not in drawn}
    out = [f"{r['run']} was drawn for {drawn[r['run']]} and serves for {r['part']}" for r in rows if r["run"] in drawn and r["part"] not in (drawn[r["run"]], "none")]
    for profile, d in draws.items():
        labs = Counter(r[4] for r in d["runs"] if r[4])
        out += [f"{n} runs of {profile} come from {name}" for name, n in labs.items() if n > 1]
        for run, study, _, part, *_ in d["runs"]:
            if used.setdefault(study, f"{part} of {profile}") != f"{part} of {profile}":
                out.append(f"{run} of {study} for {part} of {profile}, but the study is {used[study]}")
        genomes = [Counter(r[2] for r in d["runs"] if r[3] == p) for p in ("calibration", "final")]
        out += [f"calibration and final runs of {profile} are of different genomes"] * (genomes[0] != genomes[1])
    return out


def show(rows):
    lines = ["| Platform | Training | Validation (tied to training) | Development (tied to training) | Calibration | Final, sealed | Not used |", "|---|---:|---:|---:|---:|---:|---:|"]
    for profile in PLATFORMS:
        mine = [r for r in rows if r["profile"] == profile]
        count = lambda part, **has: sum(r["part"] == part and all(bool(r.get(k)) == v for k, v in has.items()) for r in mine)
        both = lambda part: f"{count(part)} ({count(part, dependent=True)})"
        lines.append(f"| {profile} | {count('training')} | {both('validation')} | {both('development')} | {count('calibration')} | {count('final')} | {count('none')} |")
    lines += ["", "| Platform | Run that judges | Shares with the training runs |", "|---|---|---|"]
    for r in rows:
        if r["part"] in ("validation", "development", "final") and r["profile"] in PLATFORMS:
            ties_ = shared(r, [o for o in rows if o["profile"] == r["profile"] and o["part"] == "training"])
            lines.append(f"| {r['profile']} | {r['run']} ({r['part']}) | {', '.join(ties_) or 'nothing known'} |")
    lines += ["", "| Platform | Refused run | Why |", "|---|---|---|"]
    lines += [f"| {r['profile']} | {r['run']} | {'; '.join(verdict(r)[0]) or r.get('idle')} |" for r in rows if r["part"] == "none"]
    return "\n".join(lines)


def save(book):
    lines = lambda items, pad: ",\n".join(pad + json.dumps(x, ensure_ascii=False) for x in items)
    head = ",\n".join(f" {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in book.items() if k not in ("runs", "draws"))
    draws = ",\n".join(f"  {json.dumps(p)}: {json.dumps({k: v for k, v in d.items() if k != 'runs'}, ensure_ascii=False)[:-1]}, \"runs\": [\n{lines(d['runs'], '   ')}\n  ]}}" for p, d in book.get("draws", {}).items())
    FILE.write_text(f'{{\n{head},\n "draws": {{\n{draws}\n }},\n "runs": [\n{lines(book["runs"], "  ")}\n ]\n}}\n')


def main():
    book = json.loads(FILE.read_text())
    rows = book["runs"]
    if sys.argv[1:2] == ["measure"]:
        for run in sys.argv[2:]:
            print(run, json.dumps(measure(run)))
    elif sys.argv[1:2] == ["damage"]:
        import pysam
        home = Path(sys.argv[2])
        with pysam.FastaFile(str(home / "masked.fa")) as f:
            ref = {n: f.fetch(n).upper() for n in f.references}
        cells = json.loads((home / "cells.json").read_text()) if (home / "cells.json").exists() else {}
        for bam in sorted(home.glob("*.bam")):
            runs = defaultdict(list)
            for r in pysam.AlignmentFile(str(bam)):
                name = cells.get(r.query_name) or (r.query_name.split(":")[2] if r.query_name.count(":") > 4 else r.query_name.split(".")[0])
                if len(runs[name]) < 30_000:
                    runs[name].append(r)
            for name, reads in sorted(runs.items()):
                print(bam.stem, name, len(reads), f"{damage(reads, ref):.3f}", flush=True)
    elif sys.argv[1:2] == ["draw"]:
        taken, further = {r[1] for d in book.get("draws", {}).values() for r in d["runs"]}, dict(strains=FURTHER, named=FURTHER_NAMED)
        got, counts = draw(sys.argv[2], int(sys.argv[3]), known={r.get("study") for r in rows} | (taken if "further" in sys.argv else set()), **(further if "further" in sys.argv else {}))
        if sys.argv[4:] == ["keep"]:
            if sys.argv[2] in book.setdefault("draws", {}):
                raise SystemExit("Already drawn. Drawing again until the runs look good would not be random")
            book["draws"][sys.argv[2]] = dict(seed="mimik-1", date=time.strftime("%Y-%m-%d"), **counts, runs=share([r for r in got if r["study_accession"] not in taken]))
            save(book)
        print(json.dumps(counts))
        for r in got:
            print(r["run_accession"], r["study_accession"], reference(r), r["center_name"], r["scientific_name"], r["strain"], r["read_count"], r["first_public"], sep="\t")
    else:
        from regions import ROOT
        breaches = check(rows) + check_draws(book.get("draws", {}), rows) + (trained(rows, ROOT) if ROOT.exists() else [])
        print(show(rows), "", *breaches, sep="\n")
        raise SystemExit(bool(breaches))


if __name__ == "__main__":
    main()
