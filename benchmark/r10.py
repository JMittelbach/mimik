"""Measure paired R10.4.1 basecalls without pooling flowcells or genomic regions."""

import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import median
from tempfile import mkdtemp

import pysam
from acquire import DATA, acquire
from development import evaluate, hg_mask
from metrics import alignments
from run import measure


def molecules(path, mode, flow):
    """Keep the original molecule key and count eligibility before intersection."""
    groups = {m: {} for m in (5, 15, 35, 55)}
    excluded = Counter()
    seen = set()
    with pysam.AlignmentFile(path) as bam:
        if bam.get_reference_length("chr20") != 64444167:
            raise ValueError("unexpected chromosome 20 length")
        for record in bam:
            if record.is_unmapped or record.is_secondary or record.is_supplementary:
                excluded["not_primary_mapped"] += 1
                continue
            if mode+"@v5.0.0" not in record.get_tag("RG"):
                raise ValueError(f"{flow} unexpected basecaller")
            if record.query_name in seen:
                excluded["duplicate_id"]+=1
                continue
            seen.add(record.query_name)
            if record.query_qualities is None:
                excluded["no_quality"]+=1
                continue
            for m, group in groups.items():
                lo=m*1000000
                if record.reference_start < lo+100000 and record.reference_end > lo:
                    group[record.query_name] = record
                    break
            else:
                raise ValueError("regional selection mismatch")
    return groups,excluded


def select(hac, sup, n=100):
    common = hac.keys() & sup.keys()
    names=sorted(common,key=lambda x:hashlib.sha256(("42/"+x).encode()).digest())[:n]
    return names,dict(hac_only=len(hac)-len(common),sup_only=len(sup)-len(common),
                     shared=len(common),sampled=len(names))


def primary_identity(path):
    # Independent check on pooled identity using NM rather than sequence comparison.
    ids={}
    with pysam.AlignmentFile(path) as stream:
        for record in stream:
            if record.is_secondary or record.is_supplementary or record.is_unmapped:
                continue
            counts=record.get_cigar_stats()[0]
            denominator=sum(counts[i] for i in (0,1,2,7,8))
            ids[record.query_name]=(denominator-record.get_tag("NM"),denominator)
    return ids


def main():
    items = [i for i in acquire() if i.get("panel")=="r10"]
    root=Path(mkdtemp(prefix="r10-",dir="data"))
    print(root,flush=True)
    for flow in sorted({i["flowcell"] for i in items}):
        calls={}; exclusions={}
        for i in items:
            if i["flowcell"]==flow:
                mode=i["mode"]
                calls[mode],exclusions[mode]=molecules(DATA/i["file"],mode,flow)
        (root/(flow+".json")).write_text(json.dumps(exclusions))
        for m in calls["hac"]:
            parent=root/f"{flow}-{m}Mb"
            parent.mkdir()
            names,summary=select(calls["hac"][m],calls["sup"][m])
            if not names:
                raise ValueError(f"no common molecules in {parent}")
            seq=json.loads((DATA/f"hg38-{m}.json").read_text())["dna"].upper()
            ref={"chr":seq}
            (parent/"ref.fa").write_text(">chr\n"+seq+"\n")
            mask=hg_mask(ref,38,m*1000000-100000)
            ids={}
            for mode in ("hac","sup"):
                folder=parent/mode
                folder.mkdir()
                with (folder/"reads.fq").open("w") as out:
                    for name in names:
                        r=calls[mode][m][name]
                        qual=pysam.array_to_qualitystring(r.get_forward_qualities())
                        print("@"+name,r.get_forward_sequence(),"+",qual,sep="\n",file=out)
                row=evaluate(folder,["reads.fq"],"map-ont",ref,(),mask,wanted=None)
                ids[mode]=primary_identity(folder/"map.sam")
                matches,aligned=map(sum,zip(*ids[mode].values()))
                if (matches,aligned)!=(row["counts"]["match"],row["counts"]["aligned"]):
                    raise ValueError("CIGAR/NM identity discrepancy")
                measure(folder,["minimap2","-t","2","-ax","lr:hq","../ref.fa","reads.fq"],"hq.sam","hq")
                alt=alignments(folder/"hq.sam",ref,mask=mask)
                (folder/"hq.json").write_text(json.dumps(alt))
            shared=ids["hac"].keys() & ids["sup"].keys()
            gaps=[ids["sup"][k][0]/ids["sup"][k][1]-ids["hac"][k][0]/ids["hac"][k][1] for k in shared]
            summary.update(flowcell=flow,window_mb=m,both_mapped=len(gaps),
                           sup_higher=sum(g>0 for g in gaps),median_identity_delta_pp=100*median(gaps) if gaps else None)
            print(summary,flush=True)
            with (root/"paired.jsonl").open("a") as out:
                print(json.dumps(summary),file=out)


if __name__=="__main__":
    main()
