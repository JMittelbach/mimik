"""Concentration recovery in independent targeted technical libraries."""
import csv
import json
import os
import sys
from tempfile import mkdtemp
from xml.etree import ElementTree
import numpy as np
from collections import Counter
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import pysam
from scipy.stats import spearmanr, rankdata

from acquire import DATA, acquire
from run import measure


def recovery(expected, observed):
    names = sorted(expected)
    x = [expected[k] for k in names]
    y = [observed.get(k, 0) for k in names]
    rho = float(spearmanr(x, y).statistic) if len(set(y)) > 1 else None
    return dict(n=len(names), detected=sum(v>0 for v in y), rho=rho,
                dropout=sum(v==0 for v in y)/len(y))


def sheet(path,index):
    with ZipFile(path) as archive:
        strings=["".join(i.itertext()) for i in ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))]
        xml=ElementTree.fromstring(archive.read(f"xl/worksheets/sheet{index}.xml"))
    for row in xml.findall(".//{*}row"):
        values={}
        for cell in row:
            v=cell.findtext("{*}v")
            if v is not None:
                values[cell.get("r").rstrip("0123456789")]=strings[int(v)] if cell.get("t")=="s" else v
        yield values



def published():
    """Probe counts from the original laboratory on the identical technical runs."""
    rows=list(sheet(DATA/"ercc-counts.xlsx",1))
    return {title:{r["A"].replace("ERCC","ERCC-"):int(r[col]) for r in rows[1:]}
            for col,title in rows[0].items() if title.startswith("ERCC Mix")}


def thinning(expected, counts, rng, draws=256):
    """Rank shifts under binomial thinning of already assigned integer counts."""
    x=np.array([expected[k] for k in sorted(expected)])
    y=np.array([counts.get(k,0) for k in sorted(expected)])
    if not np.all(y==y.astype(int)) or min(y)<0:
        raise ValueError("thinning requires nonnegative integer counts")
    y=y.astype(int)
    rank=rankdata(x)
    centered=rank-rank.mean()
    base=recovery(expected,counts)["rho"]
    if base is None:
        raise ValueError("no baseline rank information")
    shifts=[]
    for retained in (0.95,0.9,0.8,0.5,0.25,0.1):
        loss=sum((1-retained)**y[y>0])/len(y)
        ranks=rankdata(rng.binomial(y,retained,size=(draws,len(y))),axis=1)
        ranks-=ranks.mean(axis=1,keepdims=True)
        den=np.linalg.norm(ranks,axis=1)*np.linalg.norm(centered)
        gaps=abs((ranks[den>0]@centered)/den[den>0]-base)
        shifts.append(dict(retained=retained,expected_dropout_change=float(loss),draws=len(gaps),
                           rank_shift_q90=float(np.quantile(gaps,0.9,method="inverted_cdf")) if len(gaps) else None))
    return shifts


def calibration(rows):
    results=[]
    for method,mix,dilution in sorted({(r["method"],r["mix"],r["dilution"]) for r in rows}):
        group={r["rep"]:r for r in rows if (r["method"],r["mix"],r["dilution"])==(method,mix,dilution)}
        if set(group)!={1,2,3,4}:
            raise ValueError("incomplete condition")
        gaps=[abs(group[a]["rho"]-group[b]["rho"]) for a,b in [(1,2),(3,4)]]
        bound=0.0
        for level in zip(*(r["thinning"] for r in group.values()),strict=True):
            if any(s["expected_dropout_change"]>0.01 or s["rank_shift_q90"] is None for s in level):
                break
            bound=max(bound,max(s["rank_shift_q90"] for s in level))
        results.append(dict(method=method,mix=mix,dilution=dilution,pair_gaps=gaps,rank_cap=bound,
                            exploratory_margin=min(max(gaps),bound)))
    return results


def main():
    items = acquire()
    root = Path(sys.argv[1]) if len(sys.argv)>1 else Path(mkdtemp(prefix="spikes-",dir="data"))
    print(root,flush=True)
    root.mkdir(exist_ok=True)
    env = Path(os.environ["CONDA_PREFIX"]).parent/"additional"
    with ZipFile(DATA/"ercc.zip") as archive:
        (root/"ref.fa").write_bytes(archive.read("ERCC92.fa"))
    measure(root, ["Rscript","-e",'load("../real/ERCC.RData");write.table(ERCCMix1and2,"mix.tsv",sep="\\t",quote=FALSE,row.names=FALSE)'], "mix.txt","extract-mixture")
    with (root/"mix.tsv").open() as stream:
        known = {k:[float(a),float(b)] for k,_,a,b in list(csv.reader(stream,delimiter="\t"))[1:] if float(a)>0}
    with pysam.FastxFile(str(root/"ref.fa")) as records:
        if set(known) != {r.name for r in records}:
            raise ValueError("ERCC ID mismatch")
    measure(root,["kallisto","index","-i","ref.idx","ref.fa"],"index.txt","index")
    rows = []
    original=published()
    rng=np.random.default_rng(42)
    for item in items:
        if "mix" not in item:
            continue
        folder=root/Path(item["file"]).stem
        folder.mkdir(exist_ok=True)
        result=folder/"counts.json"
        if not result.exists():
            fq=folder/(folder.name+".fastq")
            if not fq.exists():
                measure(folder,[str(env/"bin/fasterq-dump"),"-e","2",str((DATA/item["file"]).resolve())],"extract.txt","extract")
            measure(folder,["minimap2","-t","2","-ax","sr","-k","13","-w","5","../ref.fa",fq.name],"reads.sam","map")
            counts=Counter()
            total=0
            with pysam.AlignmentFile(str(folder/"reads.sam")) as stream:
                for r in stream:
                    if r.is_secondary or r.is_supplementary:
                        continue
                    total+=1
                    if not r.is_unmapped and r.mapping_quality>=20:
                        counts[r.reference_name]+=1
            if total != item["spots"]:
                raise ValueError(f"{folder} spot count mismatch")
            measure(folder,["kallisto","quant","--single","-l","46","-s","1","-i","../ref.idx","-o","quant",fq.name],"quant.txt","quant")
            with (folder/"quant/abundance.tsv").open() as stream:
                estimates={r["target_id"]:float(r["est_counts"]) for r in csv.DictReader(stream,delimiter="\t")}
            result.write_text(json.dumps(dict(minimap2=counts,kallisto=estimates)))
            fq.unlink()
            (folder/"reads.sam").unlink()
        expected={k:v[item["mix"]-1] for k,v in known.items()}
        key=f"ERCC Mix{item['mix']} E-{item['dilution']} rep {item['rep']}"
        if set(original[key])!=set(expected):
            raise ValueError("published probes and concentrations disagree")
        for method,counts in dict(**json.loads(result.read_text()),published=original[key]).items():
            if sum(counts.values())>item["spots"]:
                raise ValueError("assigned more reads than sequenced")
            bins={}
            for bucket in sorted({int(np.floor(np.log10(x))) for x in expected.values()}):
                targets=[k for k,x in expected.items() if int(np.floor(np.log10(x)))==bucket]
                bins[bucket]=[sum(counts.get(k,0)>0 for k in targets),len(targets)]
            rows.append(dict(run=folder.name,method=method,mix=item["mix"],dilution=item["dilution"],rep=item["rep"],
                             detected_by_log10_input=bins,thinning=thinning(expected,counts,rng),
                             probe_count_mae=sum(abs(counts.get(k,0)-v) for k,v in original[key].items())/len(expected),
                             assigned=sum(counts.values()),total=item["spots"],**recovery(expected,counts)))
        print(folder.name, rows[-1]["rho"],flush=True)
    (root/"summary.json").write_text(json.dumps(rows,indent=2))
    (root/"calibration.json").write_text(json.dumps(calibration(rows),indent=2))
    for method in ["minimap2","kallisto","published"]:
        values=[r for r in rows if r["method"]==method]
        print(method,median(r["rho"] for r in values if r["rho"] is not None))


if __name__=="__main__":
    main()
