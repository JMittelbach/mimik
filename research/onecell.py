"""Average of all flow cells, or tables set to one cell? onecell.py split | fit | own | write | tell | show. Rules in STATUS.md.
ONECELL is a build of the tool at 9ba7920 with onecell.patch, which takes the network of BASE and learns only the tables, EXPORT the read exporter."""
import json, os, random, shutil, subprocess, sys, time; sys.path[:0] = ['benchmark', 'research']
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pysam; from steps import run, whole
os.environ['PATH'] = os.path.abspath('.pixi/envs/default/bin') + ':' + os.environ['PATH']
HOME, CELLS = Path('data/research/onecell').resolve(), Path('data/train/ont-cells').resolve()
TRAIN, HELD = {'PAW87816': 'HG005', 'PAY87794': 'HG003', 'PAY87954': 'HG003', 'PAY77227': 'HG006', 'PBA16846': 'HG006'}, {'PAW88001': 'HG005', 'PAY12990': 'HG007', 'PBA20413': 'HG007'}
ALL = TRAIN | HELD; SETS = {'sup': 'ont-r10-sup', 'hac': 'ont-r10-hac'}; SEEDS = (1, 2); FIVE = (1, 2, 3, 4, 5); EXE = os.environ.get('ONECELL', '')
def raw(k, c): p = Path(f'data/real/{ALL[c]}-{c}-{k}.bam'); return p if p.exists() else Path(f'data/pools/hac-{c}.bam')
def each(f, jobs, n):   # independent jobs side by side
    with ThreadPoolExecutor(n) as pool: list(pool.map(lambda j: f(*j), jobs))
def bam(d, name):
    with whole(d/f'{name}.bam') as f: run(f"minimap2 -t 2 -ax map-ont -R '@RG\\tID:1\\tSM:x\\tPL:ONT' {CELLS}/ref.fa {d}/{name}.fq 2>{d}/{name}.log | samtools sort -m 256M -o {f} - 2>>{d}/{name}.log")
    run(f'samtools index {d}/{name}.bam')
def split(k, c):
    d = HOME/k; reads = {}
    with pysam.AlignmentFile(str(raw(k, c))) as f:
        for r in f:
            if r.flag & 0xf00 or r.query_qualities is None or any(n == 5 for n, _ in r.cigartuples or ()): continue
            reads[r.query_name] = f'@{r.query_name}\n{r.get_forward_sequence()}\n+\n{pysam.array_to_qualitystring(r.get_forward_qualities())}\n'
    reads = [reads[n] for n in sorted(reads)]; random.Random(43).shuffle(reads); half, seen, cut = sum(map(len, reads)) / 2, 0, 0
    while seen < half: seen += len(reads[cut]); cut += 1
    for name, part in (('fit', reads[:cut]), ('test', reads[cut:]), ('few', reads[:300])):
        (d/f'{c}-{name}.fq').write_text(''.join(part))
        if name != 'test' and not (name == 'few' and c in TRAIN): bam(d, f'{c}-{name}')
    print(k, c, 'fit', cut, 'test', len(reads) - cut, 'reads', round(half / 2e6), 'Mb each', flush=True)
def cuts(k): run(f'{EXE} train --reference data/train/{SETS[k]}/masked.fa --bam data/train/{SETS[k]}/train.bam --output {HOME}/{k}/none.mimik --threads 2 --platform nanopore --overwrite', CUTS=f'{HOME}/{k}/cuts.json')
def fit(k, c, name): run(f'{EXE} train --reference {CELLS}/masked.fa --bam {HOME}/{k}/{c}-{name}.bam --output {HOME}/{k}/{c}-{name}.mimik --threads 2 --platform nanopore --overwrite >{HOME}/{k}/{c}-{name}.log 2>&1', CUTS=f'{HOME}/{k}/cuts.json', BASE=f'data/models/{SETS[k]}.mimik')
def own(k, c): run(f'target/release/mimik train --reference {CELLS}/masked.fa --bam {HOME}/{k}/{c}-fit.bam --output {HOME}/{k}/{c}-own.mimik --threads 4 --overwrite >{HOME}/{k}/{c}-own.log 2>&1')
def models(k): return {'average': Path(f'data/models/{SETS[k]}.mimik').resolve(), **{f'{c}-fit': HOME/k/f'{c}-fit.mimik' for c in ALL}, **{f'{c}-{n}': HOME/k/f'{c}-{n}.mimik' for c in HELD for n in ('few', 'own')}}
def score(k, name, model=None, seed=None):
    from development import evaluate
    if (HOME/k/f'card-{name}').exists(): return
    ref = {r.name: r.sequence for r in pysam.FastxFile(str(CELLS/'ref.fa'))}; data = (CELLS/'truth.bin').read_bytes(); mask = {}
    for n, s in ref.items(): mask[n], data = data[:len(s)], data[len(s):]
    with whole(HOME/k/f'card-{name}', folder=True) as d: fill(d, k, name, model, seed, evaluate, ref, mask)
def fill(d, k, name, model, seed, evaluate, ref, mask):
    if model: run(f'{EXE} dna --reference {CELLS}/ref.fa --model {model} --coverage 12x --output {d}/r --seed {seed} --threads 2 --overwrite 2>{d}/write.log && gzip -dc {d}/r.fastq.gz > {d}/r.fq && rm {d}/r.fastq.gz')
    else: shutil.copy(HOME/k/f'{name}.fq', d/'r.fq')
    evaluate(d, ['r.fq'], 'map-ont', ref, (), mask, wanted=dict(bases=12 * sum(map(len, ref.values()))) if model else None)
    run(f"samtools view -b -F 2308 -o {d}/r.bam {d}/map.sam && {os.environ['EXPORT']} {d}/r.bam {CELLS}/ref.fa {CELLS}/truth.bin {d}/r >{d}/export.log 2>&1 && rm {d}/map.sam {d}/r.bam {d}/r.fq")
def arms(k, c, gap):
    """Simulated or real sets for one unseen cell, by arm. The closest cell is chosen on the first half."""
    near = min(TRAIN, key=lambda t: gap(f'{c}-fit', [f'{t}-fit-{s}' for s in SEEDS]))
    return {'average': [f'average-{s}' for s in SEEDS], **{f'cell {t}': [f'{t}-fit-{s}' for s in SEEDS] for t in TRAIN}, 'closest': [f'{near}-fit-{s}' for s in SEEDS],
            'fitted': [f'{c}-fit-{s}' for s in SEEDS], 'fitted, 300 reads': [f'{c}-few-{s}' for s in SEEDS], 'trained anew': [f'{c}-own-{s}' for s in SEEDS], 'real': [f'{c}-fit']}
def load(k, name): return json.loads((HOME/k/f'card-{name}'/'metrics.json').read_text())
def compare(k):
    """Gaps of one set to others, divided by the usual gap between two training cells. The mean caps every measure at 3."""
    from itertools import combinations; from score import gaps; kept, rows = {}, {}
    def g(a, b):
        for n in (a, b): rows.setdefault(n, load(k, n)) if n not in rows else None
        if (a, b) not in kept: kept[a, b] = gaps(rows[a], rows[b])
        return kept[a, b]
    real = [g(f'{a}-test', f'{b}-test') for a, b in combinations(TRAIN, 2)]
    unit = {m: float(np.median([r[m] for r in real])) for m in real[0] if all(r.get(m) is not None for r in real)}; unit = {m: u for m, u in unit.items() if u > 0}
    each = lambda a, b: {m: g(a, b)[m] / u for m, u in unit.items() if g(a, b).get(m) is not None}
    return each, lambda a, names: float(np.mean([np.mean([min(3, x) for x in each(n, a).values()]) for n in names])), rows, unit
def shape(k, name):
    from tell import features
    f = HOME/k/f'card-{name}'/'features.npz'
    if not f.exists(): 
        X, G, Y = features(HOME/k/f'card-{name}'/'r')
        with whole(f) as t: np.savez(t, X=X, G=G, Y=Y)
def judge(k, c, name):
    from tell import auc
    f = HOME/k/f'auc-{c}-{name}.json'
    if f.exists(): return
    a, b = (np.load(HOME/k/f'card-{n}'/'features.npz') for n in (f'{c}-test', name))
    with whole(f) as t: t.write_text(json.dumps([auc(a['X'], b['X'], a['G'], b['G']), auc(a['Y'], b['Y'], np.arange(len(a['Y'])), np.arange(len(b['Y'])))]))
def many(name, jobs, n):   # own processes, as scoring is plain Python
    t = time.time(); each(lambda *j: subprocess.run(['nice', sys.executable, __file__, name, *map(str, j)], check=True, stdout=subprocess.DEVNULL), jobs, n); print(name, len(jobs), 'jobs', round(time.time() - t), 's', flush=True)
def sets(k): return [(k, f'{c}-test') for c in ALL] + [(k, f'{c}-fit') for c in HELD] + [(k, f'{n}-{s}', n, s) for n in models(k) for s in (FIVE if n == 'average' else SEEDS)]
def show():
    for k in SETS:
        each, gap, rows, unit = compare(k); print(f'\n== {k}: {len(unit)} measures. window classifier per seed, whole-read classifier, mean gap per seed')
        total = {}
        for c in HELD:
            A = arms(k, c, gap); near = A['closest'][0].split('-')[0]
            for arm, names in A.items():
                z = [json.loads((HOME/k/f'auc-{c}-{n}.json').read_text()) for n in names]; d = [gap(f'{c}-test', [n]) for n in names]; total.setdefault('random' if arm.startswith('cell') else arm, {}).setdefault(c, []).append((z, d))
                print(f'{c} {arm:18s}', *(f'{x[0]:.3f}' for x in z), '|', f'{np.mean([x[1] for x in z]):.3f}', '|', *(f'{x:.2f}' for x in d), f'({near})' if arm == 'closest' else '')
        print('MEAN over unseen cells'); base = None
        for arm, by in total.items(): print(f'{arm:18s} window {np.mean([np.mean([[x[0] for x in z]]) for v in by.values() for z, _ in v]):.3f} read {np.mean([np.mean([[x[1] for x in z]]) for v in by.values() for z, _ in v]):.3f} gap {np.mean([d for v in by.values() for _, d in v]):.2f}')
        from score import scalars
        val = lambda names: {m: np.array([scalars(rows.get(n) or load(k, n))[m] for n in names], float) for m in scalars(load(k, f'{next(iter(ALL))}-test')) if m in unit}
        real, avg, one = val([f'{c}-test' for c in ALL]), val([f'average-{s}' for s in FIVE]), val([f'{c}-fit-1' for c in TRAIN]); held = val([f'{c}-test' for c in HELD]); inside = lambda v: np.mean([((held[m] >= v[m].min()) & (held[m] <= v[m].max())).mean() for m in v])
        print('spread relative to real cells: average', round(float(np.median([avg[m].std() / real[m].std() for m in real])), 2), 'single cells', round(float(np.median([one[m].std() / real[m].std() for m in real])), 2), '| unseen values inside the range of five runs: average', round(float(inside(avg)), 2), 'single cells', round(float(inside(one)), 2))
        for m in ('identity %', 'substitutions /Mb', 'inserted bases /Mb', 'deleted bases /Mb', 'Q30 %'): print(m, 'real', {c: float(f'{x:.4g}') for c, x in zip(ALL, real[m])}, 'average', np.round(avg[m][:2], 1), 'single', np.round(one[m], 1), 'fitted', {c: float(f'{scalars(load(k, f"{c}-fit-1"))[m]:.4g}') for c in HELD}, 'few', {c: float(f'{scalars(load(k, f"{c}-few-1"))[m]:.4g}') for c in HELD})
if __name__ == '__main__':
    a = sys.argv[1]
    if a != 'show' and not (os.access(EXE, os.X_OK) and os.access(os.environ.get('EXPORT', ''), os.X_OK)): sys.exit('ONECELL and EXPORT must name the two programs.')
    if a in ('split1', 'fit1', 'own1', 'score1', 'shape1', 'judge1'): {'split1': split, 'fit1': fit, 'own1': own, 'score1': score, 'shape1': shape, 'judge1': judge}[a](*sys.argv[2:])
    elif a == 'split':
        for k in SETS: (HOME/k).mkdir(parents=True, exist_ok=True); shutil.copy(CELLS/'ref.fa', HOME/k/'ref.fa')
        many('split1', [(k, c) for k in SETS for c in ALL], 3)
    elif a == 'fit':
        each(cuts, [(k,) for k in SETS if not (HOME/k/'cuts.json').exists()], 2); many('fit1', [(k, c, n) for k in SETS for c in ALL for n in (('fit', 'few') if c in HELD else ('fit',)) if not (HOME/k/f'{c}-{n}.mimik').exists()], 3)
    elif a == 'own': many('own1', [(k, c) for k in SETS for c in HELD if not (HOME/k/f'{c}-own.mimik').exists()], 3)   # from nothing, by the released tool
    elif a == 'write': many('score1', [(k, n, *([models(k)[m], s] if (m := (j or [None])[0]) else [])) for k in SETS for _, n, *j in sets(k) for s in [j[1] if j else None]], 4)
    elif a == 'tell':
        many('shape1', [x[:2] for k in SETS for x in sets(k)], 3); jobs = []
        for k in SETS:
            gap = compare(k)[1]; jobs += sorted({(k, c, n) for c in HELD for v in arms(k, c, gap).values() for n in v})
        many('judge1', jobs, 3)
    else: show()
