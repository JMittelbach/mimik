"""One run against several with the same total number of reads. Builds data/train/PROFILE-one and PROFILE-many, which share
reference, masks and validation run, and the scorecard panel PROFILE-many-train with every run as a real dataset. The
validation run has no part in masked.fa, from which models learn. truth.bin, by which they are judged, leaves out its variants too.
pools.py PROFILE [keep]. Haploid genomes also get PROFILE-judge, with the validation run on its own strain. The runs are in pools.json: the first training run is the one-run set."""
import json, random, shutil, sys
from pathlib import Path
import numpy as np, pysam
import haploid, regions
from acquire import digest
from provenance import aside
from haploid import tally
from metrics import mask_region
from regions import DATA, REGISTRY, ROOT, measure, molecules, preset_of, truth

def likely(files, windows):
    """Places free of variants for donors without known ones. A variant shows in a fifth of the reads on each strand."""
    out = {}
    for w in windows:
        n = len(w['dna']); seen = np.zeros((2, n, 6), np.int64)
        for f in files:
            with pysam.AlignmentFile(f) as b: reads = [r for r in b if not r.flag & 0xf04 and r.reference_name == w['chrom']]
            for r in reads: r.reference_start -= w['start']
            seen += tally([r for r in reads if r.reference_start > 0 and r.reference_start + r.reference_length + 1 < n], n)
        out[w['chrom']] = np.frombuffer(haploid.agrees(seen, w['dna'], .2, 5), np.uint8)
    return out

def windows():
    return [dict(i, dna=json.loads((DATA/i['file']).read_text())['dna'].upper()) for i in json.loads(REGISTRY.read_text())['training'] if i['file'].startswith('window-')]

LEAST = .3   # variants, poorly known places and donors without a truth take away a tenth to a half

def sets(spec, W):
    """Places to learn from and places to judge by: confident and free of variants in every donor. Those to learn from know
    neither the validation run nor its donor. `variants` names for donors without a truth the reads that show their variants."""
    def free(runs):
        m = {w['chrom']: np.ones(len(w['dna']), np.uint8) for w in W}; groups = {tuple(x['variants']) for x in runs if 'variants' in x}
        for donor in sorted({x['donor'] for x in runs}):
            if donor in spec['known']:
                t = truth(donor, W)
                for c in m: m[c] &= np.frombuffer(bytes(t[c]), np.uint8) == 1
        for files in sorted(groups):   # slow, so it is kept
            kept = Path(files[0]).with_name('+'.join(Path(f).stem for f in files) + '.likely.npz')
            if not kept.exists(): np.savez_compressed(kept, **likely(files, W))
            with np.load(kept) as z: t = dict(z)
            for c in m: m[c] &= t[c]
        return m
    for x in spec['train']:
        if spec['valid']['file'] in x.get('variants', []): raise ValueError('the validation run would shape what models learn from')
    learn = free(spec['train']); judge = free([spec['valid']]); usable = np.mean(np.concatenate(list(learn.values())))
    if usable < LEAST: raise ValueError(f'only {usable:.1%} of the places can be learned from. Are the reads that show variants too shallow?')
    return learn, {c: learn[c] & judge[c] for c in learn}

def uncoded(read, code):
    """A read without the sample barcode of its library. It stands at the start and, reversed, at the end. Up to 4 of 16 bases may differ."""
    name, seq, plus, qual, _ = read.split('\n'); flip = str.maketrans('ACGT', 'TGCA'); cut = []
    for x in (seq, seq[::-1].translate(flip)):
        row = list(range(len(code)+9))   # edit distance between the barcode so far and the first bases of the read
        for i, a in enumerate(code, 1):
            last, row = row, [i]
            for j in range(1, len(last)): row.append(min(last[j]+1, row[-1]+1, last[j-1]+(x[j-1:j] != a)))
        cut.append(row.index(min(row)) if min(row) <= len(code)//4 else 0)
    keep = slice(cut[0], len(seq)-cut[1]); return f'{name}\n{seq[keep]}\n{plus}\n{qual[keep]}\n'

def build(profile, spec):
    W = windows(); m, judge = sets(spec, W); key = 'hiseq' if preset_of(profile) == 'sr' else profile; paired = key == 'hiseq'; reads = {}
    for x in [*spec['train'], spec['valid'], *spec.get('more', [])]:   # reads of one run by window
        found = molecules(x['file'], dict(flowcell=x['run'], sample=''), key); reads[x['run']] = {c: v for (r, c), v in sorted(found.items()) if r == x['run']}
        if 'barcode' in x: reads[x['run']] = {c: [(uncoded(r[0], x['barcode']),) for r in v] for c, v in reads[x['run']].items()}
        for v in reads[x['run']].values(): random.Random(42).shuffle(v)
    size = lambda v: len(v) if paired else sum(len(r[0].split('\n')[1]) for r in v)
    def take(v, n):
        if paired: return v[:n]
        out, total = [], 0
        for r in v:
            if total >= n: break
            out.append(r); total += len(r[0].split('\n')[1])
        return out
    runs = [x['run'] for x in spec['train']]; first = runs[0]
    total = {c: min(spec.get('limit', 1e18), size(v)) for c, v in reads[first].items()}   # per window
    chosen = {'one': {first: total}, 'many': {r: {c: n / len(runs) for c, n in total.items()} for r in runs}}
    vr = spec['valid']['run']; valid = [r for c, v in reads[vr].items() for r in take(v, spec.get('limit', 1e18))]
    for name, want in chosen.items():
        root = ROOT/f'{profile}-{name}'; aside(root, 'built again'); root.mkdir(parents=True); table, cells, train = {}, {}, []
        (root/'ref.fa').write_text(''.join(f">{w['chrom']}\n{w['dna']}\n" for w in W)); (root/'truth.bin').write_bytes(b''.join(judge[w['chrom']].tobytes() for w in W))
        (root/'masked.fa').write_text(''.join(f">{w['chrom']}\n{''.join(b if s else 'N' for b, s in zip(w['dna'], m[w['chrom']]))}\n" for w in W))
        for r, parts in want.items():
            for c, n in parts.items():
                got = take(reads[r].get(c, []), int(round(n))); train += got; table.setdefault(r, {})[c] = [len(got), size(got)]
                cells.update({g[0][1:].split(maxsplit=1)[0]: r for g in got})
        cells.update({g[0][1:].split(maxsplit=1)[0]: vr for g in valid})
        for split, group in (('train', train), ('valid', valid)):
            group = list(group); random.Random(43).shuffle(group); files = [f'{split}_{i+1}.fq' for i in range(len(group[0]))]
            for f, records in zip(files, zip(*group)): (root/f).write_text(''.join(records))
            measure(root, ['minimap2', '-t', '2', '-ax', preset_of(profile), '-R', '@RG\\tID:1\\tSM:1', 'ref.fa', *files], f'{split}.sam', f'map-{split}')
            measure(root, ['samtools', 'sort', '-m', '512M', '-o', f'{split}.bam', f'{split}.sam'], 'sort.txt', f'sort-{split}'); measure(root, ['samtools', 'index', f'{split}.bam'], 'index.txt', f'index-{split}'); (root/f'{split}.sam').unlink()
        (root/'runs.json').write_text(json.dumps(table, indent=1)); (root/'cells.json').write_text(json.dumps(cells))
        print(profile, name, 'usable', round(np.mean(np.concatenate(list(m.values()))), 4), {r: [sum(x) for x in zip(*v.values())] for r, v in table.items()}, 'valid', vr, len(valid), flush=True)

PIECE = 4_400_000   # of every genome. The trainer expects one depth, so a larger genome with as many reads would look poorly covered.

def strains(profile, spec, limit=225_000):
    """The same for haploid genomes. Every run is mapped to its own strain, and PROFILE-judge holds the validation run and others of its strain."""
    runs = {x['run']: x for x in [*spec['train'], spec['valid'], *spec.get('more', [])]}; full, genome, mask, judge, bam = {}, {}, {}, {}, {}
    for r, x in runs.items():
        u = x['reference']; home = regions.PANELS.parent/'pools'/u
        if u not in full:
            full[u] = haploid.reference(u, home); genome[u] = {}; left = PIECE
            for n, seq in full[u].items():
                if left > 0: genome[u][n] = seq[:left]; left -= len(seq)
        g = full[u]
        bam[r] = haploid.align(home/r, r); kept = home/r/'known.npz'
        if not kept.exists(): np.savez_compressed(kept, **{n: np.frombuffer(b, np.uint8) for n, b in haploid.known(bam[r], g).items()})
        with np.load(kept) as z: k = dict(z)
        for n, seq in genome[u].items():
            judge[n] = judge.get(n, 1) & k[n][:len(seq)]
            if x in spec['train']: mask[n] = mask.get(n, 1) & k[n][:len(seq)]
    cycles = {}
    def pairs(r, n):
        """Random pairs of a run that lie on the kept piece, as text."""
        g, inside, out = genome[runs[r]['reference']], set(), []
        with pysam.AlignmentFile(str(bam[r])) as b: near = {x.query_name for x in b if not x.flag & 0x90c and (x.reference_name not in g or x.reference_end > len(g[x.reference_name]))}
        out = [p for p in haploid.mapped(bam[r]) if p[0][1:].split('\n', 1)[0] not in near]; cycles[r] = len(out[0][0].split('\n')[1]); return out[:n]
    first = spec['train'][0]['run']; haploid.HOME.mkdir(exist_ok=True); many = [x['run'] for x in spec['train']]; v = spec['valid']['run']; size = max(x.query_length for x, _ in zip(pysam.AlignmentFile(str(bam[first])), range(1000)))
    limit = limit * 151 // max(151, size); same = [x['run'] for x in spec.get('more', [])] or [r for r in many if runs[r]['reference'] == spec['valid']['reference']]
    for name, split in {'one': dict(train={first: limit}), 'many': dict(train={r: limit // len(many) for r in many}), 'judge': dict(train={r: limit // len(same) for r in same}, valid={v: limit})}.items():
        root = ROOT/f'{profile}-{name}'; aside(root, 'built again'); root.mkdir(parents=True); cells, table = {}, {}; learn = judge if name == 'judge' else mask; used = list(dict.fromkeys(runs[r]['reference'] for w in split.values() for r in w)); all_ = {n: q for u in used for n, q in genome[u].items()}
        (root/'ref.fa').write_text(''.join(f'>{n}\n{q}\n' for n, q in all_.items())); (root/'truth.bin').write_bytes(b''.join(judge[n].tobytes() for n in all_))
        (root/'masked.fa').write_text(''.join(f">{n}\n{''.join(b if k else 'N' for b, k in zip(q, learn[n]))}\n" for n, q in all_.items()))
        for part, want in split.items():
            total, parts = [], []
            for u in used:   # mapped to the own strain only
                group = [p for r, n in want.items() if runs[r]['reference'] == u for p in pairs(r, n)]
                if not group: continue
                cells.update({p[0][1:].split('\n', 1)[0]: p[0][1:].split('.', 1)[0] for p in group}); random.Random(43).shuffle(group); total += group
                (root/'own.fa').write_text(''.join(f'>{n}\n{q}\n' for n, q in genome[u].items())); haploid.write(root, ['own_1.fq', 'own_2.fq'], group)
                measure(root, 'minimap2 -t 2 -ax sr -R @RG\\tID:1\\tSM:1\\tPL:ILLUMINA own.fa own_1.fq own_2.fq'.split(), 'own.sam', f'map-{part}-{u}'); measure(root, f'samtools sort -m 512M -o {part}-{u}.bam own.sam'.split(), 'sort.txt', f'sort-{part}-{u}'); parts.append(f'{part}-{u}.bam')
            random.Random(43).shuffle(total); haploid.write(root, [f'{part}_1.fq', f'{part}_2.fq'], total)
            measure(root, ['samtools', 'merge', '-f', '-c', '-o', f'{part}.bam', *parts], 'merge.txt', f'merge-{part}'); measure(root, ['samtools', 'index', f'{part}.bam'], 'index.txt', f'index-{part}')
            for f in [*parts, 'own.sam', 'own.fa', 'own_1.fq', 'own_2.fq']: (root/f).unlink()
            table[part] = {r: sum(c == r for c in cells.values()) for r in want}
        (root/'runs.json').write_text(json.dumps(table, indent=1)); (root/'cells.json').write_text(json.dumps(cells))
        print(profile, name, 'usable', {n: round(float(learn[n].mean()), 3) for n in all_}, table, 'cycles', {r: cycles[r] for w in split.values() for r in w}, flush=True)

if __name__ == '__main__':
    p = sys.argv[1]; known = json.loads(Path(__file__).with_name('pools.json').read_text()); spec = known[p]; own = 'reference' in spec['valid']
    if sys.argv[2:] == ['keep']:   # the several-run set becomes the training set of the platform
        aside(ROOT/p, 'the several-run set takes its place'); shutil.copytree(ROOT/f'{p}-many', ROOT/p); raise SystemExit
    for f in {x['file'] for x in [*spec['train'], spec['valid']] if 'file' in x}:
        if digest(Path(f)) != known['files'][f]['sha256']: raise ValueError(f'corrupt {f}')
    (strains if own else build)(p, spec); regions.panel(f"{p}-{'judge' if own else 'many'}", rivals=False)   # competitors follow once the set is chosen
