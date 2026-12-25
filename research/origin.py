"""Do the origins stated in the headers agree with where minimap2 places the reads? origin.py PROFILE [COVERAGE]"""
import subprocess, sys, tempfile, pysam
p, cover = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else '1'
sr = p.startswith(('hiseq', 'novaseq', 'nextseq', 'miseq')); preset = 'sr' if sr else 'map-ont' if p.startswith('ont') else 'map-hifi'
with tempfile.TemporaryDirectory(dir='data') as d:
    ref = f'data/train/{p}/ref.fa'
    subprocess.run(f'target/release/mimik dna --reference {ref} --model data/models/{p}.mimik --coverage {cover} --output {d}/o --seed 10 --threads 2 --overwrite --quiet', shell=True, check=True)
    files = [f'{d}/o_R1.fastq.gz', f'{d}/o_R2.fastq.gz'] if sr else [f'{d}/o.fastq.gz']; truth = {}
    for i, f in enumerate(files):
        for r in pysam.FastxFile(f):
            k = dict(x.split('=') for x in r.comment.split()); truth[r.name.split('/')[0], i] = [(c.rsplit(':', 1)[0], *map(int, c.rsplit(':', 1)[1].split('-')), s) for c, s in zip(k['ref'].split(','), k['strand'].split(','))]
    subprocess.run(f'.pixi/envs/default/bin/minimap2 -t2 -ax {preset} {ref} {" ".join(files)} 2>/dev/null > {d}/o.sam', shell=True, check=True)
    n = good = folds = 0; other = []; seen = set()
    for r in pysam.AlignmentFile(f'{d}/o.sam'):
        if r.flag & 0x104 or r.mapping_quality < 30: continue
        key = r.query_name.split('/')[0], int(r.is_read2); parts = truth[key]
        # Every aligned part must lie inside a stated part, on its strand. A few bases may match by chance beyond it.
        fits = [i for i, (c, a, b, s) in enumerate(parts) if c == r.reference_name and (s == '-') == r.is_reverse and a - 10 <= r.reference_start + 1 and r.reference_end <= b + 10]
        n += 1; good += bool(fits)
        if not fits: other.append((key, parts, r.reference_name, r.reference_start + 1, r.reference_end, r.is_reverse, r.flag, r.query_alignment_length))
        if 1 in fits: folds += 1
    print(p, 'confident alignments', n, 'inside the stated origin', good, f'({100*good/n:.2f}%)', 'folded reads', sum(len(t) > 1 for t in truth.values()), 'second parts found', folds)
    for x in other[:4]: print('  ', *x)
