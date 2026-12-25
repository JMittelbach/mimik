"""One BAM per ONT flow cell on the shared training windows, masked wherever any sample varies, and one that pools the training cells at the size of one."""
import json, random, sys, os
sys.path.insert(0, 'benchmark')
from pathlib import Path
from regions import *
os.environ['PATH'] = os.path.abspath('.pixi/envs/default/bin') + ':' + os.environ['PATH']
root = ROOT/'ont-cells'; root.mkdir(exist_ok=True); reg = json.loads(REGISTRY.read_text())['training']
items = [i for i in reg if i.get('profile') == 'ont-r10-sup']; windows = [dict(i, dna=json.loads((DATA/i['file']).read_text())['dna']) for i in reg if i['file'].startswith('window-')]
each = [truth(s, windows) for s in sorted({i['sample'] for i in items})]; status = {w['chrom']: [int(all(s == 1 for s in x)) for x in zip(*(t[w['chrom']] for t in each))] for w in windows}
(root/'ref.fa').write_text(''.join(f">{w['chrom']}\n{w['dna']}\n" for w in windows)); (root/'truth.bin').write_bytes(b''.join(bytes(status[w['chrom']]) for w in windows))
(root/'masked.fa').write_text(''.join(f">{w['chrom']}\n{''.join(b if s == 1 else 'N' for b, s in zip(w['dna'], status[w['chrom']]))}\n" for w in windows))
print('usable share', sum(map(sum, status.values()))/sum(map(len, status.values())))
def build(name, reads):
    if (root/f'{name}.bam.bai').exists(): return
    random.Random(43).shuffle(reads); (root/f'{name}.fq').write_text(''.join(reads))
    measure(root, ['minimap2', '-t', '2', '-ax', 'map-ont', '-R', '@RG\\tID:1\\tSM:x\\tPL:ONT', 'ref.fa', f'{name}.fq'], f'{name}.sam', f'map-{name}')
    measure(root, ['samtools', 'sort', '-m', '512M', '-o', f'{name}.bam', f'{name}.sam'], 'sort.txt', f'sort-{name}'); measure(root, ['samtools', 'index', f'{name}.bam'], 'index.txt', f'index-{name}')
    for k in ('sam', 'fq'): (root/f'{name}.{k}').unlink()
pool, one = [], 0
for i in items:
    reads = [r[0] for x in sorted(molecules(DATA/i['file'], i, 'ont-r10-sup').items()) for r in x[1]]; bases = sum(len(r) for r in reads)/2e6
    print(i['sample'], i['flowcell'], len(reads), 'reads', round(bases), 'Mb', 'validation' if i['flowcell'] in i['validation'] else 'training', flush=True); build(i['flowcell'], list(reads))
    if i['flowcell'] not in i['validation']: pool.append(reads); one = bases if i['flowcell'] == 'PAW87816' else one
out = []
for reads in pool:
    random.Random(44).shuffle(reads); n = 0
    for r in reads:
        if n >= one*2e6/len(pool): break
        out.append(r); n += len(r)
build('five', out); print('five', len(out), 'reads', round(sum(map(len, out))/2e6), 'Mb')
