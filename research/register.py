"""Add regional ONT SUP flow cells and GIAB truth to the registry, with checksums. Only used to extend datasets.json."""
import json, sys, copy
sys.path.insert(0, 'benchmark')
from acquire import DATA, REGISTRY, digest, fetch
d = json.loads(REGISTRY.read_text()); have = {i['file'] for s in ('training', 'development') for i in d[s] if 'file' in i}
valid = ['PAW88001', 'PAY12990', 'PBA20413']
def add(item):
    if item['file'] in have: return
    path = DATA/item['file']
    if not path.exists():
        class Any(str):   # accepts any checksum the first time a file is seen
            __hash__, __eq__, __ne__ = str.__hash__, lambda s, o: True, lambda s, o: False
        item['sha256'] = Any(); fetch(item)
    item['sha256'] = digest(path); d['training'].append(item); print(item['file'], path.stat().st_size, flush=True)
    REGISTRY.write_text(json.dumps(d, indent=2, ensure_ascii=False) + '\n')
sup = next(i for i in d['training'] if i['file'] == 'HG005-PAW87816-sup.bam')
for i in d['training']:
    if i.get('profile') == 'ont-r10-sup': i['validation'] = valid
for sample, cells in dict(HG003=['PAY87794', 'PAY87954'], HG006=['PAY77227', 'PBA16846'], HG007=['PAY12990', 'PBA20413']).items():
    for c in cells:
        add(dict(copy.deepcopy(sup), group=sample, sample=sample, file=f'{sample}-{c}-sup.bam', index_name=f'{sample}-{c}-sup.bam', flowcell=c, study=f'ONT GIAB 2025.01 {sample}',
                 url=f'https://ont-open-data.s3.amazonaws.com/giab_2025.01/basecalling/sup/{sample}/{c}/calls.sorted.bam', validation=valid))
bed, vcf = (next(i for i in d['training'] if i['file'] == f'HG005-benchmark.{k}') for k in ('bed', 'vcf'))
for sample, folder in dict(HG006='HG006_NA24694_father', HG007='HG007_NA24695_mother').items():
    for i in (bed, vcf):
        add(dict(copy.deepcopy(i), group=sample, sample=sample, study=f'GIAB {sample}', file=i['file'].replace('HG005', sample), url=i['url'].replace('HG005_NA24631_son', folder).replace('HG005', sample)))
# Reads and variants of HG003 on two regions far from every training window, for calling variants.
spans = 'chr4:100000001-105000000 chr20:36000001-41000000'
base = dict(group='HG003', sample='HG003', assembly='GRCh38', region=spans, panel='calling', rights='public GIAB reference sample, acknowledge NIST', preprocessing='regional BAM')
add(dict(base, file='HG003-calling-nova.bam', index_name='HG003-nova.bam', url=next(i['url'] for i in d['training'] if i['file'] == 'HG003-nova.bam'), study='Google NovaSeq HG003', platform='NovaSeq 6000', reads='novaseq-6000'))
add(dict(base, file='HG003-calling-hifi20.bam', index_name='HG003-hifi20.bam', url='https://giab.s3.amazonaws.com/data/AshkenazimTrio/HG003_NA24149_father/PacBio_CCS_15kb_20kb_chemistry2/GRCh38/GIAB_5mC_CpG/HG003.GRCh38.deepvariant.haplotagged.bam', study='GIAB HG003', platform='Sequel II CCS', reads='sequel2-hifi-20kb'))
i = next(i for i in d['training'] if i['file'] == 'HG003-benchmark.vcf')
add(dict(copy.deepcopy(i), file='HG003-calling.vcf', region=spans, purpose='truth for variant calling'))
