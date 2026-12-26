"""Train on one run and on several with some seeds, and judge both on the validation run in PROFILE-judge or PROFILE-many. pooltest.py PROFILE [SEED...]
SEEDED is a build of the tool whose training seed comes from TRAINSEED."""
import os, shutil, subprocess, sys; sys.path.insert(0, 'benchmark')
p, seeds = sys.argv[1], sys.argv[2:] or ['1', '2', '3']; exe = os.path.abspath(os.environ.get('SEEDED', 'data/research/seeded-mimik')); q = f'{p}-judge' if os.path.exists(f'data/train/{p}-judge') else f'{p}-many'; shim = os.path.abspath(f'data/research/seeded-{p}')
os.makedirs(f'{shim}/target/release', exist_ok=True); shutil.copy(exe, f'{shim}/target/release/mimik'); os.environ['PATH'] = os.path.abspath('.pixi/envs/default/bin') + ':' + os.environ['PATH']
import hg002
real = hg002.candidate
def candidate(root, info, name, files, command): command[0] = exe; real(root, info, name, files, command)
hg002.candidate = candidate
if not p.startswith(('hiseq', 'novaseq', 'nextseq', 'miseq')): subprocess.run([sys.executable, 'research/real.py', q], check=True)
for s in seeds:
    for arm in ('one', 'many'):
        if not os.path.exists(f'data/models/{q}-{arm}{s}.mimik'):   # a trained model is only judged again
            subprocess.run([sys.executable, 'research/rust.py', f'{p}-{arm}'], check=True, env=dict(os.environ, MIMIK=exe, TRAINSEED=s, TAGGED=f'-{s}'))
            os.replace(f'data/models/{p}-{arm}-{s}.mimik', f'data/models/{q}-{arm}{s}.mimik')
        subprocess.run([sys.executable, 'research/tool.py', q, f'{arm}{s}', shim, 'skip'], check=True)
        print('CARD', arm, s, flush=True); hg002.main(f'{q}-train', f'data/models/{q}-{arm}{s}.mimik'); shutil.copy(f'data/panel/{q}-train/mimik.md', f'data/research/pool-{p}-{arm}{s}.md')
