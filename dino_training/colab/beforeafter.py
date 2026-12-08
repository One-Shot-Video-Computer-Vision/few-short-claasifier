# Runs on the VM after s2_base and s2_early3 finish. Checks the recreated
# checkpoints reproduce the recorded validation numbers, extracts one-shot
# features, draws before/after confusion matrices, keeps everything on Drive.
import json, os, shutil, subprocess

REPO, O = '/content/repo', '/content/out'
F = '/content/features'
KEEP = '/content/drive/MyDrive/cv_keep'
A = REPO + '/checkpoints/A_dino_imagenet.pth'
CK = {'AG_base0': f'{O}/runs/s2_base/checkpoint0000.pth',
      'early3_9': f'{O}/runs/s2_early3/checkpoint0009.pth'}
EXPECT = {'A': (33.6, 35.1), 'AG_base0': (32.4, 33.9), 'early3_9': (33.2, 34.6)}
os.chdir(REPO); os.makedirs(F, exist_ok=True)


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(c)
    return r.stdout


print(sh('tail -1 /content/fetch.log'))
names = ' '.join(['A'] + list(CK)); models = ' '.join([A] + list(CK.values()))
sh(f'python scripts/run_eval.py --models {models} --names {names} --k 1 --draws 200 '
   f'--feature-dir {F} --out-dir {O}/results_ba')
sh(f'python scripts/knn_sanity.py --models {models} --names {names} --k 10 20 '
   f'--feature-dir {F} --out {O}/knn_ba.json')
m = json.load(open(f'{O}/knn_ba.json'))['models']
for n, (e10, e20) in EXPECT.items():
    g10, g20 = 100 * m[n]['k']['10']['macro'], 100 * m[n]['k']['20']['macro']
    ok = abs(g10 - e10) < 0.05 and abs(g20 - e20) < 0.05
    print(f'{n:10s} val {g10:.1f}/{g20:.1f}  recorded {e10}/{e20}  {"REPRODUCED" if ok else "DIFFERS"}', flush=True)

r = subprocess.run('cd /content && python confmat.py A AG_base0 early3_9', shell=True, capture_output=True, text=True)
print(r.stdout, r.stderr[-1500:], flush=True)

if os.path.isdir('/content/drive/MyDrive'):
    os.makedirs(KEEP + '/features', exist_ok=True)
    for n in ('A', 'AG_base0', 'early3_9'):
        shutil.copy(f'{F}/{n}.npz', f'{KEEP}/features/{n}.npz')
    for n, c in CK.items():
        shutil.copy(c, f'{KEEP}/{n}.pth')
    print('kept on Drive:', sh(f'du -sh {KEEP}').strip())
