# Runs on the VM after training (outputs on local disk, /content/out).
# 1) validation k-NN for A + every epoch of RUNS; 2) pick each run's best epoch
#    by k=10 macro, ties by k=20 (rule fixed before seeing results);
# 3) one-shot (200 draws) + paired find_edge vs A for those picks only.
import glob, json, os, subprocess

RUNS = os.environ.get('RUNS', 's2_early3 s2_norm').split()
REPO, O = '/content/repo', '/content/out'
F = O + '/features'
A = REPO + '/checkpoints/A_dino_imagenet.pth'
os.chdir(REPO)


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(c)
    return r.stdout


models, names = [A], ['A']
for run in RUNS:
    for c in sorted(glob.glob(f'{O}/runs/{run}/checkpoint0???.pth')):
        models.append(c); names.append(f'{run}@{int(os.path.basename(c)[10:14])}')
out = sh(f'python scripts/knn_sanity.py --models {" ".join(models)} --names {" ".join(names)} '
         f'--k 10 20 --feature-dir {F} --out {O}/knn.json')
print(out[out.find('====='):out.find('chance =')], flush=True)

m = json.load(open(f'{O}/knn.json'))['models']
score = lambda n: (m[n]['k']['10']['macro'], m[n]['k']['20']['macro'])
picks = {run: max((n for n in names if n.startswith(run + '@')), key=score) for run in RUNS}
for run, n in picks.items():
    print(f'pick {run}: {n}  k10 {100*score(n)[0]:.1f}  k20 {100*score(n)[1]:.1f}', flush=True)

pm = ' '.join(models[names.index(n)] for n in picks.values())
pn = ' '.join(picks.values())
s = sh(f'python scripts/run_eval.py --models {A} {pm} --names A {pn} --k 1 5 --draws 200 '
       f'--feature-dir {F} --out-dir {O}/results')
print(s[s.rfind('model   '):], flush=True)
for n in picks.values():
    t = sh(f'python scripts/find_edge.py --baseline A --challenger {n} --feature-dir {F} '
           f'--out {O}/results/edge_{n.replace("@", "_")}.csv')
    i = t.find('ALL ')
    print(n, 'vs A |', t[i:i + 90], '\n', t[t.find('slice where'):][:220], flush=True)
