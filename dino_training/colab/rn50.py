# Runs on a fresh Colab VM (no Drive needed). Frozen ResNet-50 features in the
# same cache format as run_eval.py, so the project's own eval scripts score them
# exactly like model A: validation k-NN, one-shot (200 draws), paired vs A.
import importlib.util, os, subprocess, sys
import numpy as np, torch, torchvision

REPO, F, OUT = '/content/repo', '/content/features', '/content/results'


def sh(c, show=False):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit(c)
    return r.stdout


if not os.path.isdir(REPO):
    sh(f'git clone -q -b task1b-training https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git {REPO}')
for s in ('validation', 'query', 'reference_candidate'):
    print(sh(f'cd {REPO} && python scripts/fetch_testset_images.py --split {s} --require').strip().splitlines()[-1], flush=True)
sh(f'cd {REPO} && python scripts/fetch_checkpoints.py --models A_dino_imagenet')
os.makedirs(F, exist_ok=True); os.makedirs(OUT, exist_ok=True)

# The exact path list run_eval.py builds (relative to REPO), so its cache check passes.
os.chdir(REPO); sys.path.insert(0, REPO)
from cvdora.features import extract_features
spec = importlib.util.spec_from_file_location('run_eval', 'scripts/run_eval.py')
run_eval = importlib.util.module_from_spec(spec); spec.loader.exec_module(run_eval)
paths = [r['path'] for r in run_eval.load_manifest('outputs/testset/testset_manifest.csv', 'data/cct_images')]
print(len(paths), 'images', flush=True)

sup = torchvision.models.resnet50(weights='IMAGENET1K_V2'); sup.fc = torch.nn.Identity()
dino = torch.hub.load('facebookresearch/dino:main', 'dino_resnet50')
for name, m in (('R50_sup', sup), ('R50_dino', dino)):
    m = m.cuda().eval()
    with torch.no_grad():
        feats = extract_features(m, paths, batch_size=64, num_workers=8)
    print(name, feats.shape, 'norm', float(np.linalg.norm(feats[0])), flush=True)
    np.savez(f'{F}/{name}.npz', feats=feats, paths=np.array(paths))

A = f'{REPO}/checkpoints/A_dino_imagenet.pth'
print(sh(f'python scripts/knn_sanity.py --models {A} cached cached --names A R50_sup R50_dino '
         f'--k 10 20 --feature-dir {F}').split('=====', 1)[-1], flush=True)
s = sh(f'python scripts/run_eval.py --models {A} cached cached --names A R50_sup R50_dino '
       f'--k 1 5 --draws 200 --feature-dir {F} --out-dir {OUT}')
print(s[s.rfind('model   '):], flush=True)
for ch in ('R50_sup', 'R50_dino'):
    t = sh(f'python scripts/find_edge.py --baseline A --challenger {ch} --feature-dir {F} --out {OUT}/edge_{ch}.csv')
    i = t.find('ALL ')
    print(ch, 'vs A |', t[i:i + 90], flush=True)
