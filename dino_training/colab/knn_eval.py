# Runs on the Colab VM. k-NN on the VALIDATION cameras for model A plus every
# per-epoch checkpoint of the runs listed in RUNS. Features cached on Drive.
import glob, os, subprocess

RUNS = os.environ.get('RUNS', 's2_base s2_frozenT s2_zoom').split()
REPO, DRIVE = '/content/repo', '/content/drive/MyDrive/cv'

n = sum(len(f) for _, _, f in os.walk(REPO + '/data/cct_images/validation'))
assert n >= 1600, f'only {n}/1628 validation images'

models, names = [REPO + '/checkpoints/A_dino_imagenet.pth'], ['A']
for run in RUNS:
    ck = sorted(glob.glob(f'{DRIVE}/runs/{run}/checkpoint0???.pth'))
    models += ck
    names += [f'{run}@{int(os.path.basename(c)[10:14])}' for c in ck]
print(' '.join(names), flush=True)

cmd = (f'cd {REPO} && python scripts/knn_sanity.py --models {" ".join(models)} '
       f'--names {" ".join(names)} --k 10 20 --feature-dir {DRIVE}/features')
out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
print(out.stdout[-6000:], out.stderr[-3000:], flush=True)
