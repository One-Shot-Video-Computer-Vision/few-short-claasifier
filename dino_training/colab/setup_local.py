# Runs on a fresh Colab VM, no Drive: frames come from uploaded chunks /part_a?.
import glob, hashlib, os, subprocess

REPO, DINO = '/content/repo', '/content/dino'
SHA = '872deb3c1e9c758a022988c3efbaaab37cabb8dd2909fae78b26adae96718e0f'


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-2000:], r.stderr[-2000:]); raise SystemExit(c)
    return r.stdout


tar = '/content/frames_art.tar'
if not os.path.exists(tar):
    sh('cat ' + ' '.join(sorted(glob.glob('/part_a?'))) + f' > {tar}')
h = hashlib.sha256(open(tar, 'rb').read()).hexdigest()
assert h == SHA, h
print('tar sha256 OK', flush=True)
if not os.path.isdir(REPO):
    sh(f'git clone -q -b task1b-training https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git {REPO}')
if not os.path.isdir(DINO):
    sh(f'git clone -q https://github.com/facebookresearch/dino.git {DINO}')
print(sh(f'cd {REPO} && python scripts/patch_dino.py --dino-dir {DINO}').strip().splitlines()[-3], flush=True)
for p in ('patch_zoom.py', 'patch_trainonly.py'):
    print(sh(f'python /content/{p} {DINO}/main_dino.py').strip(), flush=True)
sh(f'cd {REPO} && python scripts/fetch_checkpoints.py --models A_dino_imagenet')
if not os.path.isdir('/content/frames'):
    sh(f'mkdir -p /content/frames && tar -xf {tar} -C /content/frames')
n = sum(1 for _, _, f in os.walk('/content/frames') for x in f if x.endswith('.jpg'))
assert n == 4286, n
print(n, 'frames OK', flush=True)
subprocess.Popen(f'cd {REPO} && for s in validation query reference_candidate; do python scripts/fetch_testset_images.py --split $s --require; done > /content/fetch.log 2>&1',
                 shell=True, start_new_session=True)
print(sh('nvidia-smi --query-gpu=name --format=csv,noheader').strip())
