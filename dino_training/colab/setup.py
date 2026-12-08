# Runs on the Colab VM (colab exec -f setup.py). Idempotent: safe to re-run
# after a dropped session; it only redoes what is missing.
import os, subprocess

REPO, DINO = '/content/repo', '/content/dino'
DRIVE = '/content/drive/MyDrive/cv'
TAR = DRIVE + '/frames_art.tar'


def sh(cmd):
    print('$', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


assert os.path.isdir('/content/drive/MyDrive'), 'Drive not mounted: run colab drivemount first'
os.makedirs(DRIVE, exist_ok=True)

if not os.path.isdir(REPO):
    sh(f'git clone -q -b task1b-training https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git {REPO}')
if not os.path.isdir(DINO):
    sh(f'git clone -q https://github.com/facebookresearch/dino.git {DINO}')
sh(f'cd {REPO} && python scripts/patch_dino.py --dino-dir {DINO}')
sh(f'cd {REPO} && python scripts/fetch_checkpoints.py --models A_dino_imagenet')
sh(f'ls -l {REPO}/checkpoints/')

if not os.path.isdir('/content/frames'):
    assert os.path.exists(TAR), f'{TAR} missing: upload frames_art.tar first'
    sh(f'mkdir -p /content/frames && tar -xf {TAR} -C /content/frames')
n = sum(1 for _, _, f in os.walk('/content/frames') for x in f if x.endswith('.jpg'))
assert n == 4286, n
print(n, 'frames OK')
sh('nvidia-smi --query-gpu=name,memory.total --format=csv')
