# Runs on the Colab VM that already ran rn18.py (repo cloned, test images
# downloaded, /content/features/A.npz cached). Needs /part_a? chunks uploaded.
# Full fine-tune of ImageNet-supervised ResNet-18 with the DINO objective on
# Art's frames: every layer trainable, otherwise the CLAUDE.md config.
import glob, hashlib, os, subprocess, sys

REPO, DINO, O = '/content/repo', '/content/dino', '/content/out'
RUN = O + '/runs/r18_full'
SHA = '872deb3c1e9c758a022988c3efbaaab37cabb8dd2909fae78b26adae96718e0f'
MODE = sys.argv[1] if len(sys.argv) > 1 else 'train'


def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    if r.returncode: print(r.stdout[-3000:], r.stderr[-3000:]); raise SystemExit(c)
    return r.stdout


if MODE == 'train':
    tar = '/content/frames_art.tar'
    if not os.path.exists(tar):
        sh('cat ' + ' '.join(sorted(glob.glob('/part_a?'))) + f' > {tar}')
    assert hashlib.sha256(open(tar, 'rb').read()).hexdigest() == SHA
    if not os.path.isdir('/content/frames'):
        sh(f'mkdir -p /content/frames && tar -xf {tar} -C /content/frames')
    n = sum(1 for _, _, f in os.walk('/content/frames') for x in f if x.endswith('.jpg'))
    assert n == 4286, n
    if not os.path.isdir(DINO):
        sh(f'git clone -q https://github.com/facebookresearch/dino.git {DINO}')
    print(sh(f'cd {REPO} && python scripts/patch_dino.py --dino-dir {DINO}').strip().splitlines()[-3])
    import torch, torchvision
    torch.save(torchvision.models.resnet18(weights='IMAGENET1K_V1').state_dict(), '/content/r18.pth')
    assert not os.path.exists(RUN + '/checkpoint.pth'), 'run dir exists: would resume'
    os.makedirs(RUN, exist_ok=True)
    cmd = (f'cd {DINO} && torchrun --nproc_per_node=1 main_dino.py --arch resnet18 '
           f'--data_path /content/frames --output_dir {RUN} --pretrained_weights /content/r18.pth '
           f'--grayscale_prob 0.6 --epochs 11 --warmup_epochs 1 --warmup_teacher_temp_epochs 2 '
           f'--batch_size_per_gpu 8 --lr 0.0005 --out_dim 65536 --norm_last_layer false '
           f'--local_crops_number 6 --local_crops_size 112 --use_fp16 true --num_workers 8 '
           f'--saveckp_freq 1')
    open(RUN + '/cmd.txt', 'w').write(cmd)
    subprocess.Popen(f'{cmd} > {RUN}.out 2>&1; echo DONE >> {RUN}.out', shell=True, start_new_session=True)
    print('launched', flush=True)

else:  # eval: frozen R18 already cached as R18_sup; add every epoch, then pick + one-shot
    import json, numpy as np, torch, torchvision, importlib.util
    os.chdir(REPO); sys.path.insert(0, REPO)
    from cvdora.features import extract_features
    spec = importlib.util.spec_from_file_location('run_eval', 'scripts/run_eval.py')
    re_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(re_)
    paths = [r['path'] for r in re_.load_manifest('outputs/testset/testset_manifest.csv', 'data/cct_images')]
    F = '/content/features'
    names = []
    for c in sorted(glob.glob(RUN + '/checkpoint0???.pth')):
        name = f'R18ft@{int(os.path.basename(c)[10:14])}'
        names.append(name)
        if os.path.exists(f'{F}/{name}.npz'):
            continue
        sd = torch.load(c, map_location='cpu', weights_only=False)['teacher']
        sd = {k.replace('module.', '').replace('backbone.', ''): v for k, v in sd.items()
              if 'head.' not in k and 'last_layer' not in k}
        m = torchvision.models.resnet18(); m.fc = torch.nn.Identity()
        miss, unexp = m.load_state_dict(sd, strict=False)
        assert not miss, miss[:5]
        with torch.no_grad():
            f = extract_features(m.cuda().eval(), paths, batch_size=64, num_workers=8)
        np.savez(f'{F}/{name}.npz', feats=f, paths=np.array(paths))
    A = f'{REPO}/checkpoints/A_dino_imagenet.pth'
    allnames = ['A', 'R18_sup'] + names
    out = sh(f'python scripts/knn_sanity.py --models {A} ' + ' '.join(['c'] * (len(allnames) - 1)) +
             f' --names {" ".join(allnames)} --k 10 20 --feature-dir {F} --out {O}/knn_r18.json')
    mm = json.load(open(f'{O}/knn_r18.json'))['models']
    for n in allnames:
        print(f"{n:12s} {100*mm[n]['k']['10']['macro']:5.1f} {100*mm[n]['k']['20']['macro']:5.1f}")
    best = max(names, key=lambda n: (mm[n]['k']['10']['macro'], mm[n]['k']['20']['macro']))
    print('pick', best, flush=True)
    s = sh(f'python scripts/run_eval.py --models {A} c c --names A R18_sup {best} --k 1 5 --draws 200 '
           f'--feature-dir {F} --out-dir {O}/results_r18')
    print(s[s.rfind('model   '):], flush=True)
    t = sh(f'python scripts/find_edge.py --baseline A --challenger {best} --feature-dir {F} --out {O}/results_r18/edge.csv')
    i = t.find('ALL '); print(best, 'vs A |', t[i:i + 90])
