# Runs on the VM. Day (colour) vs night (infrared) one-shot accuracy and
# confusion matrices, replaying run_eval.py's exact draws (same manifest order,
# same rng seed, same pick order) so the accuracies match its colour/IR columns.
# Day/night is the MEASURED pixel flag (ir_flags.csv), not the timestamp column.
# Usage: python confmat.py NAME [NAME ...]   (features at /content/features/NAME.npz)
import csv, importlib.util, os, sys
from collections import defaultdict
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO, F, OUT = '/content/repo', '/content/features', '/content/out/confmat'
os.makedirs(OUT, exist_ok=True); os.chdir(REPO); sys.path.insert(0, REPO)
from cvdora.oneshot import prototypes_from, predict
spec = importlib.util.spec_from_file_location('run_eval', 'scripts/run_eval.py')
re_ = importlib.util.module_from_spec(spec); spec.loader.exec_module(re_)
def load_rows():
    # Same rows and order as run_eval.load_manifest, without needing the image
    # files on disk: build each path the same way and keep those present in the
    # cached feature file (every cache here was built with all 5,254 images).
    out = []
    for r in csv.DictReader(open('outputs/testset/testset_manifest.csv', encoding='utf-8')):
        r['path'] = os.path.join('data/cct_images', r['split'], r['species'], r['file_name'].replace('/', '_'))
        out.append(r)
    return out


rows = load_rows()
ir = re_.load_ir('outputs/testset/ir_flags.csv')
paths = [r['path'] for r in rows]
ref = [r for r in rows if r['split'] == 'reference_candidate']
qry = [r for r in rows if r['split'] == 'query']
idx = {r['image_id']: i for i, r in enumerate(rows)}
rl = np.array([r['species'] for r in ref]); ql = np.array([r['species'] for r in qry])
mod = np.array([ir.get(r['image_id'], '') for r in qry])
classes = sorted(set(rl))
ci = {c: i for i, c in enumerate(classes)}
N_DRAWS, SEED = 200, 0

summary, CM, ACC = [], {}, {}
for name in sys.argv[1:]:
    z = np.load(f'{F}/{name}.npz', allow_pickle=True)
    assert list(z['paths']) == paths, f'{name}: cache paths differ from manifest'
    feats = z['feats']
    rf, qf = feats[[idx[r['image_id']] for r in ref]], feats[[idx[r['image_id']] for r in qry]]
    pool = defaultdict(list)
    for i, lab in enumerate(rl):
        pool[lab].append(i)
    rng = np.random.default_rng(SEED)
    cm = {m: np.zeros((len(classes), len(classes)), np.int64) for m in ('colour', 'ir')}
    acc = defaultdict(list)
    for _ in range(N_DRAWS):
        picks = {c: rng.choice(pool[c], size=1, replace=False).tolist() for c in classes}
        protos, cls = prototypes_from(rf, rl, picks)
        pred, _ = predict(qf, protos, cls)
        for m in ('colour', 'ir'):
            sel = mod == m
            acc[m].append(float((pred[sel] == ql[sel]).mean()))
            np.add.at(cm[m], ([ci[c] for c in ql[sel]], [ci[c] for c in pred[sel]]), 1)
    line = (f'{name:14s} colour {100*np.mean(acc["colour"]):.1f} +/- {100*np.std(acc["colour"]):.1f}  '
            f'ir {100*np.mean(acc["ir"]):.1f} +/- {100*np.std(acc["ir"]):.1f}  '
            f'(n colour {int((mod=="colour").sum())}, ir {int((mod=="ir").sum())})')
    print(line, flush=True); summary.append(line)

    fig, axes = plt.subplots(1, 2, figsize=(17, 7.5))
    for ax, m, title in ((axes[0], 'colour', 'Day (colour)'), (axes[1], 'ir', 'Night (infrared)')):
        c = cm[m]; pct = 100 * c / np.clip(c.sum(1, keepdims=True), 1, None)
        with open(f'{OUT}/{name}_{m}.csv', 'w', newline='') as fh:
            w = csv.writer(fh); w.writerow(['true\\pred'] + classes)
            for i, cl in enumerate(classes): w.writerow([cl] + [f'{v:.1f}' for v in pct[i]])
        ax.imshow(pct, cmap='Blues', vmin=0, vmax=100)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, f'{pct[i, j]:.0f}', ha='center', va='center', fontsize=8,
                        color='white' if pct[i, j] > 55 else 'black')
        n_q = (mod == m).sum()
        ax.set_title(f'{name}: {title}, acc {100*np.mean(acc[m]):.1f}%  ({n_q} queries x {N_DRAWS} draws)')
        ax.set_xticks(range(len(classes)), classes, rotation=45, ha='right')
        nrow = [int(((ql == cl) & (mod == m)).sum()) for cl in classes]
        ax.set_yticks(range(len(classes)), [f'{cl} (n={k})' for cl, k in zip(classes, nrow)])
        ax.set_xlabel('predicted'); ax.set_ylabel('true')
    fig.tight_layout(); fig.savefig(f'{OUT}/{name}.png', dpi=110); plt.close(fig)
    CM[name] = {m: 100 * cm[m] / np.clip(cm[m].sum(1, keepdims=True), 1, None) for m in cm}
    ACC[name] = {m: np.diag(CM[name][m]) for m in cm}
open(f'{OUT}/summary.txt', 'w').write('\n'.join(summary) + '\n')

# Before/after: first name = before, every later name = after.
if len(sys.argv) > 2:
    b = sys.argv[1]
    nrow = {m: [int(((ql == cl) & (mod == m)).sum()) for cl in classes] for m in ('colour', 'ir')}
    for a in sys.argv[2:]:
        fig, ax = plt.subplots(2, 2, figsize=(17, 14))
        for col, m, title in ((0, 'colour', 'Day (colour)'), (1, 'ir', 'Night (infrared)')):
            d = CM[a][m] - CM[b][m]
            x = ax[0, col]; x.imshow(d, cmap='RdBu', vmin=-15, vmax=15)
            for i in range(len(classes)):
                for j in range(len(classes)):
                    x.text(j, i, f'{d[i, j]:+.0f}', ha='center', va='center', fontsize=8)
            x.set_title(f'{title}: {a} minus {b} (pp). Diagonal blue = more correct')
            x.set_xticks(range(len(classes)), classes, rotation=45, ha='right')
            x.set_yticks(range(len(classes)), [f'{cl} (n={k})' for cl, k in zip(classes, nrow[m])])
            x.set_xlabel('predicted'); x.set_ylabel('true')
            y = ax[1, col]; w = 0.4; pos = np.arange(len(classes))
            y.bar(pos - w / 2, ACC[b][m], w, label=f'before: {b}', color='#9aa7b8')
            y.bar(pos + w / 2, ACC[a][m], w, label=f'after: {a}', color='#2f6db3')
            y.set_xticks(pos, [f'{cl}\nn={k}' for cl, k in zip(classes, nrow[m])], fontsize=8)
            y.set_ylabel('per-class accuracy %'); y.legend()
            y.set_title(f'{title}: per-class accuracy, before vs after')
        fig.tight_layout(); fig.savefig(f'{OUT}/diff_{a}_vs_{b}.png', dpi=100); plt.close(fig)
        with open(f'{OUT}/diff_{a}_vs_{b}.csv', 'w', newline='') as fh:
            w_ = csv.writer(fh); w_.writerow(['class', 'n_day', 'day_before', 'day_after', 'n_night', 'night_before', 'night_after'])
            for i, cl in enumerate(classes):
                w_.writerow([cl, nrow['colour'][i], f"{ACC[b]['colour'][i]:.1f}", f"{ACC[a]['colour'][i]:.1f}",
                             nrow['ir'][i], f"{ACC[b]['ir'][i]:.1f}", f"{ACC[a]['ir'][i]:.1f}"])
