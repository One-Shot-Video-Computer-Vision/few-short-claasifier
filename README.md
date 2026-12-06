# One-shot wildlife recognition with a video-fine-tuned backbone

Capstone project, team of 5. Deadline **10 December 2026**.

**Research question:** does fine-tuning a video self-supervised ViT (DoRA) on
unlabelled wildlife video improve **one-shot** species classification on
camera-trap images under domain shift?

One-shot means one reference image per species. Nothing is trained on labels at
any point: a frozen backbone turns each reference into a prototype, and a new
image is classified by cosine similarity to the 11 prototypes. The only training
in the project is self-supervised fine-tuning of the backbone on video.

| | |
|---|---|
| Fine-tuning data | MammalNet trimmed clips (YouTube), 429 clips, 9.37 h, 8 species |
| Test data | Caltech Camera Traps, 11 species, 140 camera locations |
| Domain shift studied | different camera / background, day vs night (infrared), near vs far |
| Architecture | ViT-S/16 throughout, 384-d features |

## Models compared

| ID | Model | Init | Fine-tuned on | Owner | State |
|----|-------|------|---------------|-------|-------|
| **A** | DINO ViT-S/16, ImageNet | -- | nothing | -- | done |
| **C** | DoRA fine-tuned on wildlife video | A | MammalNet **clips** | Task 1 | **needs a GPU run** |
| **D** (= A') | DINO fine-tuned on the same frames | A | MammalNet **frames** | Task 2 | **needs a GPU run** |
| ~~B~~ | DoRA pretrained on WT-Venice | -- | -- | -- | **unobtainable, see below** |

C vs A answers the research question. C vs D isolates the DoRA claim: video
method against image method, identical data, identical initialisation.

Also run as references by Task 3: HOG (H), supervised ResNet-50 (R1) and
DINO ResNet-50 (R2).

## Read this first: model B cannot be downloaded

All four DoRA checkpoints the upstream repo lists return **HTTP 404**, from both
`/uc?export=download` and `/file/d/<id>/view`. This is not Google Drive blocking
scripts -- a browser gets 404 too. There is no HuggingFace mirror, and the repo
has had no commit since 17 May 2024.

**[README_task3.md](README_task3.md) section A still says "Add pretrained DoRA
(B): do this next" and gives two of those dead links. That step cannot be
completed.** Reproducing B ourselves is also closed off: the released Venice
video is reported broken (blank after 1h50m of 3h40m), a commenter measured
2-3 days per epoch at the default 100 epochs, and nobody in the issue tracker
has reproduced the paper's numbers.

So the planned "C vs B = effect of fine-tuning" axis is gone. The replacement,
in [CLAUDE.md](CLAUDE.md) section 11.2, is to initialise both fine-tuned models
from DINO-ImageNet, which downloads fine. That is arguably a cleaner design than
the original, because B confounded the method with its pretraining corpus
(Venice street video), whereas A -> {C, D} varies one thing at a time.
**This needs the team's agreement**; it is one `--pretrained_weights` path.

## Status

| Task | Who | What | State |
|---|---|---|---|
| **1** | persons 1-2 | fine-tune DoRA -> **C**; extract frames for Task 2 | data + tooling **done**, training run pending |
| **2** | person 3 | fine-tune DINO on the same frames -> **D** | **23,134 frames ready**, training run pending |
| **3** | person 4 | one-shot / few-shot classifier, day-night and near-far labels, t-SNE | **done** |
| **4** | person 5 | test set, run every model, results tables, error analysis | candidate pool ready, final test set pending |

Everything that does not need a GPU is finished. The two fine-tuning runs are
the critical path, and both need a cloud GPU (Linux + NCCL; see
[README_task1.md](README_task1.md) for the Colab recipe).

## Results so far

Task 3, 550 test images, 11 classes, chance 9.1%, 100 reference draws
(full tables in [REPORT.md](REPORT.md)):

| Extractor | k=1 | k=5 | k=10 |
|---|---|---|---|
| H: HOG | 13.0 ± 2.8 | 17.3 ± 2.6 | 18.6 ± 2.5 |
| R1: ResNet-50, supervised | **21.3 ± 4.0** | 34.5 ± 3.0 | 37.4 ± 2.6 |
| R2: DINO ResNet-50 | 19.1 ± 3.7 | 30.8 ± 3.3 | 33.4 ± 3.1 |
| A: DINO ViT-S/16 | 20.5 ± 4.0 | **34.7 ± 3.4** | **38.1 ± 2.7** |

Model A also scores **macro 33.6%** on the k-NN checkpoint selector
(`scripts/knn_sanity.py`, validation split, camera-disjoint). That is the number
model C has to beat.

**The single most important finding so far** ([REPORT.md](REPORT.md) finding 1):
for every extractor, ~90% of a test image's nearest neighbours share its
*camera*, while only ~63% share its *species*. These features describe the
background more than the animal, and that is the main reason accuracy is low.
`outputs/figures/attention_A.png` shows the same thing directly: on coyote, the
model's attention sits on the fence posts, not the animal.

## Layout

```
src/            Task 3: classifier, feature extraction, t-SNE, day-night labels
runs/main/      Task 3: image lists, fixed reference draws, results, figures
cvdora/         Task 1: shared library (clip dataset, features, one-shot)
scripts/        Task 1: one job per script, all argparse-driven
outputs/        Task 1: manifests, locked test set, results, figures
data/           not in git -- 4.7 GB, shared drive
checkpoints/    not in git -- model weights
```

Two pipelines sit side by side on purpose. Task 3's `src/` is the project's
**canonical evaluation path**; Task 1's `cvdora/` was built independently and
agrees with it on model A within noise (20.5 ± 4.0 vs 19.1 ± 3.1, different
test sets), so it serves as a cross-check rather than a rival.

## Documentation

| File | What |
|---|---|
| [CLAUDE.md](CLAUDE.md) | **The source of truth.** Every decision, verified dataset figures, and section 11: findings checked against real code rather than assumed |
| [REPORT.md](REPORT.md) | Task 3 results: all tables, t-SNE figures, six findings |
| [README_task1.md](README_task1.md) | Task 1: runbook, Colab recipe, and the gotchas that will cost you a day each |
| [README_task3.md](README_task3.md) | Task 3: how to run the classifier, add a checkpoint, start from a fresh clone |

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

**Score a checkpoint** (Task 3 path, any model, no training):

```bash
.venv/bin/python src/extract.py --ext C --ckpt checkpoints/<file>.pth
.venv/bin/python src/run_experiments.py && .venv/bin/python src/tsne.py
```

**Classify your own images** with any backbone:

```bash
.venv/bin/python src/classify.py --images my_test.csv --ext A        # one-shot
.venv/bin/python src/classify.py --images my_photos/ --ext A --k 5   # few-shot
```

**Fine-tune** (Task 1, needs a cloud GPU) -- see
[README_task1.md](README_task1.md).

## Handing over a fine-tuned checkpoint

Task 1 and Task 2 deliver a file, not code. `src/extract.py` already accepts
DoRA's and DINO's save format: it reads `teacher` or `student` weights, strips
`module.` and `backbone.` prefixes, drops `head.*`, and **errors out rather than
silently loading a partly random model** if a ViT weight is missing. Verified:
DoRA's and DINO's `vision_transformer.py` declare identical parameter modules.

```bash
.venv/bin/python src/extract.py --ext C --ckpt checkpoints/C_run1/checkpoint.pth
.venv/bin/python src/extract.py --ext D --ckpt checkpoints/D_run1/checkpoint.pth
.venv/bin/python src/run_experiments.py && .venv/bin/python src/tsne.py
```

Every model is scored on the same saved reference draws (`episodes.json`), so
the comparison stays fair. Note that `run_experiments.py` **overwrites** the
result files and only uses models whose features are on disk -- rebuild all of
them after a fresh clone, or earlier models drop out of `summary.csv`.

## Rules the whole team relies on

- **Never tune on the test set.** Use the validation split (cameras disjoint
  from both references and queries) to choose checkpoints.
  `scripts/knn_sanity.py` refuses any other split without an explicit override.
- **Camera-trap images are never used for fine-tuning**, empty ones included.
- **C and D must see the same frames** and matched settings, or they are not
  comparable. `scripts/extract_frames.py` derives its frame list from the very
  same dataset index the DoRA run iterates, so pass it identical arguments.
- **References for the main result are daytime only**, or the day/night shift
  disappears.
- Report one-shot as **mean ± std over many reference draws**. A single draw has
  a std of 3-4 points and cannot distinguish two models.
- No data or checkpoints in git. The locked test-set file list does go in git.

## Limitations to report

No non-animal-video control (the "city video" model D was dropped); 11 classes;
only 3 species unseen in the video data; day/night labels approximate;
MammalNet's genus-level labels only approximate the camera-trap species; and
model B could not be obtained, so the comparison against the published DoRA
checkpoint is missing.
