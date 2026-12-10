# Task 3: one-shot and few-shot animal classifier

Prototype classification on frozen backbone features, tested on Caltech Camera Traps (CCT).
No training happens here: each class prototype is the mean of its reference images' features,
and prediction is cosine similarity against every prototype.

- **Results and findings:** [REPORT.md](REPORT.md)
- **Plan page:** https://claude.ai/artifact/S5UZH1tTzsThP2zdB9U6gp

## Status

Job description: see [REPORT.md](REPORT.md#job-description).

| Job (งาน3) | Status | Where |
|---|---|---|
| One-shot: 1 reference image per species → prototype → cosine similarity → animal name, any model, no training | ✅ Done | `src/protonet.py`, `src/classify.py --k 1` |
| Few-shot: several reference images averaged into a prototype | ✅ Done | `src/classify.py --k 5` |
| Day/night (กลางวัน/คืน) and near/far (ใกล้/ไกล) labels on test images | ✅ Done | `ir`, `night`, `near` columns |
| t-SNE coloured by species | ✅ Done | `src/tsne.py` |
| Extra: 2 × 2 day/night and near/far experiments | ✅ Done | `src/run_experiments.py` (E3, E4) |
| Extra: animal crop and 5 reference models (E6) | ✅ Done | `src/extract.py --crop`, `src/classify.py --crop` |

Run so far with HOG (H), ResNet-50 supervised (R1), DINO ResNet-50 (R2) and DINO ViT-S/16 (A), plus
five reference models trained on bigger or biology data (V2S, V2B, CLIP, BIO, BIO2). Every model is
also run on the animal crop (`<ID>_crop`). Waiting on checkpoints: pretrained DoRA (B, manual
download), fine-tuned DoRA (C, persons 1–2) and fine-tuned DINO (D, person 3).

Best so far (11 classes, chance 9%):
- **Main models:** DINO ViT-S/16 (A) on the animal crop, 33.0% one-shot and 56.0% ten-shot (whole image: 20.5% and 38.1%).
- **Reference models:** DINOv2 ViT-B/14 on the crop, 51.3% one-shot and 71.7% ten-shot. BioCLIP 2 on the crop scores 62.0% and 81.9%,
  but its training data may overlap with CCT.
See [REPORT.md](REPORT.md) for every table and the findings.

## How to continue

Every command below runs from the project folder with `PY=.venv/bin/python`.

### A. Add pretrained DoRA (B): do this next

1. Ask persons 1–2 which DoRA checkpoint they fine-tune from (100 or 300 epochs). B must be the same
   one, or B vs C won't show what fine-tuning adds.
2. Download it in a browser (Google Drive blocks scripted downloads):
   - 100 epochs: https://drive.google.com/file/d/1lkgfwyWWpzG0jKbn8h3zNhZJYxJOjqnN/view
   - 300 epochs: https://drive.google.com/file/d/1wo90aVHcIBVvkkI3hDDf--Hz7aCNCqg2/view
3. Save it as `checkpoints/dora_venice_100ep.pth` (or `dora_venice_300ep.pth`).
4. Run (whole image and animal crop):
   ```bash
   $PY src/extract.py --ext B --ckpt checkpoints/dora_venice_100ep.pth
   $PY src/extract.py --ext B --ckpt checkpoints/dora_venice_100ep.pth --crop
   $PY src/run_experiments.py && $PY src/tsne.py && $PY src/neighbours.py
   ```
5. Check the new `B` rows in `runs/main/results/summary.csv` and the new t-SNE panel, then add them to
   `REPORT.md` and push.

### B. When the fine-tuned checkpoints arrive (C, D)

```bash
for X in "" --crop; do
  $PY src/extract.py --ext C --ckpt checkpoints/<persons 1-2 file>.pth $X
  $PY src/extract.py --ext D --ckpt checkpoints/<person 3 file>.pth $X
done
$PY src/run_experiments.py && $PY src/tsne.py && $PY src/neighbours.py
```

- Every model is scored on the same reference images (`episodes.json`), so the comparison is fair.
- The checkpoint must be a ViT-S/16. `teacher` weights and `module.`/`backbone.` prefixes are handled.
- If loading stops with "weights missing from checkpoint", ask the owner how the file was saved.

### C. Starting from a fresh clone (another computer)

Images and features are not in git. `run_experiments.py`, `tsne.py` and `neighbours.py` only use
models whose features are on disk, **and they overwrite the result files**. Rebuild the features of
every model first, or the old models drop out of `summary.csv`.

```bash
# 1. Setup and metadata: see "Setup" below
$PY src/download.py                                  # images in images.csv, ~1.2 GB
for E in H R1 R2 A V2S V2B CLIP BIO BIO2; do
  $PY src/extract.py --ext $E && $PY src/extract.py --ext $E --crop
done                                                 # about 40 min on an M-series Mac
# 2. then B, C, D as in A and B above
```

### D. Person 5: predict animals in your own test set

Only "Setup" below is needed. Images download automatically.

```bash
$PY src/classify.py --images my_test.csv --ext A                     # one-shot
$PY src/classify.py --images my_test.csv --ext A --k 5               # few-shot
$PY src/classify.py --images my_test.csv --ext C --ckpt checkpoints/<file>.pth
$PY src/classify.py --images my_test.csv --ext A --crop              # cut to the animal first
```

- `my_test.csv` needs a `file_name` column of CCT file names. A `label` column is optional and is
  filled in from CCT.
- Output: `runs/main/results/classify_<model>_k<k>.csv`, one row per image with the prediction, the
  top-5 scores and the day/night and near/far labels.
- The script also prints accuracy split by day/night and near/far.
- `--crop` uses the CCT box of each image. Images without a box (not from CCT) stay whole.

### E. Rerun everything on a Colab A100 (for the evaluation)

`run_all.sh` does the whole chain in one go: packages, weights, CCT metadata, images, features of
the best 4 models (A, V2S, V2B, BIO2) on the whole image and the animal crop, E1–E4, t-SNE,
nearest neighbours, and a zip of the results.

1. **Weights (optional, 2.1 GB):** upload the `fsc_weights` folder to Google Drive as
   `MyDrive/fsc_weights`. It holds `dino_deitsmall16_pretrain.pth` (A),
   `dinov2_vits14_pretrain.pth` (V2S), `dinov2_vitb14_pretrain.pth` (V2B) and `bioclip-2/` (BIO2).
   The script checks every file against `weights.sha256`. Without the folder, the same files
   download from their official sources.
2. **Colab:** Runtime → Change runtime type → A100 GPU, then run this cell:
   ```python
   from google.colab import drive; drive.mount('/content/drive')
   !test -d /content/fsc || git clone -q https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git /content/fsc
   !cd /content/fsc && WEIGHTS=/content/drive/MyDrive/fsc_weights bash run_all.sh
   from google.colab import files; files.download('/content/fsc/task3_results.zip')
   ```
3. **Output:** `task3_results.zip` with `runs/main/results/` (summary, per-class, top-5 predictions
   per test image, neighbours, t-SNE, prototype banks), `images.csv` and `episodes.json`.

- Finished steps are skipped, so if the cell stops, run it again in the same runtime. A new runtime
  starts from an empty disk.
- `EXTS="A V2B"` picks other models; any ID from the Extractors table works.
- Numbers can differ from REPORT.md in the last decimal: GPU and Mac arithmetic round differently.

## Setup

Use Python 3.10 or newer. On Apple Silicon, use a native arm64 Python such as Homebrew's: an x86
Python under Rosetta only gets an old torch. This project was run with Python 3.14 and torch 2.15.

```bash
python3 -m venv .venv        # here: /opt/homebrew/bin/python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

CCT metadata goes in `data/meta/` (not in git, about 160 MB):

```bash
mkdir -p data/meta && cd data/meta
curl -LO https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_camera_traps.json.zip
unzip caltech_camera_traps.json.zip     # -> caltech_images_20210113.json
curl -LO https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/labels/caltech_bboxes_20200316.json
curl -LO https://storage.googleapis.com/public-datasets-lila/caltechcameratraps/CaltechCameraTrapsSplits_v0.json
```

Images (`data/images/`) and features (`runs/main/features/`) are not in git either.
`src/download.py` fetches the images listed in `runs/main/images.csv`, and `src/extract.py` rebuilds the features.

## Full pipeline (already run, for reference)

Steps 1–3 are final: `runs/main/images.csv` and `episodes.json` are in git. Don't rerun them,
or the image list and reference draws can change.

```bash
PY=.venv/bin/python
$PY src/build_lists.py        # 1. choose images from metadata -> runs/main/images.csv
$PY src/download.py           # 2. download only those images -> data/images/
$PY src/check_night.py        # 3. fix day/night labels from the image itself
$PY src/extract.py --ext H    # 4. features, one file per extractor
$PY src/extract.py --ext R1
$PY src/extract.py --ext R2
$PY src/extract.py --ext A
$PY src/extract.py --ext B --ckpt checkpoints/dora_venice_100ep.pth
$PY src/extract.py --ext A --crop   # same, on the animal box -> extractor "A_crop"
$PY src/run_experiments.py    # 5. E1-E4 -> runs/main/results/
$PY src/tsne.py               # 6. t-SNE figures -> runs/main/results/
$PY src/neighbours.py         # 7. nearest-neighbour check: camera vs species
```

## Predict animals in any images (for Task 4)

`src/classify.py` runs the whole chain on any images with any model: reference images → prototypes;
each image → features → cosine similarity → animal name, plus day/night and near/far labels.

```bash
$PY src/classify.py --images test.csv --ext A                 # one-shot, DINO ViT-S/16
$PY src/classify.py --images test.csv --ext A --k 5           # few-shot, 5 reference images per species
$PY src/classify.py --images test.csv --ext C --ckpt <file>   # any checkpoint
$PY src/classify.py --images my_photos/ --ext A               # a folder of images
$PY src/classify.py --images test.csv --ext A --crop          # cut each image to its animal first
```

- `--images`: a CSV with `file_name` (CCT; missing images are downloaded) or `path`, plus an optional `label`, or a folder.
- Reference images default to the same draw for every model. Use `--support <csv>` for your own, or `--bank <npz>` to reuse saved prototypes.
- Output: `runs/main/results/classify_<ID>_k<k>.csv`, with `pred`, `correct`, `top1`–`top5`, `score1`–`score5`, `ir`, `night`, `box_frac`, `near` and `cropped` per image, plus the prototype bank `..._bank.npz`.
- It prints accuracy split by day/night and near/far.
- `$PY src/classify.py --help` shows every option.

Add `--run smoke` with small sizes to test the whole chain quickly.

## Extractors

| ID | Extractor | Source |
|---|---|---|
| H | HOG, 128x128 grayscale, 8100-d | scikit-image |
| R1 | ResNet-50, ImageNet supervised, 2048-d | torchvision |
| R2 | DINO ResNet-50, self-supervised, 2048-d | `torch.hub` facebookresearch/dino |
| A | DINO ViT-S/16, self-supervised on images, 384-d | `torch.hub` facebookresearch/dino |
| B / B300 | DoRA ViT-S/16, WT-Venice 100 / 300 epochs | DoRA repo (Google Drive, download by hand) |
| C | DoRA fine-tuned on MammalNet | persons 1-2 |
| D | DINO fine-tuned | person 3 |
| V2S / V2B | DINOv2 ViT-S/14 / ViT-B/14, 142M curated web images | `torch.hub` facebookresearch/dinov2 |
| CLIP | CLIP ViT-B/16, OpenAI image–text | `open_clip` |
| BIO | BioCLIP ViT-B/16, TreeOfLife-10M (iNat21, BIOSCAN, EOL) | `open_clip` `hf-hub:imageomics/bioclip` |
| BIO2 | BioCLIP 2 ViT-L/14, TreeOfLife-200M | `open_clip` `hf-hub:imageomics/bioclip-2` |
| `<ID>_crop` | Any of the above on the animal box: largest CCT box + 15% margin per side | `extract.py --crop` |

V2S–BIO2 are reference models (`REFERENCE` in `src/common.py`), outside the DoRA vs DINO
comparison. BIO2's training data includes about 618K GBIF camera-trap images; overlap with CCT is
not confirmed either way, so treat its numbers as an upper reference. Camera-trap classifiers trained
on LILA data (e.g. SpeciesNet) were left out on purpose: LILA includes CCT itself.

All torch extractors get the same input: plain resize to 224x224 (no centre crop) and ImageNet
mean/std (CLIP and BioCLIP use their own mean/std). Features are L2-normalized. R1 has seen labelled ImageNet examples of some of these
species (coyote, grey fox, skunk), so treat it as a supervised reference, not a fair rival.

Checkpoints for B-D are loaded with `teacher` weights when present, `module.`/`backbone.`
prefixes stripped and `head.*` dropped. Loading stops with an error if any ViT weight is missing.

## Data choices

- 11 classes: coyote, deer, rabbit, opossum, raccoon, bobcat, dog, squirrel, cat, skunk, fox.
- Full CCT, recommended location split: support from the 100 train locations, all queries from
  the 40 val locations (no shared cameras).
- Images with exactly one of the 11 species and a bounding box; one random frame per `seq_id`.
- Near/far: largest box area / image area, split at each class's median over all boxed images.
- Day/night: night = infrared (R = G = B) **or** a night hour (before 06:00 or from 18:00).
  The hour alone is wrong for some cameras (12:xx AM stored as hour 12), and white-flash
  cameras take colour photos at night.

## Experiments

| ID | What | Support (train) | Query (val) |
|---|---|---|---|
| E1 | One-shot | 1 per class | `test_candidate` (50 per class) |
| E2 | Few-shot, k = 1, 5, 10 | k per class | `test_candidate` |
| E3 | Day/night 2x2, k = 1, 5 | from day or night | 20 per class per cell from `e3_query` |
| E4 | Near/far 2x2, k = 1, 5 | from near or far | 20 per class per cell from `e4_query` |
| E5 | t-SNE | prototypes from all support images | `test_candidate` |
| E6 | Every experiment above on the animal crop (`<ID>_crop` rows) | same | same |

Each setting runs 100 random support draws (fixed seed) and reports mean ± std. E1/E2 are also
reported with SimpleShot centering (CL2N). Classes without 20 query images and 5 support images
in every cell of E3/E4 are left out of that experiment, and the script prints which.

## Outputs (`runs/main/`)

| File | What |
|---|---|
| `images.csv` | Every image used, with label, split, role flags, day/night, near/far |
| `support.csv`, `test_candidate.csv`, `e3_query.csv`, `e4_query.csv` | Same, one file per role |
| `episodes.json` | The fixed support draws for every experiment |
| `features/feats_<ID>.npz` | Features per extractor: `feats`, `image_ids` (same row order as `images.csv`), `ckpt`. Not in git |
| `results/summary.csv` | Accuracy mean ± std per extractor, experiment, k and cell |
| `results/per_class.csv` | E1/E2 accuracy per class |
| `results/predictions_test.csv` | Top-5 names and scores per test image (episode 0), for error analysis |
| `results/neighbours.csv` | How often an image's nearest neighbour shares its camera, species or day/night |
| `results/classify_<ID>_k<k>.csv` | Output of `src/classify.py`: prediction and labels per image (+ `_bank.npz`) |
| `results/banks/*.npz` | Saved prototype banks (`load_bank` / `predict` in `src/protonet.py`) |
| `results/tsne_species.png`, `results/tsne_daynight.png` | t-SNE figures |

`test_candidate.csv` is a candidate pool. Person 5 owns the final test set.
