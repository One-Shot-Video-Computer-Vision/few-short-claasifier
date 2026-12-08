# Fine-tuning DINO on MammalNet frames: can it beat the pretrained model?

8-9 December 2026. Branch `dino-training`. Everything here was run on Colab (L4 GPU)
through the Google Colab CLI from a laptop terminal; every number is measured, and the
files behind each table are in `results/`.

**Short answer: no.** Three fine-tuning variants of the project recipe, weight blends, two
literature-driven variants, two ResNet-50s, two ResNet-18s (one fully fine-tuned) and a
feature ensemble were all measured, and none beats the frozen DINO
ImageNet ViT-S/16 (model A) on the validation k-NN proxy or on the one-shot metric. The
analysis did find *why* every model is stuck near 19%: one-shot matching is dominated by
whether the single reference image is colour or infrared, not by the animal.

---

## 1. Task and rules

- **Question.** Can fine-tuning DINO ViT-S/16 on unlabelled MammalNet video frames make it a
  better *one-shot* camera-trap species classifier than the frozen ImageNet checkpoint?
- **One-shot protocol.** 1 reference image per species (11 species), each query labelled by
  its nearest reference (cosine on the [CLS] feature). No classifier is trained. Reported as
  the mean over 200 random reference draws; models are compared **paired on the same draws**
  (`scripts/find_edge.py`).
- **Model selection** (epoch, blend weight, variant) uses only the **validation** cameras:
  k-NN macro top-1 (k=10/20) on 1,628 images, cameras disjoint from reference and query per
  species. The one-shot test on the 3,300 query images is run once, on the chosen model.
- **Never** train on camera-trap images. Training data = MammalNet frames only.
- **One factor per run**, so every difference has one cause.

## 2. Data

| | |
|---|---|
| training | Art's MammalNet bundle: **4,286 frames, 600 clips, 10 class folders** (labels unused). Received as a Windows zip with literal backslashes in file names; repacked into `<class>/<file>.jpg` and tarred (`frames_art.tar`, 144 MB, sha256 `872deb3c...718e0f`). All 4,286 frames used. `train_frames.csv` lists 4,258 -- 28 frames (bobcat 8, squirrel 8, rodent 6, dog 3, fox 3) are left out there for an unknown reason; **open question for Pete/Art**. |
| validation | Caltech Camera Traps, 1,628 images, 60 cameras (k-NN: 715 bank / 564 query images) |
| reference pool | 326 images, 55 cameras |
| query (test) | 3,300 images, 110 cameras, 300 per species |
| proxies | `coyote_proxy` = wolf, `rabbit_proxy` = hare (MammalNet has neither coyote nor cottontail) |

Cameras are disjoint between splits **within each species** (checked: 0 overlap for all 11);
across species, splits share locations (validation and query share 49), so a background may
be seen in validation under a different species.

## 3. Setup

- **Colab CLI** (`google-colab-cli` 0.8.1, `colab new --gpu L4`, `colab exec`, `colab upload`).
  Large files go up in 20 MB chunks (`split -b 20m`), uploads land in `/`, not `/content`.
  Long jobs are launched detached on the VM (`setsid nohup`) and polled.
- **DINO** = upstream `facebookresearch/dino` + the project's `scripts/patch_dino.py` (7 edits:
  pretrained init, freeze_blocks, init_from, local_crops_size, grayscale_prob, torch.load).
  Two extra patches written here: `colab/patch_zoom.py` and `colab/patch_trainonly.py`.
- **Base config** (CLAUDE.md sec. 3, identical in every run): ViT-S/16 from DINO ImageNet,
  batch 8, `--lr 0.0005` (peak 1.5625e-5), fp16, 65,536-dim head, `norm_last_layer false`,
  6 local crops at 112 px, `--grayscale_prob 0.6`, warmup 1 of 11 epochs, save every epoch.
  Two stages: **LP** (head only, 5 epochs) then **FT** (`--init_from`, blocks 0-8 frozen).
- **Sanity gates passed**: A reproduces 33.6% / 35.1% on validation and 19.1% one-shot;
  our base run reproduces Pete's run `AG` to 0.1 pp at every epoch (deterministic, seed 0 --
  so it is a reproduction, not a second seed).
- Cost: about 7 Colab compute units in total (47.6 -> 40.6).

## 4. Experiments and results

### 4.1 Project recipe and three variants (ViT-S/16, one factor each)

| run | change vs base | validation k=10 by epoch | best k=10 / k=20 |
|---|---|---|---|
| **A** | no fine-tuning | -- | **33.6 / 35.1** |
| base | = Pete's AG recipe | 32.4, 29.7, 28.4, ... | 32.4 / 33.9 @0 |
| zoom | + zoom-out augmentation: global crop 2 shrunk 1-4x into a blurred canvas, p=0.5 (the camera-trap animal fills 3.1% of the frame, MammalNet's fills the shot) | 32.1, 29.5, 27.9, 27.9, 28.3, 27.6 | 32.1 / 34.3 @0 |
| frozenT | + `--momentum_teacher 1.0` (teacher fixed = A; student scored, since the teacher never moves) | 31.3, 30.2, 29.9, 28.9 | 31.3 / 33.9 @0 |

Every run peaks at its first checkpoint and declines. Validation noise: deer has 13
validation queries, so one image is about 0.7 pp of macro accuracy.

### 4.2 Weight blend (WiSE-FT), no training

theta = (1-a) A + a fine-tuned, grid fixed in advance (a = 0.25 / 0.5 / 0.75 / 1.0; a=1
reproduces the source checkpoint exactly, which validates the blending code).

| blend | k=10 | k=20 |
|---|---|---|
| A + base@0, a=0.25 / 0.5 / 0.75 | 33.6 / 33.1 / 32.6 | 35.1 / 34.4 / 34.0 |
| A + zoom@0, a=0.25 / 0.5 / 0.75 | **33.5** / 33.2 / 32.8 | **35.4** / 34.8 / 34.4 |

### 4.3 Literature-driven variants (which parameters train)

| run | trains | from | validation k=10 by epoch 0..10 |
|---|---|---|---|
| early3 | patch embed + blocks 0-2 (5.7M params) | Surgical fine-tuning, Lee et al. ICLR 2023: for input-level shift, tune early layers | 32.1 31.9 32.7 31.6 32.3 31.2 31.8 32.3 33.1 **33.2** 33.2 |
| norm | LayerNorm only (19,200 params) | HPT-BN, Reed et al. WACV 2022: < 10k images, update only norms | 33.6 33.6 **33.6** 33.6 33.6 33.5 ... 33.5 |

early3 is the only run in the project whose curve does not collapse (late-block tuning ends
at 26.1; early3 ends at its best). norm is a no-op at this learning rate -- it stays A.

### 4.4 Other backbones (frozen unless stated)

| model | features | validation k=10 / k=20 |
|---|---|---|
| ResNet-50, supervised ImageNet (torchvision V2) | 2048 | 25.2 / 25.4 |
| ResNet-50, DINO self-supervised | 2048 | 27.8 / 27.7 |
| ResNet-18, supervised ImageNet (torchvision V1) | 512 | 20.5 / 22.7 |
| ResNet-18, **all layers** fine-tuned with DINO on the frames, 11 epochs | 512 | best 18.3 / 18.4 @0, then 15-17 |
| A + ResNet-50 supervised (concatenated, equal weight fixed in advance) | 2432 | 31.0 / 32.0 |

### 4.5 The one-shot test (3,300 queries, 200 draws, paired with A)

| model | k=1 | k=5 | day (colour) | night (IR) | paired diff vs A | sd | draws won |
|---|---|---|---|---|---|---|---|
| **A: DINO ViT-S/16, frozen** | **19.1 +/- 3.1** | **24.4** | **20.9** | **18.0** | -- | -- | -- |
| base@0 (= Pete's AG@0) | 18.7 | 23.9 | 20.5 | 17.6 | -0.42 | 0.37 | 12% |
| zoom@0 | 18.7 | 23.8 | 20.5 | 17.6 | -0.41 | 0.38 | 14% |
| blend A + zoom@0, a=0.25 | 19.0 | 24.3 | 20.8 | 17.9 | -0.11 | 0.14 | 19% |
| early3@9 | 18.7 | 23.1 | 21.1 | 17.2 | -0.47 | 1.26 | 32% |
| norm@2 | 19.1 | 24.4 | 20.9 | 18.0 | -0.01 | 0.06 | 34% |
| ResNet-50 supervised | 19.0 | 23.6 | 21.8 | 17.2 | -0.18 | 2.44 | 46% |
| ResNet-50 DINO | 16.6 | 18.9 | 16.7 | 16.5 | -2.52 | 2.42 | 13% |
| ResNet-18 supervised | 17.0 | 19.2 | 17.7 | 16.5 | -2.16 | 2.55 | 19% |
| ResNet-18 fully fine-tuned @0 | 15.8 | 17.8 | 15.9 | 15.6 | -3.38 | 2.32 | 8% |
| A + ResNet-50 sup. *(exploratory, see below)* | 19.6 | 25.1 | 22.1 | 18.1 | +0.52 | 1.44 | 62% |

No model clears the bar (paired mean >= 2 sd and >= 80% of draws) overall or in any of the
27 slices `find_edge.py` searches. The **A + ResNet-50 ensemble is not a valid result**: it
scored *below* A on validation (31.0 vs 33.6), so the selection rule would have rejected it;
it was tested anyway, and even then +0.52 pp with sd 1.44 is noise.

The base@0 number is the **first one-shot measurement of any fine-tuned model** in this
project (CLAUDE.md sec. 8 listed it as missing).

### 4.6 Day/night confusion matrices: why everything sits near 19%

`colab/confmat.py` replays exactly the 200 draws `run_eval.py` uses (its colour/IR
accuracies are reproduced to the decimal) and sums an 11x11 confusion matrix separately for
colour and infrared queries. Day/night is the **pixel-measured** IR flag, not the timestamp.

The infrared share of each species' **reference pool** decides most errors:

| | squirrel | deer | rabbit | bobcat | cat | dog | fox | coyote | raccoon | opossum | skunk |
|---|---|---|---|---|---|---|---|---|---|---|---|
| references that are IR | **0%** | 10% | 20% | 27% | 30% | 40% | 67% | 70% | 90% | **100%** | **100%** |

- **Day:** the all-colour squirrel reference absorbs colour queries. Model A predicts
  "squirrel" for 46% of colour cats (n=124), 36% of rabbits (n=122), 22% of bobcats (n=104).
- **Night:** the all-IR opossum and skunk references absorb IR queries. A predicts "opossum"
  for 37% of IR cats (n=176), 30% of raccoons (n=299), 20% of bobcats (n=196).
- The same pattern appears in every backbone. The model matches the *type of image* (colour
  vs infrared) more than the animal, and the reference split hands some classes only one type.

Rows with very few images are noise and should be ignored: day raccoon n=1, day opossum n=4,
night squirrel n=4, night dog n=11 (row labels in the figures carry n).

### 4.7 Before vs after fine-tuning (ViT, per class)

Difference matrices *after minus before*, same 200 draws (`results/beforeafter/`):

- **base@0 vs A:** every cell within about +/-2 pp; every class loses a little (deer the most,
  -1.6 day / -1.7 night) and none improves. Fine-tuning lowered the level and left the
  error structure unchanged -- the "same shape as A" outcome in `outputs/results/predictions.md`.
- **early3@9 vs A:** the whole *predicted squirrel* column turns blue in daytime (+3 to +6 pp
  in every row) and the *predicted opossum* column at night (+2 to +4). Squirrel's daytime
  accuracy rises 30.1 -> 36.4 only because more colour images of every species are now called
  squirrel; bobcat, coyote, deer, rabbit fall 2-3 pp each. Tuning the early layers made the
  model *more* sensitive to colour vs infrared -- the opposite of what grayscale 0.6 is for.

## 5. Findings

1. **Nothing beats frozen DINO ViT-S/16.** Best fine-tuned one-shot is 18.7% vs 19.1%; best
   anything (blend, norm-only) ties A by being almost exactly A.
2. **Fine-tuning on MammalNet lowers the level without changing what the model is good at**
   (per-class and per-slice profiles keep A's shape).
3. **Where in the network you tune matters for stability, not for the result.** Late blocks
   collapse (32 -> 26); early blocks hold (31-33) but amplify the colour/IR shortcut; norms
   alone at this lr do nothing.
4. **Greyscale 0.6 did not buy infrared accuracy.** Every fine-tuned ViT is at or below A on
   IR queries (17.1-17.9 vs 18.0). This bears on pre-registered prediction H4 for the DINO side.
5. **ViT beats CNN under the same DINO method** (one-shot -2.5 pp for ResNet-50, 87% of draws),
   and full fine-tuning hurts ResNet-18 as it hurts the ViT.
6. **The biggest single error source is the reference split, not the backbone:** classes whose
   references are all colour (squirrel) or all IR (opossum, skunk) become sinks for that modality.
7. **The validation k-NN proxy can mis-rank backbones:** ResNet-50 supervised is -8.4 pp vs A
   on k-NN but -0.1 pp on one-shot. Every checkpoint in this project was selected on k-NN.

## 6. Limitations

- One seed per run. base reproduces Pete's AG bit-exactly; early3 does not (rerun 32.6/33.9 vs
  33.2/34.6 on validation, likely non-deterministic GPU kernels once the patch-embedding conv
  trains) -- about 0.6 pp of run-to-run noise.
- Validation is small per class (deer 13, cat 18 queries), so k-NN differences under ~1 pp are
  one or two images.
- frozenT compares a raw student against the base run's EMA teacher, not like-for-like.
- The zoom-out canvas has a sharp edge that real camera-trap images do not have.
- norm-only was run at the project lr (1.56e-5); HPT updates norms at a normal lr.
- The A + ResNet-50 ensemble was evaluated on the test set after failing validation; it is
  reported only as exploratory.
- 28 frames listed out of `train_frames.csv` were still used, to match the earlier runs.

## 7. What to try next, if anyone continues

- **Reference matched to the query's modality** (`run_eval.py --ref-modality colour|ir`), or two
  references per class (one colour, one IR). This targets finding 6 directly; it changes the
  protocol, so it must be applied to every model including A and reported as a variant.
- norm-only at 10-30x the learning rate (how HPT does it); early3 with 2-3 seeds.
- Feature centering (SimpleShot) as an evaluation-side change for all models.
- DIET-CP (Rodas et al., NeurIPS 2025), continued pretraining designed for 500-1,000 images.

## 8. Files

| path | what |
|---|---|
| `colab/setup.py`, `colab/setup_local.py` | VM setup: clone, patch, weights, frames (Drive / uploaded chunks) |
| `colab/train.sh`, `train2.sh`, `train3.sh` | stage 1 / stage 2 runner (Drive output / configurable DINO dir / configurable output root) |
| `colab/patch_zoom.py` | `--zoom_out_prob`, `--zoom_out_max` |
| `colab/patch_trainonly.py` | `--train_only early3|norm` |
| `colab/knn_eval.py`, `colab/eval_local.py` | validation k-NN over all epochs; pick + one-shot |
| `colab/rn50.py`, `colab/rn18.py`, `colab/r18_ft.py` | ResNet feature extraction and the ResNet-18 fine-tune |
| `colab/confmat.py` | day/night confusion matrices and before/after difference figures |
| `colab/beforeafter.py` | recreate base@0 / early3@9, verify, draw before/after |
| `results/RESULTS.md` | running lab notes, in the order things were done |
| `results/summary.json`, `edge*.csv`, `*_log.txt` | first session: one-shot, paired slices, training logs |
| `results/rn50/`, `results/r18/`, `results/surgical/` | per-experiment one-shot and k-NN outputs |
| `results/confmat/` | day/night matrices for A, ResNet-18 frozen and fine-tuned |
| `results/beforeafter/` | before/after figures and per-class CSVs for base@0 and early3@9 |

Model checkpoints are not in git (0.4-0.6 GB each); they lived on Drive (`MyDrive/cv`), which
was deleted in a Drive clean-up on 9 Dec. base@0 can be recreated bit-exactly with
`colab/setup_local.py` + `train3.sh` (stage 1, then stage 2 epoch 0). The extracted one-shot
features for A, base@0 and early3@9 (`results/beforeafter/features/*.npz`, 30 MB) are kept
locally, not committed.
