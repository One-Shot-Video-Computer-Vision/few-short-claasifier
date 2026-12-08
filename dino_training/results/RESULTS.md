# DINO fine-tuning on Art's MammalNet frames: results, 8 Dec 2026

Colab L4 via the Colab CLI. Data: `frames_art.tar` (4,286 frames, 600 clips, 10 classes),
all 4,286 used. Init: DINO ImageNet ViT-S/16 (model A). Config: CLAUDE.md sections 3-4
(batch 8, peak lr 1.5625e-5, fp16, out_dim 65536, 6 local crops @112, grayscale 0.6,
LP stage 1 then FT stage 2 with blocks 0-8 frozen). One factor changed per run.
Checkpoints and alpha chosen on VALIDATION only; one-shot on query reported once.

## Validation k-NN (macro top-1, 1,628 images; query side 564 images)

Gate: A = 33.6% / 35.1%, reproduced exactly.

| run | change vs base | best ckpt | k=10 | k=20 |
|---|---|---|---|---|
| **A** | no fine-tuning | -- | **33.6%** | **35.1%** |
| s2_base | (= Pete's AG recipe) | @0 | 32.4% | 33.9% |
| s2_zoom | + zoom-out aug on global crop 2 (p 0.5, side x1-4) | @0 | 32.1% | 34.3% |
| s2_frozenT (student) | + `--momentum_teacher 1.0` | @0 | 31.3% | 33.9% |
| WiSE A + zoom@0, a=0.25 | weight blend, no training | -- | 33.5% | 35.4% |

Full curves: base @0-2 32.4/29.7/28.4 (k=10); zoom @0-5 32.1/29.5/27.9/27.9/28.3/27.6;
frozenT student @0-3 31.3/30.2/29.9/28.9. Every run peaks at epoch 0 and declines.
WiSE grid fixed in advance at a = 0.25/0.5/0.75/1.0; a=1.0 reproduces the source ckpt exactly.

Noise: deer has 13 validation queries, so one image is ~0.7 pp of macro. Differences under
~1 pp here are one or two images.

## One-shot on query (3,300 queries, 1 reference per class, 200 draws, seed 0)

| model | k=1 | k=5 | seen | unseen | relative | colour | IR | near | far |
|---|---|---|---|---|---|---|---|---|---|
| **A** | **19.1 +/- 3.1** | **24.4 +/- 2.6** | 18.5 | 27.1 | 9.1 | 20.9 | 18.0 | 20.6 | 19.0 |
| AG_base0 (s2_base@0) | 18.7 +/- 3.0 | 23.9 +/- 2.5 | 18.0 | 26.6 | 8.9 | 20.5 | 17.6 | 20.1 | 18.7 |
| zoom0 (s2_zoom@0) | 18.7 +/- 3.0 | 23.8 +/- 2.6 | 18.0 | 26.7 | 8.9 | 20.5 | 17.6 | 20.0 | 18.8 |
| wise_zoom0_a25 | 19.0 +/- 3.1 | 24.3 +/- 2.6 | 18.3 | 27.0 | 9.1 | 20.8 | 17.9 | 20.5 | 18.9 |

Paired against A on the same 200 draws (find_edge.py, k=1, ALL):

| challenger | diff | paired sd | draws won |
|---|---|---|---|
| AG_base0 | -0.42 pp | 0.37 | 12% |
| zoom0 | -0.41 pp | 0.38 | 14% |
| wise_zoom0_a25 | -0.11 pp | 0.14 | 19% |

No slice (of 27) where any challenger strongly beats A; none where it strongly loses.

## Reading

- No fine-tuned DINO beats A, on validation k-NN or on the one-shot metric.
- First one-shot number for a fine-tuned model in this project: AG@0 = 18.7% vs A 19.1%.
- The fine-tuned profiles have A's shape, lowered by ~0.4 pp in every slice (seen, unseen,
  colour, IR, near, far). predictions.md's "same shape as A" outcome: fine-tuning moved the
  level without specialising the model.
- Zoom-out did not change the near/far gap (A +1.6, zoom0 +1.2 pp). The pasted canvas has a
  sharp edge that real camera-trap images do not have; this is a limitation of the augmentation.
- frozenT was compared student-vs-EMA-teacher (base); a like-for-like comparison would export
  base's student too.
- s2_base reproduces Pete's AG bit-exactly (same seed 0), so it is NOT a second seed.

## Files

- `summary.json` one-shot per model; `edge*.csv` paired slices; `knn_last.json` last k-NN run
- `*_log.txt` per-epoch training stats
- Drive `MyDrive/cv/runs/`: s1_gray, s2_base@0, s2_zoom@0-5, s2_frozenT student@0
- Scripts: `../colab/` (setup.py, train.sh/train2.sh, patch_zoom.py, knn_eval.py)

## Frozen ResNet-50 backbones (no fine-tuning), 8 Dec 2026

Colab L4, `colab/rn50.py`. 2048-d avgpool features, same eval transform and scripts as A.
R50_sup = torchvision IMAGENET1K_V2 (ImageNet labels). R50_dino = DINO self-supervised RN50.
A_R50sup = concat of A and R50_sup features, equal weight fixed in advance (mean of the two cosines).

| model | val k=10 | val k=20 | one-shot k=1 | k=5 | paired vs A | draws won |
|---|---|---|---|---|---|---|
| **A** (DINO ViT-S/16) | **33.6** | **35.1** | **19.1 +/- 3.1** | 24.4 | -- | -- |
| R50_sup | 25.2 | 25.4 | 19.0 +/- 3.0 | 23.6 | -0.18 (sd 2.44) | 46% |
| R50_dino | 27.8 | 27.7 | 16.6 +/- 2.7 | 18.9 | -2.52 (sd 2.42) | 13% |
| A_R50sup | 31.0 | 32.0 | 19.6 +/- 3.2 | 25.1 | +0.52 (sd 1.44) | 62% |

- Same DINO method, CNN vs ViT: ViT wins clearly (one-shot -2.5 pp for RN50, 87% of draws).
- R50_sup ties A on one-shot but with a different profile (better on colour, near, seen and
  relative; worse on unseen, IR). The large paired sd (2.44) says the two make different errors.
- A_R50sup is NOT a valid result: it scored BELOW A on validation (31.0 vs 33.6), so the
  validation rule would have rejected it; its one-shot +0.52 pp (sd 1.44, 62% of draws) was seen
  only because it was run anyway, and it does not clear the 2-sd bar. Report as exploratory.
- Validation k-NN and one-shot disagree about R50_sup (-8.4 pp vs -0.1 pp). The k-NN proxy
  (65 bank images per class) does not rank backbones the way one-shot does, which matters
  because every checkpoint in this project was selected on it.

## Literature-driven variants, 8 Dec 2026 (`colab/patch_trainonly.py`, files in `surgical/`)

Same recipe as s2_base (stage 1 LP, stage 2 11 epochs, grayscale 0.6, peak lr 1.5625e-5),
ONE factor changed: which backbone parameters train. Pick rule fixed in advance: best epoch
by validation k=10, ties by k=20; one-shot run only on that pick.

| run | trains (backbone) | idea from | val k=10 / k=20 per epoch 0..10 |
|---|---|---|---|
| s2_base | blocks 9-11 (late) | this project | 32.4 29.7 28.4 ... (AG@10 26.1) |
| s2_early3 | patch embed + blocks 0-2, 5.7M params | surgical FT (Lee et al. ICLR 2023) | 32.1 31.9 32.7 31.6 32.3 31.2 31.8 32.3 33.1 **33.2** 33.2 |
| s2_norm | LayerNorm only, 19,200 params | HPT-BN (Reed et al. WACV 2022) | 33.6 33.6 **33.6** 33.6 33.6 33.5 ... 33.5 |

| model | one-shot k=1 | k=5 | paired vs A | draws won |
|---|---|---|---|---|
| **A** | **19.1 +/- 3.1** | **24.4** | -- | -- |
| s2_early3@9 | 18.7 +/- 3.0 | 23.1 | -0.47 (sd 1.26) | 32% |
| s2_norm@2 | 19.1 +/- 3.1 | 24.4 | -0.01 (sd 0.06) | 34% |

- Neither beats A.
- early3 is the first run in the project whose validation curve does NOT collapse: it holds
  31-33% for all 11 epochs and ends at its best (33.2 / 34.6), where late-block tuning ends at
  26.1. Tuning the early layers is far less destructive, consistent with the surgical-FT claim
  that input-level shift belongs in early layers -- but it still does not pass A, and on
  one-shot it loses 0.47 pp (k=5: -1.3 pp; unseen -1.3, IR -0.8, near -1.4; colour +0.2).
- norm-only is a no-op at this lr: 19,200 parameters at peak lr 1.56e-5 barely move, so it
  stays A (paired sd 0.06). HPT tunes norms at a normal lr; testing that means changing lr too.

## ResNet-18, frozen and fully fine-tuned, 9 Dec 2026 (`colab/rn18.py`, `colab/r18_ft.py`, files in `r18/`)

R18_sup = torchvision IMAGENET1K_V1, 512-d. R18ft = same init, DINO objective on Art's frames,
ALL layers trainable (122 tensors), otherwise the CLAUDE.md config (batch 8, peak lr 1.56e-5,
fp16, 65,536 head, 6 local crops @112, grayscale 0.6, 11 epochs). No DINO RN18 weights exist.

| model | val k=10 | val k=20 | one-shot k=1 | k=5 | colour | IR | paired vs A | won |
|---|---|---|---|---|---|---|---|---|
| **A** | **33.6** | **35.1** | **19.1** | **24.4** | 20.9 | 18.0 | -- | -- |
| R18_sup (frozen) | 20.5 | 22.7 | 17.0 | 19.2 | 17.7 | 16.5 | -2.16 (sd 2.55) | 19% |
| R18ft@0 (best epoch) | 18.3 | 18.4 | 15.8 | 17.8 | 15.9 | 15.6 | -3.38 (sd 2.32) | 8% |

R18ft per epoch (val k=10): 18.3 16.9 15.0 15.5 16.2 15.2 16.3 15.5 17.3 16.5 16.4.
Full fine-tuning hurts ResNet-18 too: best at epoch 0, below its own frozen start.

## Day/night confusion matrices, one-shot (`colab/confmat.py`, files in `confmat/`)

Day = colour, night = infrared, both MEASURED from pixels (ir_flags.csv). Matrices sum the
predictions over the same 200 draws run_eval.py uses (accuracies reproduce its colour/IR
columns exactly). Rows are row-normalised %; row labels carry n -- several rows are tiny
(day raccoon n=1, day opossum n=4, night squirrel n=4, night dog n=11) and are noise.

| model | day (colour, 1,254 q) | night (IR, 2,046 q) |
|---|---|---|
| A | 20.9 +/- 5.2 | 18.0 +/- 3.7 |
| R18_sup | 17.7 +/- 4.5 | 16.5 +/- 3.5 |
| R18ft@0 | 15.9 +/- 4.0 | 15.6 +/- 3.4 |

The dominant error is the REFERENCE's modality, not the animal. Reference pool IR share:
squirrel 0%, deer 10%, rabbit 20%, bobcat 27%, cat 30%, dog 40%, fox 67%, coyote 70%,
raccoon 90%, opossum 100%, skunk 100%.
- Day: the all-colour squirrel reference absorbs colour queries -- A: cat 46% (n=124),
  rabbit 36% (n=122), bobcat 22% (n=104) predicted squirrel.
- Night: the all-IR opossum and skunk references absorb IR queries -- A: cat 37% (n=176),
  raccoon 30% (n=299), bobcat 20% (n=196) predicted opossum; cat 19% -> skunk.
- Same pattern in all three backbones. A one-shot reference that is always colour or always
  IR for a class turns that class into a sink for its modality; this is a property of the
  reference split as much as of any backbone (CLAUDE.md section 8: reference split half IR).

## Before vs after fine-tuning, ViT, per class and day/night, 9 Dec 2026 (`beforeafter/`)

The Drive folder `MyDrive/cv` was deleted during a Drive clean-up, so the "after" models were
recreated on the VM (`colab/beforeafter.py`). base@0 reproduced bit-exactly (val 32.4/33.9).
early3@9 did NOT (32.6/33.9 now vs 33.2/34.6 before): tuning the patch-embedding conv makes
the backward non-deterministic, so early3 varies run to run by ~0.6 pp -- a free estimate of
its seed noise. Features for A, AG_base0, early3_9 are kept in `beforeafter/features/`.

| | day before (A) | day after | night before (A) | night after |
|---|---|---|---|---|
| base@0 (blocks 9-11) | 20.9 | 20.5 | 18.0 | 17.6 |
| early3@9 (blocks 0-2), rerun | 20.9 | 21.0 | 18.0 | 17.1 |

- base@0 minus A: every cell of the difference matrix is within about +/-2 pp; every class
  loses a little (deer -1.6 day, -1.7 night is the largest). No class improves. Fine-tuning
  lowered the level and left the error structure as it was.
- early3@9 minus A: the squirrel COLUMN turns blue in every daytime row (+3 to +6 pp) and the
  opossum column in most night rows (+2 to +4 pp). Squirrel's own daytime accuracy rises
  30.1 -> 36.4 only because more colour images of every class are now called squirrel; bobcat,
  coyote, deer, rabbit drop 2-3 pp each. So tuning the early layers STRENGTHENED the
  reference-modality sinks: the model got more sensitive to colour vs infrared, the opposite
  of what grayscale 0.6 was meant to do.
- Rows with tiny n are noise: day raccoon n=1, day opossum n=4, night squirrel n=4, night dog n=11.
