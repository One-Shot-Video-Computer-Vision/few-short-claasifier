# Fine-tuning DINO for this capstone (model A'): everything measured so far

Read this before running anything. Every number here was measured on real
files, not estimated, and the dates say when. Deadline **10 Dec 2026**.

Save it as `CLAUDE.md` in whatever folder you work in and Claude Code will
load it automatically.

### Before you start: two things you need that are not in this file

| | where |
|---|---|
| **the code** | `git clone -b task1b-training https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git` -- public, no access needed. The branch is named for Task 1 but holds the DINO work too, because Pete ran the A' experiments himself; you are on the right branch. `main` does not have these scripts. |
| **the training frames**, `frames_art.tar`, 139 MB | **ask Pete.** It is deliberately NOT in git (`.gitignore` excludes `deliver/*/*.tar`), so cloning will not give it to you. It lives at `MyDrive/cv/frames_art.tar` on his Drive |

You also need a **Colab GPU session**; a T4 is enough (the whole run peaks at
2.5 GiB and takes 14 minutes). Every path below assumes Colab, so adjust
`/content/...` if you run elsewhere.

---

## 1. What you are building and why

**Research question.** Does fine-tuning **DoRA** (a video self-supervised ViT,
ICLR 2024) on unlabelled wildlife video improve **one-shot** species
classification on camera-trap images under domain shift?

One-shot = 1 reference image per species, classify by nearest prototype
(cosine similarity). **No classifier is ever trained.** The backbone is frozen
at evaluation time and only its features are used.

| ID | Model | Trained by us? | Role |
|----|-------|----------------|------|
| **A** | DINO ImageNet ViT-S/16, frozen | no, load weights | the control everything is measured against |
| **A'** | DINO fine-tuned on MammalNet frames | **yes, this is your job** | image method, our data |
| **C** | DoRA fine-tuned on MammalNet clips | yes | video method, our data (our method) |
| ~~B~~ | DoRA original (WT-Venice) | — | **impossible: all four released checkpoints are HTTP 404** |

**A' is not optional and it is not a formality.** C vs A is confounded (data,
method, head and budget all change at once). **C vs A' holds everything fixed
but the method**, so it is the only comparison that licenses any claim about
video. `README_task3.md` calls this model **D**; same model, different letter.

### Two things both called "domain" -- keep them apart

| name | between | affects |
|---|---|---|
| **test-time domain shift** | query images and the single reference: other cameras, day vs night, near vs far | A, A' and C **equally** -- all are scored on identical images |
| **fine-tuning mismatch** | the MammalNet video we fine-tune on and the camera-trap images we test on | **only fine-tuned models** |

The first is the research question. The second is why a fine-tuned model can
score *below* the checkpoint it started from.

---

## 2. Results so far: nothing beats A yet

k-NN macro top-1 on **1,628 held-out camera-trap validation images**, 11
classes, chance 9.1%, cameras disjoint from the reference and query splits.
"best" means the best checkpoint of that run, which is what gets reported --
every run peaks early and then gets worse.

| run | method | data | best k=10 | best k=20 | at epoch |
|---|---|---|---|---|---|
| **A** | **no fine-tuning** | -- | **33.6%** | **35.1%** | -- |
| **L** | DoRA + freeze 0-8 + LP-FT | Art 758 clips | **33.2%** | **35.0%** | 0 / 1 |
| freeze9 | DoRA + freeze 0-8 | Art 758 clips | 33.2% | -- | 0 |
| run 1 | DoRA, plain | Art 758 clips | 32.1% | 33.8% | 0 |
| **AG** | DINO + freeze 0-8 + LP-FT + grayscale 0.6 | Art 600 clips | **32.4%** | 33.9% | 0 |
| **G** | DINO + freeze 0-8 + LP-FT + grayscale 0.6 | **ours 1,407 clips** | **31.7%** | **34.3%** | 2 |
| **A'** | **DINO, plain** | **Art 600 clips** | **31.6%** | **33.8%** | **0** |
| DL | DINO + freeze 0-8 + LP-FT | ours 1,407 clips | 29.5% | 33.5% | 2 |
| A'-div | DINO, plain | ours 1,407 clips | 26.1% | 27.4% | 0 |

**No checkpoint in this project has ever beaten A.** Closest is L@1 at k=20,
35.0% against 35.1%. Roughly 60 checkpoints have been measured.

### Full curves of the two DINO runs you will be compared against

| ckpt | steps | k=10 | k=20 | eff. rank | mean cos |
|---|---|---|---|---|---|
| **A** | -- | **33.6%** | **35.1%** | **28.9** | 0.344 |
| A'@0 | 535 | 31.6% | 33.8% | 19.9 | 0.479 |
| A'@2 | 1,605 | 22.9% | 21.0% | 9.1 | 0.573 |
| A'@4 | 2,675 | 20.7% | 21.4% | 6.2 | 0.543 |
| A'@6 | 3,745 | 19.9% | 20.8% | 6.5 | 0.539 |
| A'@8 | 4,815 | 17.6% | 17.4% | 6.7 | 0.531 |
| A'@10 | 5,885 | 17.1% | 16.7% | 6.7 | 0.529 |

| ckpt | steps | k=10 | k=20 | eff. rank |
|---|---|---|---|---|
| G@0 | 1,407 | 30.6% | 33.9% | 26.1 |
| G@1 | 2,814 | 30.3% | 33.5% | 22.6 |
| **G@2** | 4,221 | **31.7%** | **34.3%** | 21.2 |
| G@3 | 5,628 | 28.7% | 31.5% | 19.6 |
| G@4 | 7,035 | 23.2% | 25.5% | 19.1 |
| G@10 | 15,477 | 22.2% | 23.2% | 16.3 |

### Three findings that will save you a run each

**1. The headline result: DoRA beats DINO by 9.0 pp at matched steps.**
Same frames, same init, same random head, same batch, same lr, same fp16.

| steps | DoRA (run 1) | DINO (A') |
|---|---|---|
| ~4,800 | 26.5% | 17.6% |
| ~6,000 | **26.1%** | **17.1%** |

The difference is not the damage, it is the *recovery*: both bottom out at
19-21%, then DoRA climbs back and DINO keeps falling. Final effective rank:
DoRA 12.7 (44% of A), DINO 6.7 (23%).

**2. Three remedies, each measured separately.** The damage decomposes:

| remedy | what it does | worth |
|---|---|---|
| `--freeze_blocks 9` | blocks 0-8 keep their ImageNet weights, so they cannot be overwritten | **+9.3 pp** (on DoRA) |
| **LP-FT** (warm the head first) | the 65,536-dim head starts random, so without this the backbone is distilled toward noise | **+2.2 pp** (on DoRA) |
| `--grayscale_prob 0.6` | the test set is 61.8% infrared greyscale; DINO's default p=0.2 is an ImageNet value | **+2.2 pp at the peak** (on DINO) |
| 2.35x more distinct clips | scene diversity | **+4.1 pp at matched steps** (on DINO) |

Together these took DINO from 17.1% to **32.4%**, which is 1.2 pp from A.

**But the last row does not stack with the others.** Run with the identical
method on both bundles, Art's 600 clips and our 1,407 come out **tied** --
32.4% / 33.9% against 31.7% / 34.3%, one run each. Scene diversity was worth
+4.1 pp on the *plain* runs, where nothing stops the backbone from being
overwritten; freezing blocks 0-8 and warming the head limit how far the weights
travel, and the data matters less the less the model moves. **Use Art's
bundle** -- it is smaller, already uploaded, and the choice costs nothing.

**3. "Train for longer" is dead, measured three ways.** Every run peaks at
epoch 0-2 and declines. LP-FT reaches a fixed point -- effective rank 19.1 at
every epoch from 5 to 9 -- while the lr is still well above `min_lr`, so it is
not the schedule running out. **Save every epoch; the answer is at the start.**

---

## 3. The config that must be identical, and why each line

Change any of these and the comparison measures the setting instead of the
method.

| flag | value | why it cannot change |
|---|---|---|
| init | **DINO ImageNet ViT-S/16** | `scripts/fetch_checkpoints.py --models A_dino_imagenet`. C starts here too; a different init makes C vs A' measure the init |
| `--arch` | `vit_small` | `--patch_size 16`. Upstream DINO defaults to `vit_small` already, DoRA defaults to `vit_base` |
| `--batch_size_per_gpu` | **8** | **this is the one people get wrong.** Batch feeds DINO's linear scaling rule (`main_dino.py` line 239), so changing batch silently changes the learning rate |
| `--lr` | `0.0005` | with batch 8 the **peak lr is 0.0005 x 8 / 256 = 1.5625e-5**, not 5e-4. The args dump prints 0.0005 and that is not the peak |
| `--out_dim` | `65536` | C's head. The released weights are backbone-only so the head starts **random in both**; A' removes that confound by sharing it, not by avoiding it |
| `--norm_last_layer` | `false` | same |
| `--local_crops_number` | `6` | the paper's number, and C's |
| `--local_crops_size` | **112** | DINO hard-codes 96, DoRA 112. Incidental to both methods, so A' passes 112 to remove it |
| `--use_fp16` | `true` | C had no choice (fp32 OOMs a T4 at batch 16). If A' ran fp32 the comparison would differ in precision too, in A''s favour |
| warmup | **9.09% of training** | `--warmup_epochs 1` with `--epochs 11`. A longer warmup means a smaller total update, which looks like a better result for a reason unrelated to the method |
| `--saveckp_freq` | **1** | the peak is at epoch 0-2. `2` is acceptable; anything larger loses the answer |
| `--output_dir` | on Drive, **fresh per run** | `/content` is wiped when the session drops, and the same directory **resumes the old run** instead of starting yours |

**What is deliberately NOT matched, because it IS the method:** frames per
sample (DoRA 8, DINO 1), global crops (DoRA's 1 crop becomes 3 MOT-masked
views, DINO makes 2), and therefore cost. Per sample DoRA is 7,128 tokens
against DINO's 694.

### Matching the budget

DINO is far cheaper, so match on **optimizer steps**, not wall clock:

| data | images | steps/epoch @ batch 8 | 11 epochs |
|---|---|---|---|
| Art `frames_art.tar` | 4,286 | **535** | 5,885 steps |
| ours `frames_div.tar` | 11,256 | **1,407** | 15,477 steps |

C's budget is **6,000 steps**, so 11 epochs on Art's frames is 98% of it.
Step-matched epoch map against C: A'@0 ~ C@1, A'@2 ~ C@4, A'@4 ~ C@8,
A'@6 ~ C@11, A'@8 ~ C@15, A'@10 ~ C@19.

### Measured cost, so you know what normal looks like

A' on a T4: **max mem 2,534 MiB**, **0.158 s/step**, 84 s/epoch, whole 11-epoch
run **13 min 30 s**. DoRA at the same batch is 15.7 GiB and 1.59 s/step.

---

## 4. How to run it

`main_dino.py` **cannot do this unpatched**: it is a from-scratch pretraining
script with no `--pretrained_weights`, so every run would start from random
weights. `scripts/patch_dino.py` makes seven idempotent, revertible edits:
`--pretrained_weights`, `--local_crops_size`, `--freeze_blocks`,
`--init_from`, `--grayscale_prob`, and `torch.load(weights_only=False)` in
`utils.py` (two sites, without which **resume fails on torch >= 2.6, after an
epoch has been paid for**).

No dataset patch is needed: `main_dino.py` line 145 is
`datasets.ImageFolder(args.data_path)` and the frames are already laid out as
`<class>/<clip_id>_f<frame>.jpg`. DINO never reads the label.

### Setup

In Colab, mount Drive first (`from google.colab import drive;
drive.mount('/content/drive')`), then:

```
REPO=/content/repo
DINO=/content/dino
DRIVE=/content/drive/MyDrive/cv          # your own Drive; outputs go here
git clone -b task1b-training https://github.com/One-Shot-Video-Computer-Vision/few-short-claasifier.git $REPO
git clone https://github.com/facebookresearch/dino.git $DINO
cd $REPO && python scripts/patch_dino.py --dino-dir $DINO
cd $REPO && python scripts/fetch_checkpoints.py --models A_dino_imagenet
mkdir -p /content/frames && tar -xf $DRIVE/frames_art.tar -C /content/frames
```

Upload `frames_art.tar` to `$DRIVE` once; it stays there, so a dropped session
only has to untar again.

Check the printed line says all seven edits applied, and **assert the frame
count is 4,286** before spending GPU time:

```
python -c "import os; n=sum(1 for _,_,f in os.walk('/content/frames') for x in f if x.endswith('.jpg')); assert n==4286, n; print(n,'frames OK')"
```

A truncated upload is the failure you want to catch here, not an hour later.

### Stage 1, warm the head (LP)

```
cd $DINO && torchrun --nproc_per_node=1 main_dino.py \
  --arch vit_small --patch_size 16 \
  --data_path /content/frames --output_dir $DRIVE/myrun_s1 \
  --pretrained_weights $REPO/checkpoints/A_dino_imagenet.pth \
  --grayscale_prob 0.6 \
  --freeze_blocks 12 --freeze_last_layer 0 \
  --epochs 5 --warmup_epochs 1 --warmup_teacher_temp_epochs 1 \
  --batch_size_per_gpu 8 --lr 0.0005 \
  --out_dim 65536 --norm_last_layer false \
  --local_crops_number 6 --local_crops_size 112 \
  --use_fp16 true --num_workers 8 --saveckp_freq 10
```

`--freeze_blocks 12` is >= the ViT-S depth, so the whole backbone including the
final norm is frozen: **150 of 158 tensors**, leaving only the 8-tensor head
trainable. The backbone cannot change, so stage 1's own k-NN is A's by
construction. It is preparation, not an experiment.
`--freeze_last_layer 0` is required or the head's last layer learns nothing in
epoch 0.

### Stage 2, fine-tune (FT)

```
cd $DINO && torchrun --nproc_per_node=1 main_dino.py \
  --arch vit_small --patch_size 16 \
  --data_path /content/frames --output_dir $DRIVE/myrun_s2 \
  --init_from $DRIVE/myrun_s1/checkpoint.pth \
  --grayscale_prob 0.6 \
  --freeze_blocks 9 \
  --epochs 11 --warmup_epochs 1 --warmup_teacher_temp_epochs 2 \
  --batch_size_per_gpu 8 --lr 0.0005 \
  --out_dim 65536 --norm_last_layer false \
  --local_crops_number 6 --local_crops_size 112 \
  --use_fp16 true --num_workers 8 --saveckp_freq 1
```

`--init_from` copies student, teacher, head and the DINO centre, and leaves
epoch, optimizer and schedules fresh. Neither existing path works:
`--pretrained_weights` is backbone-only and would throw the warmed-up head
away, and auto-resume would also restore stage 1's finished schedules.

`--freeze_blocks 9` freezes **112 of 158** tensors -- blocks 0-8 plus
`cls_token`, `pos_embed` and the patch embedding -- and `get_params_groups()`
then hands the optimizer 46 parameters.

Lines you must see, or something is wrong:

```
froze 150/158 student tensors (patch embed + blocks 0..11 + final norm = WHOLE BACKBONE)
[pretrained] student: 150 tensors loaded, 0 ignored
froze 112/158 student tensors (patch embed + blocks 0..8)
[init_from] student: 158 tensors loaded, 0 ignored
[init_from] dino_loss centre carried over
```

### Measure

`--names` has to line up with `--models` one for one, so build both lists
rather than typing them:

```python
import os, glob
REPO, DRIVE = '/content/repo', '/content/drive/MyDrive/cv'
S2 = DRIVE + '/myrun_s2'
A  = REPO + '/checkpoints/A_dino_imagenet.pth'

!cd {REPO} && python scripts/fetch_testset_images.py --split validation --require
n = sum(len(f) for _, _, f in os.walk(REPO + '/data/cct_images/validation'))
assert n >= 1600, f'only {n}/1628 validation images -- stop'

ck = sorted(glob.glob(S2 + '/checkpoint0???.pth'))
assert ck, f'no checkpoints in {S2}'
M = ' '.join([A] + ck)
N = ' '.join(['A'] + ['M@%d' % int(os.path.basename(c)[10:14]) for c in ck])
print(N)

!cd {REPO} && python scripts/knn_sanity.py --models {M} --names {N} \
    --k 10 20 --feature-dir {DRIVE}/features
!cd {REPO} && python scripts/feature_health.py --feature-dir {DRIVE}/features
```

**A must score 33.6% at k=10 and 35.1% at k=20.** If it does not, something is
wrong with your images or weights -- stop and fix that before reading your own
numbers. Keep `--feature-dir` on Drive: `/content` is wiped on a dropped
session and re-extracting is 15 minutes.

---

## 5. Traps, each of which has already cost a run

- **`--warmup_epochs` defaults to 10.** On fewer than 10 epochs it crashes
  before step 1 (`cosine_scheduler` builds a negative-length array and the
  assert fires). On 15 epochs it does not crash -- it quietly spends two thirds
  of training in warmup. Always set it to about 10% of `--epochs`.
- **The same `--output_dir` resumes the previous run** and says so in one line
  of log that is easy to miss. Fresh directory for every configuration.
- **Freezing after the DDP wrap breaks the second iteration.** DDP builds its
  gradient reducer at construction from whatever had `requires_grad` True, so
  the backward dies with "Expected to have finished reduction in the prior
  iteration". The patch inserts the freeze *before* `student.cuda()`. If you
  write your own freeze, put it there.
- **Do not judge collapse from the loss.** DINO's loss compares the student
  against an EMA of itself, so it sits in a band rather than descending. Worse,
  **its ordering is inverted across methods**: A' ended at loss 1.676 against
  DoRA's 1.39 -- it optimised its pretext task *less* well -- yet its features
  are 9.0 pp worse with half the effective rank.
- **Effective rank and `mean cos` do not measure usefulness.** Five separate
  dissociations have been measured. Two runs sat at rank ~11.5 with k-NN 19.1%
  and 28.4%. Within one run, rank fell 18% while accuracy rose. Two
  checkpoints at `mean cos` 0.52 differ by 9 pp. **The k-NN macro on the
  validation cameras is the only number that has tracked usefulness every
  time.** Use the other two as colour, never as the decision.
- **Expect a loss near ln(65536) = 11.09 early.** That is the uniform
  prediction, not a fault. `--freeze_last_layer 1` zeroes the head's last-layer
  gradients for all of epoch 0, and warmup holds the lr near zero. **What to
  watch for is a `nan` or a jump of several units.**

---

## 6. The data

| bundle | file | images | classes | distinct clips | notes |
|---|---|---|---|---|---|
| **Art's -- yours** | `frames_art.tar`, 139 MB, **from Pete's Drive, not from git** | **4,286** | 10 | 600 | `coyote_proxy` is **wolf**, `rabbit_proxy` is **hare** -- say so if you write those rows up |
| ours | `frames_div.tar`, 448 MB, in our repo's `data/` (gitignored) | **11,256** | 8 | **1,407** | **not yours to train on**, see section 10 |

Both come from MammalNet trimmed segments. Frames per clip (7.1 vs 8.0), short
side (288 median) and file size (38 vs 40 KB) are matched, so **scene count is
the only large difference**.

**`--cuts_csv` is for DoRA only and you should not look for it.** The scene-cut
filter exists because DoRA tracks objects across the 8 frames of a window and a
shot change breaks the tracking. DINO sees one image at a time and never
relates two frames, so a cut is meaningless to it.

**Greyscale, measured 8 Dec 2026** by testing R==G==B at the 99th percentile of
per-pixel channel spread over every downloaded image:

| split | images | greyscale |
|---|---|---|
| query | 3,300 | **61.8%** |
| validation | 1,628 | 66.4% |
| reference_candidate | 326 | 49.7% |
| MammalNet frames as DINO augments them | -- | **20%** |

That mismatch is what `--grayscale_prob 0.6` addresses, and it is the only
lever tried that **adds** a capability rather than limiting damage --
`--freeze_blocks` and a lower lr have model A as their ceiling by construction
(freeze all 12 blocks and you have A), whereas colour invariance has no such
ceiling. It helps early (+2.2 pp at the peak) and hurts late (-2.4 pp by epoch
4), so the peak is the part that matters.

---

## 7. Rules that are not negotiable

- **Never fine-tune on camera-trap images**, including empty ones. The test set
  must stay unseen.
- **Never tune on the test set.** Checkpoint selection and every hyperparameter
  choice use the **validation** cameras only (`--split validation`), which are
  disjoint from both the reference and query cameras.
- **Report the best checkpoint chosen on validation**, and say in the write-up
  that it was chosen there. Every run peaks early, so reporting the last
  checkpoint would understate every model including A'.
- **One factor per run.** This project has twice produced a result that could
  not be interpreted because two things moved at once. If you change the data,
  do not also change the augmentation.

---

## 8. What is still missing, if you want the highest-value work

- **The project's actual metric has never been measured for any fine-tuned
  model.** Everything above is a k-NN *proxy* used to rank checkpoints. The
  real metric is one-shot with one reference per species, where A scores
  **19.1% +/- 3.1** over 200 random reference draws. Run
  `scripts/run_eval.py --models <ckpt> --names <name> --k 1 5 --draws 200`,
  or person 4's `src/run_experiments.py`, which reads raw checkpoints directly.
- **The reference split is half infrared.** All 326 reference candidates are
  flagged `night_by_time = False`, but **162 (49.7%) are actually IR** --
  opossum 30/30 and skunk 26/26, so those two classes have no day-to-night
  shift at all. Use an IR detector (`src/check_night.py`), never the
  `night_by_time` column, and state this as a limitation.
- **No seed repeats anywhere.** Every number above is one run.

## 9. If you drop frames that contain no animal

Record **how many and from which classes**, and tell us. It goes in the
report, and it breaks the match with model C unless C is retrained on the same
reduced set.

## 10. The other bundle, and why you must not train on it

`data/frames_div.tar` (11,256 JPEGs, 1,407 clips, 448 MB) exists to test
whether the fine-tuning *data* is what damages these backbones. **It is not a
Task 2 deliverable.** Model C trains on Art's clips, so A' must use Art's
frames or C vs A' stops meaning anything.

It has now been run (row **G** in section 2) and the answer is that the two
bundles are **tied** at identical method, so there is nothing to gain by
switching and a comparison to lose. Use `frames_art.tar`, which is in this
folder.

---

## 11. Checklist, and where to ask

Before the first GPU minute:

- [ ] repo cloned on branch `task1b-training`
- [ ] `frames_art.tar` from Pete, uploaded to your Drive, untarred to 4,286 JPEGs
- [ ] `scripts/patch_dino.py` run, and its output lists **all seven** edits
- [ ] `A_dino_imagenet.pth` fetched, 87 MB
- [ ] Colab runtime set to GPU

After stage 2:

- [ ] **A scores 33.6% / 35.1%** in your own k-NN run -- if not, fix that first
- [ ] best checkpoint identified on the **validation** cameras, not the test set
- [ ] that one file's path sent back, plus the k-NN table for every epoch
- [ ] if you dropped frames with no animal, the count per class (section 9)

`coyote_proxy` is **wolf** and `rabbit_proxy` is **hare**, because MammalNet
has neither coyote nor cottontail. Anyone writing those rows up must say so.

Anything this file does not answer is in the project's own `CLAUDE.md` at the
repository root -- but it is over 100 KB and almost none of it is about your
task. Ask Pete before reading it.

