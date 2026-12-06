# Task 1: fine-tune DoRA on wildlife video -> model C

Persons 1-2. This branch adds the Task 1 pipeline. It leaves person 4's Task 3
code alone -- `src/`, `runs/` and `REPORT.md` are untouched -- with one
exception to know about: **person 4's `README.md` now lives at
`README_task3.md`**, unchanged in content, so that `README.md` can be a
repo-level index for all four tasks.

What Task 1 owes the team:

| Deliverable | For | State |
|---|---|---|
| `C_dora_wildlife.pth` -- DoRA fine-tuned on MammalNet | person 4 runs `src/extract.py --ext C --ckpt <file>` | **the one thing left: needs the cloud GPU run** |
| Art's 758 clips verified, cut-scanned, tarred | the C run | **done**: `deliver/for_dora_art/`, 2.3 GB |
| frames for Task 2 | person 3 | **Art's own bundle** (4,258 images), which is role A's deliverable |
| DoRA made trainable on a clip library at all | persons 1-2 | **done** (`cvdora/clip_dataset.py` + `scripts/patch_dora.py`) |
| k-NN checkpoint selector + attention figures | persons 1-2, and the report | **done** (`scripts/knn_sanity.py`, `scripts/attention_maps.py`) |
| Colab notebook, smoke test, backbone export | persons 1-2 | **done** (`notebooks/finetune_colab.ipynb`, `scripts/smoke_train.py`, `scripts/export_backbone.py`) |

## The fine-tuning data

Art's bundle: **758 trimmed MammalNet segments, 11.8 h, 10 classes**, shared
over Drive as `clips_art.tar` (2.3 GB). Verified here before use rather than
taken on trust:

| | measured |
|---|---|
| segments / hours | 758 / 11.8, from 533 YouTube videos |
| fps | **5, confirmed with ffprobe** on the files |
| length | median 31 s, mean 56 s, min 8.0 s, max 488 s |
| clips too short for a window | **0**, so none is silently skipped |
| windows at w=4 | 2,999, of which **597 (20%) straddle a cut** |
| clean windows | **2,402 = 150 steps/epoch** at batch 16 |

Scene cuts are the one part the bundle cannot carry, because Art's repo has no
cut detection: `outputs/scene_cuts_art.csv` is ours. DoRA tracks objects across
a window and a cut breaks the tracking, so the dataset drops the windows that
straddle one rather than whole clips -- 20% lost instead of far more, with no
contamination left.

**`--step_between_clips` counts FRAMES, not seconds, and it is the setting that
fails silently.** The right value is the clips' fps, so 5 here. Too large and
the clip is skipped, which is loud and obvious. Too small and the 8 frames land
a fraction of a second apart: a window of near-identical images whose loss
still falls, with nothing to warn you.

`windows_per_clip = 4` is a ceiling set by fairness, not by the data. Model A'
fine-tunes DINO on a T4, and a comparison in which C got more compute than A'
measures the budget rather than the method. Changing it also changes which
frames exist, so Task 2 would have to re-extract to match.

## Initialisation: DINO ImageNet, for every trained model

Model B is unobtainable (next section), so A, A' and C all start from **DINO
ViT-S/16 trained on ImageNet for 800 epochs** -- confirmed from DINO's own
`args.txt`, not from memory. Our fine-tuning adds 20 epochs on 11.8 h of
video, roughly 2.5% of the work the weights already carry. Keep that in the
report: a result where C barely differs from A may mean the budget was too
small, which is not the same claim as video data not helping.

There is no 100-vs-300-epoch choice to make. Those were DoRA's checkpoints and
they are gone; DINO publishes one file per architecture. It must be ViT-S/16,
since ViT-S/8, ViT-B and ResNet-50 do not load into DoRA's model at all.

Full design, decisions and verified dataset figures: `CLAUDE.md`. Section 11 is
the list of things checked against real code and files rather than assumed.

---

## Precision: mixed, for both C and A'

`--use_fp16 true`, and on a T4 that is not a choice. At fp32 DoRA's batch 16
hit `torch.OutOfMemoryError` inside GELU with 7 MiB free of 14.56 GiB: autocast
is gated on the scaler existing, so `--use_fp16 false` keeps every activation
at full width, and 13.01 GiB ended up in the allocator. Turing has no tf32
either, so fp32 there falls back to 8.1 TFLOPS against fp16's 65.

**A' has to match even though it could afford not to.** DINO is about 6.5x
lighter per sample -- 616 tokens against 3,976, being 2+6 crops of one image
rather than 7 crops of 8 frames -- so fp32 needs roughly 2 GB and fits easily,
at about 6 h instead of 45 min. But if C is forced into fp16 and A' runs fp32,
C vs A' differs in precision as well as in method, and DINO's own help text
says fp16 costs a "slight decay of performance". The confound would favour A',
in the one comparison the project rests on.

How large is the effect? Nobody has measured it for DoRA. The mixed-precision
literature reports 0.1-0.5 pp on supervised ImageNet, against this experiment's
+/- 3.1 pp spread over reference draws. That is an argument about magnitude and
not a measurement: run-to-run variance from the training seed was never
measured either, so "below the noise" is an expectation.

What can be checked is the failure mode. `main.py` prints the loss every epoch
and a healthy run drifts down from near 8; non-finite, or a jump of several
units, means fp16 has gone unstable. Set it false and re-run -- it resumes, so
that costs one epoch rather than the run.

The report should note that C's own initialisation was trained at fp32
(`use_fp16: false` in Meta's published `args.txt`).

## Read this first: model B cannot be downloaded

`README_task3.md` section A ("Add pretrained DoRA (B): do this next") cannot
be completed. All four checkpoints the DoRA repo lists are **HTTP 404**, including
the two Drive links in that section. This is not Drive blocking scripts -- a
browser gets 404 too, from both `/uc?export=download` and `/file/d/<id>/view`.
Checked seven ways on 7 Dec 2026, because this claim changes the project's
design: the four Drive IDs were read out of the DoRA README itself, so they are
the right files; all four return 404 on `/file/d/<id>/view`,
`/uc?export=download` and `drive.usercontent.google.com/download`; the repo has
no GitHub release and no tag; none of its 13 forks has a release; HuggingFace
has **zero** models under either spelling of the author's name
(`shawshankvkt`, `shashankvkt`); the authors' project page links no weights at
all; and a web search turns up the paper but no mirror. **404, not 403** --
the files are deleted, not merely unreachable. The repo has had no commit since
17 May 2024 and all five of its issues are unanswered by the author.

Reproducing B ourselves is also closed off: DoRA issue #4 reports the released
Venice video is broken (blank after 1h50m of 3h40m), a commenter on issue #3
measured 2-3 days per epoch at the default 100 epochs, and asked directly whether
anyone had reproduced the paper, the reporter said "Unfortunately not".

**So "C vs B = effect of fine-tuning" cannot be run.** `CLAUDE.md` section 11.2
proposes the replacement: initialise both fine-tuned models from DINO-ImageNet
(`A`, which downloads fine), giving

- **C vs A** -- does video self-supervised fine-tuning on wildlife video help?
- **C vs D** -- video method vs image method, identical data, identical init.
  (`D` in `README_task3.md`'s extractor table is `A'` in `CLAUDE.md`. Same model.)

That is a cleaner one-factor comparison than the original, because B confounded
method with pretraining corpus (Venice street video). What is lost is the
"does our fine-tuning improve the published checkpoint" framing, which becomes
a stated limitation.

**Art proposed agreeing with person 3 on the 100- or 300-epoch DoRA
checkpoint. Neither exists.** That is the choice this section removes, and it
needs saying out loud, or two people wait on a file that is not coming.

---

## Handoff to person 4

Nothing in `cvdora/` needs to be wired into `src/`. Task 1 hands over a file:

```bash
.venv/bin/python src/extract.py --ext C --ckpt checkpoints/C_run1/checkpoint.pth
.venv/bin/python src/run_experiments.py && .venv/bin/python src/tsne.py
```

Verified compatible: DoRA's and DINO's `vision_transformer.py` declare identical
parameter modules (checked by diff), so `src/extract.py`'s `dino_vits16` accepts
model C's weights. DoRA saves `student`/`teacher` with `module.backbone.`
prefixes and `head.*` entries; `load_vit_checkpoint`'s prefix stripping already
handles exactly that shape.

**Which test set / transform is canonical:** person 4's. `src/` uses plain
`Resize((224,224))` and the CCT recommended location split; `cvdora/features.py`
uses DINO's `Resize(256)+CenterCrop(224)` and its own camera split. The two were
built independently and agree on model A within noise (20.5 +/- 4.0 vs
19.1 +/- 3.1, different test sets), which is a useful cross-check -- but the
project should report one of them, and the one wired into `src/run_experiments.py`
is person 4's. `cvdora/oneshot.py` and `scripts/build_testset.py` are kept as
that cross-check, not as a rival pipeline.

Person 4's `src/check_night.py` (IR detection) and bbox-based near/far are better
than anything here and are the ones to use.

---

## Layout added by this branch

```
cvdora/                     shared library -- import, do not copy
  registry.py               model registry (torch-free, so download scripts work without torch)
  features.py               load_backbone() + extract_features()
  oneshot.py                prototype classifier, repeated draws, breakdowns
  clip_dataset.py           multi-clip video dataset -- the piece upstream DoRA lacks
  dora_finetune_utils.py    init student+teacher from a released backbone
  third_party/              vendored DINO vision_transformer.py (Apache-2.0)
scripts/                    one job per script, all argparse-driven
outputs/                    manifests + results (committed); features/ and logs are not
data/                       4.7 GB, never committed -- shared drive
checkpoints/                weights, never committed
```

Run from the repo root: `PYTHONPATH=. python scripts/<name>.py`, or `pip install -e .`.

## Runbook

The run uses Art's bundle (`mammalnet_segments/`), shared over Drive. Only the
scene-cut step is ours to add; Art's repo has no cut detection.

```bash
# ---- scene cuts on Art's clips (ours; ~15 min for 758 clips) ----------------
python scripts/detect_cuts.py --clip-dir mammalnet_segments/segments     --out outputs/scene_cuts_art.csv --limit 0     --windows-per-clip 4 --step-between-clips 5

# ---- backbone A, the init for every trained model --------------------------
python scripts/fetch_checkpoints.py --models A_dino_imagenet

# ---- fine-tune DoRA -> C   (cloud GPU: Linux + NCCL, not native Windows) ---
git clone https://github.com/shashankvkt/DoRA_ICLR24
python scripts/patch_dora.py --dora-dir DoRA_ICLR24
cd DoRA_ICLR24 && python main.py \
  --arch vit_small --data_path ../mammalnet_segments/segments \
  --pretrained_weights ../checkpoints/A_dino_imagenet.pth \
  --cuts_csv ../outputs/scene_cuts_art.csv \
  --windows_per_clip 4 --frame_per_clip 8 --step_between_clips 5 \
  --batch_size_per_gpu 16 --local_crops_number 6 --use_fp16 true \
  --epochs 20 --warmup_epochs 2 \
  --out_dim 65536 --norm_last_layer False \
  --warmup_teacher_temp_epochs 3 --saveckp_freq 3 \
  --num_workers 8 --output_dir ../checkpoints/C_run_art/

# ---- pick the epoch, on VALIDATION cameras only -----------------------------
python scripts/knn_sanity.py --models checkpoints/A_dino_imagenet.pth     checkpoints/C_run_art/checkpoint0*.pth --k 10 20

# ---- hand person 4 a backbone-only file -------------------------------------
python scripts/export_backbone.py --checkpoint checkpoints/C_run_art/checkpoint.pth     --out C_dora_wildlife.pth
```

Measured config: 758 clips / 11.8 h, `step_between_clips 5` (the clips are
5 fps, verified with ffprobe), `windows_per_clip 4`, 597 of 2,999 windows
dropped for straddling a cut, leaving **2,402 clean windows = 150 steps/epoch**
at batch 16, so 20 epochs is ~3,000 steps and about an hour on an A100.

`windows_per_clip` is capped at 4 by fairness rather than by the data: model A'
trains on a T4, and a comparison in which C got more compute measures the
budget, not the method. Changing it also changes which frames exist, so Task 2
would have to re-extract to match.

Three settings that bite, all verified against upstream source:
`--arch vit_small` (it defaults to `vit_base`), `--warmup_epochs` below
`--epochs` (its default of 10 makes `cosine_scheduler` build a negative-length
array and assert before step 1), and `--step_between_clips` equal to the clips'
fps. Resume is automatic from `<output_dir>/checkpoint.pth`, which is why
`--output_dir` belongs on Drive.

**Run on Colab with [`notebooks/finetune_colab.ipynb`](notebooks/finetune_colab.ipynb)**,
which does all of this and survives a disconnect. Before the real run it calls

```bash
python scripts/smoke_train.py --dora-dir /content/DoRA --data-path /content/clips --device cuda --fp16
```

which executes the genuine forward, loss and backward for three steps without
DDP, and prints peak VRAM and seconds per step. The full job is 187 steps x 15
epochs = 2,805 steps, so that is how you predict the run before paying for it.

When it finishes, export a clean backbone for person 4:

```bash
python scripts/export_backbone.py --checkpoint <output_dir>/checkpoint.pth --out C_dora_wildlife.pth
```

431 MB becomes 83 MB, and it refuses to write a file that would not load into a
fresh ViT-S/16 with zero missing tensors. Verified: person 4's loader and ours
read the result and produce bit-identical features.

Pick the best epoch, and see what the model looks at:

```bash
python scripts/knn_sanity.py --models A_dino_imagenet checkpoints/C_run1/checkpoint.pth --names A C
python scripts/attention_maps.py --models A_dino_imagenet checkpoints/C_run1/checkpoint.pth --names A C --n 6
```

`knn_sanity.py` runs on the validation split only and refuses any other split
without an explicit override; rank checkpoints by its macro top-1. Model A
scores **macro 33.6%** at k=10 (11 classes, chance 9.1%) -- the bar for C.
`attention_maps.py` writes `outputs/figures/attention_compare.png`.

## Things that will bite you

- **`step_between_clips` is in FRAMES, not seconds.** A window spans
  `frame_per_clip * step` frames: `8 x 30 = 240` = 8 s at 30 fps = the paper's
  1 fps. The upstream README's `step 60` is 16 s, longer than most of our clips.
- **Upstream DoRA reads one video file**, not a directory. `patch_dora.py` is
  required, and it must read and write with `newline=""` or it converts the whole
  file to CRLF and the diff becomes unreviewable.
- **`main.py` defaults to `--arch vit_base`.** Pass `--arch vit_small`.
- **Upstream `__len__` is ~one sample per frame**, so an epoch over 8 h is ~860k
  samples. `--windows_per_clip` sets epoch size to `n_clips * windows_per_clip`.
- **DoRA uses 1 global crop, not the paper's 2**, and 112 px local crops, not
  DINO's 96. Crop sizes are hard-coded, so `--global_crops_scale` is ignored.
- **14% of windows straddle a scene cut**, which breaks DoRA's tracking. Pass
  `--cuts_csv`: it drops those windows (1713 -> 1477) rather than whole clips.
- **C and the Task 2 run must see the same frames.** `extract_frames.py` derives
  its list from the same dataset index, so pass it the identical
  `--num-frames/--step-between-clips/--windows-per-clip/--cuts-csv`.
- **Many MammalNet clips are portrait** (e.g. 202x360) and DoRA crops to 300x300,
  so there is real upscaling. Worth a line in the report.
- **`--warmup_epochs` defaults to 10.** Under 10 epochs the run crashes before
  step 1 (`cosine_scheduler` builds a negative-length array); at 15 epochs it
  silently spends two thirds of training in warmup. Use ~10% of `--epochs`.
- **The global crop is 224, not 300.** The 300 in `init_aug` is an intermediate
  size that `vid_crop` then crops to 224; locals are 112.
- **Camera-trap images must never be used for fine-tuning**, empty ones included.
