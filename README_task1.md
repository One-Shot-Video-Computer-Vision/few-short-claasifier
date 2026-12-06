# Task 1: fine-tune DoRA on wildlife video -> model C

Persons 1-2. This branch adds the Task 1 pipeline. It does not touch person 4's
Task 3 code (`src/`, `runs/`, `README_task3.md`, `REPORT.md`).

What Task 1 owes the team:

| Deliverable | For | State |
|---|---|---|
| `checkpoints/C_run*/checkpoint.pth` -- DoRA fine-tuned on MammalNet | person 4 runs `src/extract.py --ext C --ckpt <file>` | **needs a cloud GPU run** |
| `data/frames/` -- the exact frames the C run saw | person 3 (Task 2), to fine-tune DINO on identical data | **done**: 23,134 frames, 419 clips, ~2 GB |
| 429 MammalNet clips, 9.37 h, cut-filtered | both runs | **done** (shared drive, not git) |
| DoRA made trainable on a clip library at all | persons 1-2 | **done** (`cvdora/clip_dataset.py` + `scripts/patch_dora.py`) |
| k-NN checkpoint selector + attention figures | persons 1-2, and the report | **done** (`scripts/knn_sanity.py`, `scripts/attention_maps.py`) |
| Colab notebook, smoke test, backbone export | persons 1-2 | **done** (`notebooks/finetune_colab.ipynb`, `scripts/smoke_train.py`, `scripts/export_backbone.py`) |

Full design, decisions and verified dataset figures: `CLAUDE.md`. Section 11 is
the list of things checked against real code and files rather than assumed.

---

## Read this first: model B cannot be downloaded

`README_task3.md` section A ("Add pretrained DoRA (B): do this next") cannot
be completed. All four checkpoints the DoRA repo lists are **HTTP 404**, including
the two Drive links in that section. This is not Drive blocking scripts -- a
browser gets 404 too, from both `/uc?export=download` and `/file/d/<id>/view`.
There is no HuggingFace mirror, and the repo has had no commit since 17 May 2024.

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
method with pretraining corpus (Venice street video). **This needs the team's
agreement** -- it is one `--pretrained_weights` path in the command below.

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

```bash
# ---- fine-tuning data (Tasks 1 and 2) ---------------------------------------
wget https://mammalnet.s3.amazonaws.com/annotation.tar && tar -xf annotation.tar
python scripts/build_mammalnet_manifest.py --annotations annotation/detection_annotations.json \
    --out outputs/mammalnet_dl.csv --hours-per-species 1.3
python scripts/download_mammalnet_clips.py --manifest outputs/mammalnet_dl.csv --out-dir data/clips
python scripts/detect_cuts.py --clip-dir data/clips --limit 0 --out outputs/scene_cuts_all.csv

# ---- backbone A (works; the DoRA links in this script are dead) -------------
python scripts/fetch_checkpoints.py --models A_dino_imagenet

# ---- fine-tune DoRA -> C   (needs a cloud GPU: Linux + NCCL, not Windows) ---
git clone https://github.com/shashankvkt/DoRA_ICLR24
python scripts/patch_dora.py --dora-dir DoRA_ICLR24
cd DoRA_ICLR24 && python main.py --arch vit_small --data_path ../data/clips \
    --pretrained_weights ../checkpoints/A_dino_imagenet.pth \
    --cuts_csv ../outputs/scene_cuts_all.csv \
    --windows_per_clip 8 --frame_per_clip 8 --step_between_clips 30 \
    --batch_size_per_gpu 16 --local_crops_number 6 --epochs 15 \
    --out_dim 65536 --norm_last_layer False --warmup_teacher_temp_epochs 5 \
    --output_dir ../checkpoints/C_run1/

# ---- the same frames, for person 3's DINO run (Task 2) ----------------------
python scripts/extract_frames.py --clip-dir data/clips --out-dir data/frames \
    --cuts-csv outputs/scene_cuts_all.csv \
    --num-frames 8 --step-between-clips 30 --windows-per-clip 8
```

Fine-tuning config (`CLAUDE.md` 11.9): 429 clips / 9.37 h, `frame_per_clip 8`,
`step_between_clips 30`, `windows_per_clip 8` -> 2,993 clean windows -> 187
steps/epoch at batch 16. It is 8 rather than 4 because cost is steps, not
epochs: 15 epochs at 8 costs the same as 30 at 4 and sees 23,134 distinct
frames instead of 11,696. Resume is automatic from
`<output_dir>/checkpoint.pth`, which matters on a session-limited cloud GPU.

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
