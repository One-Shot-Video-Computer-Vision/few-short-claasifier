#!/usr/bin/env python
"""Patch a DoRA_ICLR24 checkout so it can fine-tune on many short clips.

Upstream DoRA cannot do two things this project needs:
  1. read a DIRECTORY of clips  -- `WT_dataset_1vid` takes one video file;
  2. start from released weights -- main.py has no --pretrained_weights and
     only auto-resumes a full <output_dir>/checkpoint.pth.

This script makes three edits to main.py, one to utils.py, and copies in two
modules.
It is idempotent, keeps main.py.orig, and prints a diff summary.

  git clone https://github.com/shashankvkt/DoRA_ICLR24
  python scripts/patch_dora.py --dora-dir DoRA_ICLR24
"""
import argparse, os, re, shutil, sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NEW_ARGS = '''    # ---- added by scripts/patch_dora.py (capstone fine-tuning) ----
    parser.add_argument('--pretrained_weights', default='', type=str,
        help='Backbone checkpoint to initialise student+teacher from. Upstream '
             'DoRA has no such flag; it only auto-resumes a full checkpoint.pth.')
    parser.add_argument('--windows_per_clip', default=4, type=int,
        help='Window starts sampled per clip when --data_path is a directory. '
             'Sets the epoch length: epoch = n_clips * windows_per_clip.')
    parser.add_argument('--cuts_csv', default='', type=str,
        help='Scene-cut CSV from scripts/detect_cuts.py. Windows that straddle a '
             'cut are dropped, because a cut breaks DoRA object tracking.')
    parser.add_argument('--decode_backend', default='auto', type=str,
        choices=['auto', 'decord', 'cv2'])
    parser.add_argument('--freeze_blocks', default=0, type=int,
        help='Freeze the patch embedding and the first N transformer blocks of '
             'the student (0 = train everything, as upstream does). Fine-tuning '
             'a mature backbone on 2,402 windows collapsed its features from '
             '28.9 effective dimensions to 11.4; a frozen block cannot be '
             'damaged, which is the standard remedy on a small dataset. '
             'N >= depth (12 for ViT-S) freezes the whole backbone, final '
             'norm included, which is stage 1 of a head-warmup run.')
    parser.add_argument('--init_from', default='', type=str,
        help='Full checkpoint to copy student, teacher AND the projection head '
             'from, keeping epoch 0 and a fresh optimizer. For stage 2 of a '
             'head-warmup run; --pretrained_weights would discard the head and '
             'auto-resume would also restore the finished schedules.')
    parser.add_argument('--grayscale_prob', default=0.0, type=float,
        help='Probability that a WHOLE WINDOW is converted to greyscale, '
             'decided once before the per-frame loop. This is EXTRA, on top '
             "of upstream's per-frame RandomGrayscale(p=0.2), which is left "
             'untouched -- so 0 reproduces upstream exactly, and 0 is the '
             'default for that reason. It has to be per window: a per-frame '
             'decision at a high probability flickers between colour and grey '
             'inside one window and breaks the object tracking DoRA depends '
             'on. Why at all: the camera-trap queries are 61.8%% infrared and '
             'validation 66.4%% (measured 8 Dec 2026) against colour YouTube '
             'footage, and with the reference pool 49.7%% greyscale, half of '
             'all reference-to-query comparisons cross the colour boundary. '
             'Unlike --freeze_blocks and --init_from, which limit damage and '
             'so have model A as their ceiling, this adds an invariance the '
             'task needs. Worth +2.2 pp at the peak on DINO.')
    # ---------------------------------------------------------------
    return parser'''

# Three edits that carry --grayscale_prob through to the transform. Unlike the
# edits below they are multi-line plain replacements, so they go through conv()
# for CRLF (CLAUDE.md section 11.8).
#
# This does NOT mirror scripts/patch_dino.py, and the difference matters.
# DINO's RandomGrayscale sits in a transform applied to one image, so one
# decision covers the whole crop. DoRA's `global_transfo1` is applied inside a
# `for cnt in range(num_frame)` loop in `__call__`, so the SAME transform makes
# **a fresh decision for every one of the 8 frames**. Raising the probability
# there would make colour flicker frame to frame inside a single window, which
# is the one thing DoRA cannot absorb: it tracks objects across the frames of
# a window with [CLS] attention, which is also why windows straddling a scene
# cut are dropped. So the probability is applied ONCE PER WINDOW, before the
# per-frame loop, and upstream's per-frame p=0.2 is left exactly as it is --
# meaning `--grayscale_prob 0` reproduces upstream byte for byte.
OLD_GSIG = """class DataAugmentationDINO(object):
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):"""

NEW_GSIG = """class DataAugmentationDINO(object):
    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number,
                 grayscale_prob=0.0):
        # ---- patched by scripts/patch_dora.py ----
        # Applied once per window in __call__, never per frame; see there.
        self.grayscale_prob = grayscale_prob
        # ------------------------------------------"""

OLD_GCALL = """    transform = DataAugmentationDINO(
        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )"""

NEW_GCALL = """    transform = DataAugmentationDINO(
        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
        args.grayscale_prob,
    )"""

OLD_GRAY = """        # an aggresive cropping before DINO crops
        frames = self.init_aug(image)"""

NEW_GRAY = """        # an aggresive cropping before DINO crops
        frames = self.init_aug(image)

        # ---- patched by scripts/patch_dora.py ----
        # Whole-window greyscale, decided once, BEFORE the per-frame loop below.
        # The camera-trap queries are 61.8% infrared and validation 66.4%, while
        # MammalNet is colour YouTube footage, so at upstream's per-frame p=0.2
        # the run never learns the colour invariance that half of all
        # reference-to-query comparisons need. It has to be once per window: a
        # per-frame decision would flicker between colour and grey inside one
        # window and break the object tracking DoRA depends on.
        # frames is (C, T, H, W) here, so the channel dim is 0, and these are
        # the ITU-R 601 luma weights torchvision's own Grayscale uses.
        if self.grayscale_prob > 0 and torch.rand(1).item() < self.grayscale_prob:
            _w = frames.new_tensor([0.299, 0.587, 0.114]).view(3, 1, 1, 1)
            frames = (frames * _w).sum(0, keepdim=True).expand_as(frames).contiguous()
        # ------------------------------------------"""

NEW_DATASET = '''    # ---- patched by scripts/patch_dora.py ----
    # A directory of clips (our MammalNet data) uses MammalNetClipDataset;
    # a single video file keeps upstream's WT_dataset_1vid behaviour.
    if os.path.isdir(args.data_path):
        from clip_dataset import MammalNetClipDataset
        dataset = MammalNetClipDataset(
            args.data_path,
            num_frames=args.frame_per_clip,
            step_between_clips=args.step_between_clips,
            windows_per_clip=args.windows_per_clip,
            transform=transform,
            backend=args.decode_backend,
            cuts_csv=args.cuts_csv or None)
    else:
        if WT_dataset_1vid is None:
            raise RuntimeError(
                "--data_path is a single video file, which needs WTDataloader "
                "and decord, and decord failed to import. Point --data_path at "
                "a directory of clips instead.")
        dataset = WT_dataset_1vid(args.data_path,
                    args.frame_per_clip,
                    args.step_between_clips,
                    transform=transform)
    # ------------------------------------------'''

OPTIONAL_DECORD_IMPORT = """try:  # patched by scripts/patch_dora.py: decord is optional
    from WTDataloader import WT_dataset_1vid
except Exception as _e:
    WT_dataset_1vid = None
    print("note: WTDataloader unavailable (%s); single-video training is "
          "disabled, clip folders still work" % _e)"""


NEW_INIT = '''    embed_dim = student.embed_dim

    # ---- patched by scripts/patch_dora.py ----
    # Fine-tune from released weights. Must happen BEFORE the MultiCropWrapper
    # and DDP wrap, because the released checkpoints are backbone-only.
    if getattr(args, 'pretrained_weights', ''):
        from dora_finetune_utils import init_from_backbone
        init_from_backbone(student, teacher, args.pretrained_weights)
    # ------------------------------------------'''


NEW_FREEZE = """    # ---- patched by scripts/patch_dora.py ----
    # This MUST run before the DistributedDataParallel wrap. DDP builds its
    # gradient reducer at construction time from the parameters that have
    # requires_grad True, so freezing afterwards leaves the reducer waiting for
    # gradients that never arrive and the first backward dies with "Expected to
    # have finished reduction in the prior iteration", listing every frozen
    # tensor. get_params_groups() already skips requires_grad False, so
    # switching it off here is all that is needed to keep them out of the
    # optimizer. The teacher is an EMA of the student, so its copies of these
    # weights stop moving too.
    if getattr(args, 'freeze_blocks', 0) > 0:
        nblocks = len(student.backbone.blocks)
        whole = args.freeze_blocks >= nblocks
        frozen = 0
        for pname, pparam in student.named_parameters():
            if 'backbone.' not in pname:
                continue
            tail = pname.split('backbone.', 1)[-1]
            hit = tail.startswith(('patch_embed', 'cls_token', 'pos_embed'))
            if whole and tail.startswith('norm.'):
                hit = True          # N >= depth: freeze the whole backbone
            if tail.startswith('blocks.'):
                hit = int(tail.split('.')[1]) < args.freeze_blocks
            if hit:
                pparam.requires_grad = False
                frozen += 1
        total = sum(1 for _ in student.named_parameters())
        tag = ' + final norm = WHOLE BACKBONE' if whole else ''
        print(f'froze {frozen}/{total} student tensors (patch embed + blocks '
              f'0..{min(args.freeze_blocks, nblocks) - 1}{tag})')
    # ------------------------------------------
    student, teacher = student.cuda(), teacher.cuda()"""


NEW_INIT_FROM = """    # ---- patched by scripts/patch_dora.py ----
    # Stage 2 of a head-warmup run. Runs BEFORE restart_from_checkpoint, so a
    # checkpoint.pth already in --output_dir still wins and resume is unchanged.
    if getattr(args, 'init_from', ''):
        from dora_finetune_utils import init_from_full
        init_from_full(student, teacher, dino_loss, args.init_from)
    # ------------------------------------------

    # ============ optionally resume training ... ============"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dora-dir", required=True)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    main_py = os.path.join(args.dora_dir, "main.py")
    if not os.path.exists(main_py):
        sys.exit(f"no main.py in {args.dora_dir} -- is that a DoRA checkout?")
    orig = main_py + ".orig"

    if args.revert:
        done = False
        for live in (main_py, os.path.join(args.dora_dir, "utils.py")):
            backup = live + ".orig"
            if os.path.exists(backup):
                shutil.copy2(backup, live)
                print(f"reverted {live} from {backup}")
                done = True
        if not done:
            print("nothing to revert")
        return

    if not os.path.exists(orig):
        shutil.copy2(main_py, orig)
        print(f"backed up -> {orig}")

    # newline="" preserves the file's existing line endings; without it
    # Python rewrites LF as CRLF on Windows and `diff` reports every line
    # as changed, which makes the patch impossible to review.
    src = open(orig, encoding="utf-8", newline="").read()

    # The regex edits below are line-local and match either line ending, but a
    # multi-line plain search string written with "\n" is not found in a CRLF
    # file at all: str.count() returns 0 and the failure reads as a missing
    # anchor rather than a line-ending mismatch (CLAUDE.md section 11.8).
    nl = "\r\n" if "\r\n" in src else "\n"

    def conv(s):
        return s.replace("\n", nl) if nl != "\n" else s

    applied = []

    # 1. new argparse flags, inserted before `return parser`
    if "--pretrained_weights" not in src:
        src, n = re.subn(r"\n    return parser", "\n" + NEW_ARGS, src, count=1)
        applied.append(f"argparse flags ({n})")

    # 1b. --grayscale_prob reaching the augmentation: three anchored edits.
    # Test the transform, not the flag name: edit 1 has just inserted NEW_ARGS,
    # which mentions grayscale_prob, so a bare name test is already false here
    # and silently skips all three edits -- leaving a flag that parses and does
    # nothing, which is the worst possible failure for an experiment.
    if "self.grayscale_prob" not in src:
        for _old, _new, _label in ((OLD_GSIG, NEW_GSIG, "aug signature"),
                                   (OLD_GCALL, NEW_GCALL, "aug call site"),
                                   (OLD_GRAY, NEW_GRAY, "per-window greyscale")):
            _o = conv(_old)
            if src.count(_o) != 1:
                sys.exit(f"anchor for {_label} found {src.count(_o)} times, "
                         "need 1")
            src = src.replace(_o, conv(_new), 1)
        applied.append("grayscale_prob (3)")

    # 2. dataset construction
    if "MammalNetClipDataset" not in src:
        pat = re.compile(
            r"[ \t]*dataset = WT_dataset_1vid\(args\.data_path,\s*\n"
            r"[ \t]*args\.frame_per_clip,\s*\n"
            r"[ \t]*args\.step_between_clips,\s*\n"
            r"[ \t]*transform=transform\)[ \t]*")
        src, n = pat.subn(NEW_DATASET, src, count=1)
        if n == 0:
            sys.exit("could not find the WT_dataset_1vid block -- upstream changed")
        applied.append(f"dataset block ({n})")

    # 3. pretrained init, right after embed_dim is read
    if "init_from_backbone" not in src:
        src, n = re.subn(r"[ \t]*embed_dim = student\.embed_dim",
                         NEW_INIT, src, count=1)
        if n == 0:
            sys.exit("could not find `embed_dim = student.embed_dim`")
        applied.append(f"pretrained init ({n})")

    # 4. optional partial freeze, inserted BEFORE the DDP wrap (see NEW_FREEZE:
    # after the wrap it crashes the first backward). Guard on the body, not on
    # "freeze_blocks": edit 1 has already put that string into src as an
    # argparse flag by the time we get here.
    if "frozen += 1" not in src:
        marker = "    student, teacher = student.cuda(), teacher.cuda()"
        if src.count(marker) != 1:
            sys.exit("expected exactly one 'student.cuda(), teacher.cuda()' line")
        src = src.replace(marker, NEW_FREEZE, 1)
        applied.append("freeze_blocks (1)")

    # 4b. --init_from, inserted before the resume block so resume still wins
    if "init_from_full" not in src:
        marker = "    # ============ optionally resume training ... ============"
        if src.count(marker) != 1:
            sys.exit("expected exactly one 'optionally resume training' banner")
        src = src.replace(marker, NEW_INIT_FROM, 1)
        applied.append("init_from (1)")

    # 5. upstream imports WT_dataset_1vid unconditionally, and WTDataloader.py
    #    imports decord at module scope. decord has no Windows wheel and its
    #    Linux wheel sometimes fails to build, so main.py could not even start
    #    without it -- despite MammalNetClipDataset never needing it (it falls
    #    back to cv2). Make the upstream path optional instead.
    if "WT_dataset_1vid = None" not in src:
        old_imp = "from WTDataloader import WT_dataset_1vid"
        if old_imp in src:
            src = src.replace(old_imp, OPTIONAL_DECORD_IMPORT, 1)
            applied.append("optional decord import (1)")

    if "import os" not in src.split("def ")[0]:
        src = "import os\n" + src
        applied.append("import os")

    open(main_py, "w", encoding="utf-8", newline="").write(src)

    # 5 and 6, both in utils.py.
    utils_py = os.path.join(args.dora_dir, "utils.py")
    if os.path.exists(utils_py):
        u_orig = utils_py + ".orig"
        if not os.path.exists(u_orig):
            shutil.copy2(utils_py, u_orig)
        u = open(u_orig, encoding="utf-8", newline="").read()
        u_applied = []

        # 5. backend="nccl" is hard-coded, and NCCL does not exist on Windows or
        #    on a CPU-only box, so the training code could not be smoke-tested
        #    off Linux. The env var leaves Colab untouched and allows
        #    DORA_DIST_BACKEND=gloo locally.
        u2, n = re.subn(r'backend="nccl"',
                        'backend=os.environ.get("DORA_DIST_BACKEND", "nccl")',
                        u, count=1)
        if n:
            u, _ = u2, u_applied.append(f"dist backend ({n})")

        # 6. PyTorch 2.6 flipped torch.load's weights_only default to True, and
        #    upstream calls it bare. A DoRA checkpoint carries the args Namespace
        #    and DINOLoss state holding numpy scalars, none of them allowlisted,
        #    so resuming dies with
        #        UnpicklingError: Unsupported global: numpy._core.multiarray.scalar
        #    before step 1 -- after an epoch of training has already been paid
        #    for. Loading a backbone-only file works, which is why this only
        #    appears on resume and not at --pretrained_weights. We wrote the
        #    checkpoint ourselves, so weights_only=False is the trusted case the
        #    error message describes.
        u2, n = re.subn(r'torch\.load\((\w+), map_location="cpu"\)',
                        lambda m: 'torch.load(' + m.group(1) +
                                  ', map_location=\"cpu\", weights_only=False)',
                        u)
        if n:
            u, _ = u2, u_applied.append(f"torch.load weights_only ({n})")

        if u_applied:
            open(utils_py, "w", encoding="utf-8", newline="").write(u)
            applied.append("utils.py " + " + ".join(u_applied))

    for name in ("clip_dataset.py", "dora_finetune_utils.py"):
        shutil.copy2(os.path.join(HERE, "cvdora", name),
                     os.path.join(args.dora_dir, name))
        print(f"copied {name}")

    # Always regenerated from the pristine .orig, so re-running is safe
    # and always produces the same file.
    print("\npatches applied (regenerated from .orig): " + ", ".join(applied))
    print(f"\nverify with:  diff {orig} {main_py}")


if __name__ == "__main__":
    main()
