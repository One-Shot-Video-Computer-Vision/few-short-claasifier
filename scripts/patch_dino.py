#!/usr/bin/env python
"""Patch a facebookresearch/dino checkout so it can train model A'.

Model A' is DINO fine-tuned on the SAME frames model C is fine-tuned on, from
the SAME init, for the SAME number of steps, and -- since 8 Dec 2026 -- with
the SAME two remedies available to it. Upstream `main_dino.py` can do none of
that: it is a from-scratch pretraining script, so every run would start from
random weights, and it has no way to freeze part of the backbone or to carry a
warmed-up head into a second stage.

Seven edits, all idempotent, all revertible (`--revert` restores the `.orig`):

1. `--pretrained_weights` in the argparse.
2. Load that file into the RAW ViTs, before `MultiCropWrapper` and before the
   DDP wrap. The released DINO file is backbone-only, so the 65,536-dim
   DINOHead stays random -- exactly as it does for model C. That symmetry is
   deliberate: CLAUDE.md records the random head as one of model C's four
   confounds, and A' only removes it as a confound by sharing it.
3. `--local_crops_size`, defaulting to upstream's 96. DINO hard-codes 96 px
   local crops; DoRA hard-codes 112. That difference is incidental -- it is not
   part of either method -- so A' passes 112 to remove it as a confound.
4. `--freeze_blocks N`: switch `requires_grad` off for the student's patch
   embedding, class token, position embedding and transformer blocks 0..N-1.
   `N >= depth` freezes the final norm too, leaving only the head trainable.
5. `--init_from <checkpoint>`: load student, teacher and the DINO centre from a
   full training checkpoint without restoring the optimizer, the epoch counter
   or the schedules. This is what makes a two-stage LP-FT run possible.
6. `--grayscale_prob`, defaulting to upstream's 0.2. The camera-trap test
   images are 61.8% infrared greyscale (query split) against MammalNet's
   colour YouTube footage, so at 0.2 the run never learns the colour
   invariance that half of all reference-to-query comparisons need. This is
   the only flag here that can in principle beat model A: 4 and 5 limit
   damage, and their limit is A itself, whereas this one adds an invariance.
7. `torch.load(..., weights_only=False)` in `utils.py`, without which resume
   fails on torch >= 2.6 -- and it fails AFTER an epoch has been paid for.

4 and 5 exist so that the two remedies measured on DoRA -- freezing blocks 0-8
(+9.3 pp) and warming the head first (+2.2 pp) -- can be measured on DINO too.
Without them the project would have tuned only its own method and then claimed
that method is better, which is the first thing a reader would object to.

Unlike DoRA, DINO needs no dataset patch: `main_dino.py` line ~145 uses
`datasets.ImageFolder(args.data_path)`, and the frame bundle is already laid
out as `<class>/<clip_id>_f<frame>.jpg`.

Usage:
    python scripts/patch_dino.py --dino-dir /content/dino
    python scripts/patch_dino.py --dino-dir /content/dino --revert
"""
import argparse, os, re, shutil, sys

NEW_ARGS = '''    # ---- added by scripts/patch_dino.py (capstone model A') ----
    parser.add_argument('--pretrained_weights', default='', type=str,
                        help="""Backbone checkpoint to initialise student and
        teacher from. Upstream has no such flag because main_dino.py pretrains
        from scratch; model A' must start from the same DINO ImageNet ViT-S/16
        that model C starts from, or C vs A' measures the init too.""")
    parser.add_argument('--local_crops_size', default=96, type=int,
                        help="""Side length of the local crops. Upstream DINO
        hard-codes 96 and DoRA hard-codes 112; pass 112 for model A' so the
        only difference left against model C is the method itself.""")
    parser.add_argument('--freeze_blocks', default=0, type=int,
                        help="""Freeze the patch embedding, cls token, position
        embedding and transformer blocks 0..N-1 of the student. N >= depth also
        freezes the final norm, leaving only the projection head trainable,
        which is stage 1 of an LP-FT run. 0 is upstream behaviour.""")
    parser.add_argument('--grayscale_prob', default=0.2, type=float,
                        help="""Probability that a crop is converted to
        greyscale. Upstream's 0.2 is DINO's ImageNet value, where almost every
        image is colour. Our camera-trap test set is 61.8% infrared greyscale
        in the query split and 66.4% in validation (measured 8 Dec 2026 by
        R==G==B over all 4,928 images), while MammalNet is colour YouTube
        footage -- so at 0.2 the fine-tuning never learns the colour invariance
        half of the reference-to-query comparisons actually need. 0.2 keeps
        upstream behaviour.""")
    parser.add_argument('--init_from', default='', type=str,
                        help="""Full training checkpoint to copy student,
        teacher and the DINO centre from, WITHOUT restoring the optimizer, the
        epoch counter or the schedules. Stage 2 of an LP-FT run.
        --pretrained_weights cannot do this: it is backbone-only and would
        discard the warmed-up head.""")
    # ------------------------------------------------------------

    return parser'''

# Anchored on the comment line immediately above the student wrapper, so the
# insert lands while `student` and `teacher` are still raw ViTs.
OLD_WRAP = """    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(student, DINOHead("""

NEW_WRAP = """    # ---- patched by scripts/patch_dino.py ----
    # Load the pretrained backbone into the raw ViTs. This runs before
    # MultiCropWrapper and before DistributedDataParallel, and main_dino.py
    # copies student -> teacher after the wrap anyway, so both end up identical.
    # Self-contained on purpose: the DoRA checkout imports cvdora helpers, but
    # this clone must not depend on where the capstone repo lives.
    if getattr(args, 'pretrained_weights', ''):
        _sd = torch.load(args.pretrained_weights, map_location='cpu',
                         weights_only=False)
        for _key in ('teacher', 'student', 'model', 'state_dict'):
            if isinstance(_sd, dict) and isinstance(_sd.get(_key), dict):
                _sd = _sd[_key]
                break
        # Drop the projection head: released files are backbone-only, and A'
        # must start with the same random head model C started with.
        _sd = {k.replace('module.', '').replace('backbone.', ''): v
               for k, v in _sd.items()
               if 'head.' not in k and 'last_layer' not in k}
        for _name, _net in (('student', student), ('teacher', teacher)):
            _missing, _unexpected = _net.load_state_dict(_sd, strict=False)
            if _missing:
                raise RuntimeError(
                    "--pretrained_weights: %d weights missing for %s; refusing "
                    "to train from a partly random backbone. First few: %s"
                    % (len(_missing), _name, list(_missing)[:6]))
            print('[pretrained] %s: %d tensors loaded, %d ignored'
                  % (_name, len(_sd), len(_unexpected)), flush=True)
    # ------------------------------------------

    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(student, DINOHead("""

OLD_FREEZE = """    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()"""

NEW_FREEZE = """    # ---- patched by scripts/patch_dino.py ----
    # This MUST run before the DistributedDataParallel wrap further down. DDP
    # builds its gradient reducer at construction from the parameters that have
    # requires_grad True, so freezing afterwards leaves the reducer waiting for
    # gradients that never arrive and the SECOND iteration's backward dies with
    # "Expected to have finished reduction in the prior iteration", listing
    # every frozen tensor. That mistake cost a DoRA run; see CLAUDE.md.
    # utils.get_params_groups already skips requires_grad False and the
    # optimizer is built after this point, so nothing else has to change.
    if getattr(args, 'freeze_blocks', 0) > 0:
        _nb = len(student.backbone.blocks)
        _whole = args.freeze_blocks >= _nb
        _frozen = 0
        for _pn, _pp in student.named_parameters():
            if 'backbone.' not in _pn:
                continue
            _tail = _pn.split('backbone.', 1)[-1]
            _hit = _tail.startswith(('patch_embed', 'cls_token', 'pos_embed'))
            if _whole and _tail.startswith('norm.'):
                _hit = True
            if _tail.startswith('blocks.'):
                # Integer compare, never a prefix test: 'blocks.1' is a prefix
                # of 'blocks.10' and 'blocks.11' and would freeze three too many.
                _hit = int(_tail.split('.')[1]) < args.freeze_blocks
            if _hit:
                _pp.requires_grad = False
                _frozen += 1
        _total = sum(1 for _ in student.named_parameters())
        _tag = ' + final norm = WHOLE BACKBONE' if _whole else ''
        print('froze %d/%d student tensors (patch embed + blocks 0..%d%s)'
              % (_frozen, _total, min(args.freeze_blocks, _nb) - 1, _tag),
              flush=True)
    # ------------------------------------------

    # move networks to gpu
    student, teacher = student.cuda(), teacher.cuda()"""

OLD_INIT_FROM = """    # ============ optionally resume training ... ============"""

NEW_INIT_FROM = """    # ---- patched by scripts/patch_dino.py ----
    # Stage 2 of a head-warmup (LP-FT) run. Runs BEFORE restart_from_checkpoint,
    # so a checkpoint.pth already in --output_dir still wins and resume is
    # unchanged. Neither existing path can do this job: --pretrained_weights is
    # backbone-only and would discard the warmed-up head, while auto-resume
    # would also restore the optimizer, the epoch counter and therefore stage
    # 1's finished schedules.
    if getattr(args, 'init_from', ''):
        _ck = torch.load(args.init_from, map_location='cpu', weights_only=False)
        for _which, _model in (('student', student), ('teacher', teacher)):
            if not isinstance(_ck.get(_which), dict):
                raise RuntimeError(
                    "--init_from: %s has no '%s' state dict; it is not a DINO "
                    "training checkpoint (keys: %s)"
                    % (args.init_from, _which, sorted(_ck)[:8]))
            _isd = {(k[len('module.'):] if k.startswith('module.') else k): v
                    for k, v in _ck[_which].items()}
            _tgt = _model.module if hasattr(_model, 'module') else _model
            _missing, _unexpected = _tgt.load_state_dict(_isd, strict=False)
            if _missing:
                raise RuntimeError(
                    "--init_from: %d weights missing for %s; refusing to "
                    "continue from a partly random model. First few: %s"
                    % (len(_missing), _which, list(_missing)[:6]))
            print('[init_from] %s: %d tensors loaded, %d ignored'
                  % (_which, len(_isd), len(_unexpected)), flush=True)
        if isinstance(_ck.get('dino_loss'), dict):
            dino_loss.load_state_dict(_ck['dino_loss'])
            print('[init_from] dino_loss centre carried over', flush=True)
    # ------------------------------------------

    # ============ optionally resume training ... ============"""

OLD_SIG = """    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):"""
NEW_SIG = """    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number,
                 local_crops_size=96, grayscale_prob=0.2):"""

OLD_CALL = """        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )"""
NEW_CALL = """        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
        args.local_crops_size,
        args.grayscale_prob,
    )"""

OLD_GRAY = """            transforms.RandomGrayscale(p=0.2),"""

NEW_GRAY = """            # ---- patched by scripts/patch_dino.py ----
            # 0.2 upstream (ImageNet is colour); the camera-trap queries are
            # 61.8% infrared greyscale, so --grayscale_prob 0.6 matches the
            # fine-tuning distribution to the test distribution. Unlike
            # --freeze_blocks and --init_from, which can only limit damage and
            # so have model A as their ceiling, this one adds an invariance the
            # task actually requires, and is therefore the only lever here that
            # could in principle score ABOVE A.
            transforms.RandomGrayscale(p=grayscale_prob),"""

OLD_LOCAL = """        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale, interpolation=Image.BICUBIC),"""

NEW_LOCAL = """        self.local_transfo = transforms.Compose([
            # ---- patched by scripts/patch_dino.py ----
            # 96 upstream; model A' passes 112 to match DoRA's local crops.
            transforms.RandomResizedCrop(local_crops_size, scale=local_crops_scale, interpolation=Image.BICUBIC),"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dino-dir", required=True)
    ap.add_argument("--revert", action="store_true")
    args = ap.parse_args()

    main_py = os.path.join(args.dino_dir, "main_dino.py")
    utils_py = os.path.join(args.dino_dir, "utils.py")
    if not os.path.exists(main_py):
        sys.exit(f"no main_dino.py in {args.dino_dir} -- is that a DINO checkout?")

    if args.revert:
        done = False
        for live in (main_py, utils_py):
            backup = live + ".orig"
            if os.path.exists(backup):
                shutil.copy2(backup, live)
                print(f"reverted {live} from {backup}")
                done = True
        print("nothing to revert" if not done else "")
        return

    orig = main_py + ".orig"
    if not os.path.exists(orig):
        shutil.copy2(main_py, orig)
        print(f"backed up -> {orig}")

    # newline="" preserves the file's own line endings. Without it Python
    # rewrites LF as CRLF on Windows and every line shows as changed, which
    # makes the patch impossible to review (CLAUDE.md section 11.8).
    src = open(orig, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in src else "\n"

    def conv(s):
        return s.replace("\n", nl) if nl != "\n" else s

    applied = []

    # Every edit is anchored and counted. A silent no-op here would produce a
    # run that looks fine and answers a different question, which is worse than
    # a crash, so a missing or duplicated anchor is fatal.
    edits = [
        ("\n    return parser", "\n" + NEW_ARGS, "argparse flags (4)"),
        (OLD_WRAP, NEW_WRAP, "pretrained init (1)"),
        (OLD_FREEZE, NEW_FREEZE, "freeze_blocks (1)"),
        (OLD_INIT_FROM, NEW_INIT_FROM, "init_from (1)"),
        (OLD_SIG, NEW_SIG, "local crop signature"),
        (OLD_CALL, NEW_CALL, "local crop call site"),
        (OLD_LOCAL, NEW_LOCAL, "local crop transform"),
        (OLD_GRAY, NEW_GRAY, "grayscale probability"),
    ]
    for old, new, label in edits:
        o = conv(old)
        if src.count(o) != 1:
            sys.exit(f"anchor for {label} found {src.count(o)} times, need 1")
        src = src.replace(o, conv(new), 1)
    applied.append("argparse flags (4)")
    applied.append("pretrained init (1)")
    applied.append("freeze_blocks (1)")
    applied.append("init_from (1)")
    applied.append("local_crops_size (3)")
    applied.append("grayscale_prob (4)")

    open(main_py, "w", encoding="utf-8", newline="").write(src)

    # torch.load(weights_only=False) in utils.py, so resume works on torch
    # >= 2.6. The default flipped to True, which rejects the argparse Namespace
    # DINO stores in its checkpoint -- and it fails on resume, after an epoch
    # has already been paid for. We wrote the checkpoint ourselves, so this is
    # the trusted case the error message describes.
    if os.path.exists(utils_py):
        u_orig = utils_py + ".orig"
        if not os.path.exists(u_orig):
            shutil.copy2(utils_py, u_orig)
        u = open(u_orig, encoding="utf-8", newline="").read()
        u2, n = re.subn(r'torch\.load\((\w+), map_location="cpu"\)',
                        lambda m: 'torch.load(' + m.group(1) +
                                  ', map_location="cpu", weights_only=False)', u)
        if n:
            open(utils_py, "w", encoding="utf-8", newline="").write(u2)
            applied.append(f"utils.py torch.load weights_only ({n})")

    # Always regenerated from the pristine .orig, so re-running is safe and
    # always produces the same file.
    print("\npatches applied (regenerated from .orig): " + ", ".join(applied))
    print(f"\nverify with:  diff {orig} {main_py}")


if __name__ == "__main__":
    main()
