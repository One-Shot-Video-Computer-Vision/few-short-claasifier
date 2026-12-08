#!/usr/bin/env python
"""Patch a facebookresearch/dino checkout so it can train model A'.

Model A' is DINO fine-tuned on the SAME frames model C is fine-tuned on, from
the SAME init, for the SAME number of steps. Upstream `main_dino.py` cannot do
that out of the box for one reason: it is a from-scratch pretraining script and
has no `--pretrained_weights`, so every run would start from random weights and
C vs A' would measure the initialisation as well as the method.

Three edits, all idempotent, all revertible (`--revert` restores the `.orig`):

1. `--pretrained_weights` in the argparse.
2. Load that file into the RAW ViTs, before `MultiCropWrapper` and before the
   DDP wrap. The released DINO file is backbone-only, so the 65,536-dim
   DINOHead stays random -- exactly as it does for model C. That symmetry is
   deliberate: CLAUDE.md records the random head as one of model C's four
   confounds, and A' only removes it as a confound by sharing it.
3. `torch.load(..., weights_only=False)` in `utils.py`, without which resume
   fails on torch >= 2.6 -- and it fails AFTER an epoch has been paid for.

4. `--local_crops_size`, defaulting to upstream's 96. DINO hard-codes 96 px
   local crops; DoRA hard-codes 112. That difference is incidental -- it is not
   part of either method -- so A' passes 112 to remove it as a confound. The
   default leaves upstream behaviour untouched.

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
    # ------------------------------------------------------------

    return parser'''

# Anchored on the comment line immediately above the student wrapper, so the
# insert lands while `student` and `teacher` are still raw ViTs and nothing is
# in DDP yet. Freezing or loading after the DDP wrap is what cost a DoRA run
# (CLAUDE.md, "The freeze must happen BEFORE the DDP wrap").
OLD_WRAP = """    # multi-crop wrapper handles forward with inputs of different resolutions
    student = utils.MultiCropWrapper(student, DINOHead("""

NEW_WRAP = '''    # ---- patched by scripts/patch_dino.py ----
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
    student = utils.MultiCropWrapper(student, DINOHead('''


OLD_LOCAL = """        self.local_transfo = transforms.Compose([
            transforms.RandomResizedCrop(96, scale=local_crops_scale, interpolation=Image.BICUBIC),"""

NEW_LOCAL = """        self.local_transfo = transforms.Compose([
            # ---- patched by scripts/patch_dino.py ----
            # 96 upstream; model A' passes 112 to match DoRA's local crops.
            transforms.RandomResizedCrop(local_crops_size, scale=local_crops_scale, interpolation=Image.BICUBIC),"""

OLD_SIG = """    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number):"""
NEW_SIG = """    def __init__(self, global_crops_scale, local_crops_scale, local_crops_number,
                 local_crops_size=96):"""

OLD_CALL = """        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
    )"""
NEW_CALL = """        args.global_crops_scale,
        args.local_crops_scale,
        args.local_crops_number,
        args.local_crops_size,
    )"""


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

    # 1. argparse flag, inserted in place of `return parser`
    pat = conv("\n    return parser")
    if src.count(pat) != 1:
        sys.exit(f"anchor `return parser` found {src.count(pat)} times, need 1")
    src = src.replace(pat, "\n" + conv(NEW_ARGS), 1)
    applied.append("argparse flag (1)")

    # 2. load the pretrained backbone, before the wrappers and before DDP
    old_wrap = conv(OLD_WRAP)
    if src.count(old_wrap) != 1:
        sys.exit(f"anchor MultiCropWrapper found {src.count(old_wrap)} times, need 1")
    src = src.replace(old_wrap, conv(NEW_WRAP), 1)
    applied.append("pretrained init (1)")

    # 3. configurable local crop size: signature, call site, and the
    #    transform itself. All three must change together or the constructor
    #    takes an argument it never uses, which would fail silently.
    for old, new, label in ((OLD_SIG, NEW_SIG, "local crop signature"),
                            (OLD_CALL, NEW_CALL, "local crop call site"),
                            (OLD_LOCAL, NEW_LOCAL, "local crop transform")):
        o = conv(old)
        if src.count(o) != 1:
            sys.exit(f"anchor for {label} found {src.count(o)} times, need 1")
        src = src.replace(o, conv(new), 1)
    applied.append("local_crops_size (3)")

    open(main_py, "w", encoding="utf-8", newline="").write(src)

    # 3. torch.load(weights_only=False) in utils.py, so resume works on
    #    torch >= 2.6. The default flipped to True, which rejects the argparse
    #    Namespace DINO stores in its checkpoint -- and it fails on resume,
    #    after an epoch has already been paid for. We wrote the checkpoint
    #    ourselves, so this is the trusted case the error message describes.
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
