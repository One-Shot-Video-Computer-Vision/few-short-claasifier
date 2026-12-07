#!/usr/bin/env python
"""Download the pretrained backbones for models A and B.

DoRA's releases are Google Drive files (needs gdown); DINO's is a direct URL.
Checkpoint URLs and epoch counts were read off the DoRA_ICLR24 README.
"""
import argparse, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.registry import MODELS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--out-dir", default="checkpoints")
    args = ap.parse_args()

    # A typo used to print one warning and carry on with exit status 0, so the
    # download silently did nothing and the failure surfaced much later as
    # "no checkpoint at checkpoints/A_dino_imagenet.pth" inside knn_sanity.py.
    # Registry keys are full names: "A" is not one, and would be ambiguous
    # between A_dino_imagenet and A_dino_venice_100ep anyway.
    unknown = [m for m in args.models if m not in MODELS]
    if unknown:
        sys.exit("unknown model name(s): " + ", ".join(unknown)
                 + "\nuse a full registry key:\n  " + "\n  ".join(MODELS))

    os.makedirs(args.out_dir, exist_ok=True)
    failed = []

    for name in args.models:
        cfg = MODELS[name]
        dest = os.path.join(args.out_dir, name + ".pth")
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"[skip] {name}  ({os.path.getsize(dest)/1e6:.0f} MB)"); continue
        print(f"[get ] {name}: {cfg['note']}")
        if "url" in cfg:
            cmd = ["curl", "-sSL", "-o", dest, cfg["url"]]
        else:
            cmd = [sys.executable, "-I", "-m", "gdown",
                   "-O", dest, "--", cfg["gdrive"]]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        ok = os.path.exists(dest) and os.path.getsize(dest) > 1_000_000
        if ok:
            print(f"       -> {dest}  {os.path.getsize(dest)/1e6:.0f} MB")
        else:
            print(f"   FAILED: {(r.stderr or r.stdout or '')[-400:]}")
            failed.append(name)
            if os.path.exists(dest):
                os.remove(dest)


    if failed:
        # All four B / A-venice releases are 404 (CLAUDE.md 11.1), so asking
        # for one is expected to land here. Exit non-zero so a caller notices.
        sys.exit("could not download: " + ", ".join(failed))


if __name__ == "__main__":
    main()
