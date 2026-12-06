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
    os.makedirs(args.out_dir, exist_ok=True)

    for name in args.models:
        if name not in MODELS:
            print(f"!! unknown model {name}; known: {list(MODELS)}"); continue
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
            if os.path.exists(dest):
                os.remove(dest)


if __name__ == "__main__":
    main()
