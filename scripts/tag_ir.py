#!/usr/bin/env python
"""Tag every test-set image as infrared (greyscale) or colour, by looking at it.

Why this exists: the manifest's `night_by_time` column is unreliable and the
project must not use it for the day/night axis. Measured 8 Dec 2026, all 326
reference candidates carry `night_by_time = False` and yet 162 of them (49.7%)
are infrared; some CCT cameras also store 12:38 AM as hour 12, so the timestamp
cannot be repaired by arithmetic. Camera traps switch to an IR emitter at
night and write a greyscale JPEG, so the pixels answer the question directly.

Writes outputs/testset/ir_flags.csv (image_id, ir, spread99) and leaves the
locked manifest untouched -- this adds a column, it does not change which
images are in the test set.

Test: an image is IR when the 99th percentile of the per-pixel channel spread
(max channel - min channel) is <= --threshold. The percentile rather than the
mean because JPEG chroma noise and coloured timestamp banners put a few
coloured pixels in otherwise grey frames; 99% tolerates those without letting
a genuinely colour image through.

  python scripts/tag_ir.py                       # every split that is downloaded
  python scripts/tag_ir.py --split query validation
"""
import argparse, csv, os, sys

import numpy as np
from PIL import Image


def spread99(path, max_side=256):
    """99th percentile of (max - min) across RGB, 0-255. Small = greyscale."""
    with Image.open(path) as im:
        im.draft("RGB", (max_side, max_side))      # JPEG fast path, ~8x quicker
        im = im.convert("RGB")
        im.thumbnail((max_side, max_side))
        a = np.asarray(im, dtype=np.int16)
    return float(np.percentile(a.max(2) - a.min(2), 99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--image-root", default="data/cct_images")
    ap.add_argument("--out", default="outputs/testset/ir_flags.csv")
    ap.add_argument("--split", nargs="*", default=None,
                    help="default: whichever splits have images on disk")
    ap.add_argument("--threshold", type=float, default=8.0)
    a = ap.parse_args()

    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    todo = []
    for r in rows:
        if a.split and r["split"] not in a.split:
            continue
        p = os.path.join(a.image_root, r["split"], r["species"],
                         r["file_name"].replace("/", "_"))
        if os.path.exists(p):
            todo.append((r, p))
    if not todo:
        sys.exit(f"no images found under {a.image_root} -- run "
                 "scripts/fetch_testset_images.py first")

    print(f"{len(todo)} images to look at (threshold {a.threshold})")
    out, bad = [], 0
    for i, (r, p) in enumerate(todo, 1):
        try:
            s = spread99(p)
        except Exception as e:                      # a truncated download
            bad += 1
            print(f"  !! {p}: {e}")
            continue
        out.append(dict(image_id=r["image_id"], split=r["split"],
                        species=r["species"], ir=int(s <= a.threshold),
                        spread99=round(s, 2),
                        night_by_time=r.get("night_by_time", "")))
        if i % 500 == 0:
            print(f"  {i}/{len(todo)}")

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {a.out}  ({len(out)} rows, {bad} unreadable)")

    # ---- what it found, and how far the timestamp column is off -------------
    for sp in sorted({o["split"] for o in out}):
        g = [o for o in out if o["split"] == sp]
        ir = sum(o["ir"] for o in g)
        dis = sum(1 for o in g if o["night_by_time"] in ("0", "1")
                  and o["ir"] != int(o["night_by_time"]))
        print(f"  {sp:20s} {len(g):5d} images  IR {ir:5d} ({100*ir/len(g):4.1f}%)"
              f"   disagrees with night_by_time {dis:5d} ({100*dis/len(g):4.1f}%)")

    print("\nper class, IR %:")
    for sp in sorted({o["split"] for o in out}):
        g = [o for o in out if o["split"] == sp]
        print(f"  [{sp}]")
        for c in sorted({o["species"] for o in g}):
            cg = [o for o in g if o["species"] == c]
            ir = sum(o["ir"] for o in cg)
            flag = "   <-- no colour image at all" if ir == len(cg) else ""
            print(f"    {c:12s} {ir:4d}/{len(cg):<4d} {100*ir/len(cg):5.1f}%{flag}")


if __name__ == "__main__":
    main()
