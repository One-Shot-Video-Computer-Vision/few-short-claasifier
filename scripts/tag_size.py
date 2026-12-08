#!/usr/bin/env python
"""Tag every test-set image near / far, from the LILA bounding boxes.

Why this axis matters for THIS project and not only as a breakdown: model C
was fine-tuned on MammalNet trimmed YouTube clips, where the animal is close,
centred and fills much of the frame, and DoRA's objective spends its capacity
finding and tracking that animal across 8 frames. ImageNet (model A) is also
object-centric but at photographic framing. Camera traps are the opposite case
-- often a small animal far away in clutter. So "how big is the animal" is the
axis on which C's fine-tuning data is most and least like the test image, and
it is where C has the best mechanical reason to beat A.

`bbox` is NOT in caltech_images_20210113.json (0 of 245,118 annotations carry
one), so the boxes come from the separate LILA file. Size is the LARGEST box
in the image as a fraction of image area, which is person 4's definition in
src/cct.py -- the same number, so the two analyses are comparable.

Writes outputs/testset/size_flags.csv (image_id, box_frac, size) and leaves the
locked manifest untouched. Images with no box get size "" and are excluded
from the breakdown rather than guessed at.

  python scripts/tag_size.py                      # downloads 38 MB once
  python scripts/tag_size.py --quantile 0.33      # far = bottom third
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request

BBOX_URL = ("https://storage.googleapis.com/public-datasets-lila/"
            "caltechcameratraps/labels/caltech_bboxes_20200316.json")

CR = chr(13)
LF = chr(10)


def fetch(url, dest, tries=6):
    """Download with resume.

    A plain urlopen loop is not enough: this 38 MB file was reset mid-stream by
    the remote host on the first attempt here, and restarting from zero would
    meet the same risk again. Each try continues the .part file with an HTTP
    Range request, so a reset costs only what was left.
    """
    if os.path.exists(dest) and os.path.getsize(dest) > 3e7:
        print("already have %s (%.0f MB)" % (dest, os.path.getsize(dest) / 1e6))
        return
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    tmp, total = dest + ".part", 0
    print("downloading " + url)
    print("  -> " + dest)
    for attempt in range(1, tries + 1):
        got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        req = urllib.request.Request(url)
        if got:
            req.add_header("Range", "bytes=%d-" % got)
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                if got and r.status != 206:          # server ignored Range
                    got, mode = 0, "wb"
                else:
                    mode = "ab" if got else "wb"
                total = total or int(r.headers.get("content-length", 0)) + got
                with open(tmp, mode) as f:
                    while True:
                        b = r.read(1 << 20)
                        if not b:
                            break
                        f.write(b)
                        got += len(b)
                        print(CR + "  %6.1f / %.1f MB   (try %d)"
                              % (got / 1e6, total / 1e6, attempt), end="")
            print()
            if total and got < total:
                raise OSError("short read %d/%d" % (got, total))
            break
        except Exception as e:
            print(LF + "  try %d/%d failed: %s: %s"
                  % (attempt, tries, type(e).__name__, e))
            if attempt == tries:
                have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
                sys.exit("gave up after %d tries; %s holds %d bytes and the "
                         "next run resumes from there" % (tries, tmp, have))
            time.sleep(2 * attempt)
    os.replace(tmp, dest)
    print("  got %.1f MB" % (os.path.getsize(dest) / 1e6))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--bbox-json",
                    default="data/lila_bbox/caltech_bboxes_20200316.json",
                    help="its own directory: this is downloaded data")
    ap.add_argument("--out", default="outputs/testset/size_flags.csv")
    ap.add_argument("--quantile", type=float, default=0.33,
                    help="far = below this quantile of box_frac among QUERY "
                         "images, near = above 1 - it. The middle third is "
                         "left untagged so the two groups contrast instead of "
                         "touching. Measured on the queries so the split does "
                         "not depend on how many references were downloaded.")
    a = ap.parse_args()

    fetch(BBOX_URL, a.bbox_json)

    rows = list(csv.DictReader(open(a.manifest, encoding="utf-8")))
    want = set(r["image_id"] for r in rows)
    print("manifest has %d images" % len(want))

    with open(a.bbox_json, encoding="utf-8") as f:
        bb = json.load(f)
    dims = {i["id"]: (i.get("width"), i.get("height")) for i in bb["images"]}
    frac = {}
    for an in bb["annotations"]:
        if "bbox" not in an or an["image_id"] not in want:
            continue
        w, h = dims.get(an["image_id"], (None, None))
        if not w or not h:
            continue
        _x, _y, bw, bh = an["bbox"]
        frac[an["image_id"]] = max(frac.get(an["image_id"], 0.0),
                                   bw * bh / (w * h))
    print("boxes cover %d/%d of them (%.1f%%)"
          % (len(frac), len(want), 100 * len(frac) / len(want)))
    if not frac:
        sys.exit("no boxes matched -- the bbox file may use different image ids")

    qf = sorted(frac[r["image_id"]] for r in rows
                if r["split"] == "query" and r["image_id"] in frac)
    if len(qf) < 50:
        sys.exit("only %d query images have a box -- too few to split" % len(qf))
    lo = qf[int(a.quantile * (len(qf) - 1))]
    hi = qf[int((1 - a.quantile) * (len(qf) - 1))]
    print("query box_frac: min %.5f  q%.2f %.5f  median %.5f  q%.2f %.5f  "
          "max %.5f   (%d with a box)"
          % (qf[0], a.quantile, lo, qf[len(qf) // 2], 1 - a.quantile, hi,
             qf[-1], len(qf)))

    out = []
    for r in rows:
        f = frac.get(r["image_id"])
        out.append(dict(image_id=r["image_id"], split=r["split"],
                        species=r["species"],
                        box_frac="" if f is None else round(f, 6),
                        size="" if f is None else
                             ("far" if f <= lo else
                              "near" if f >= hi else "mid")))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print()
    print("wrote %s (%d rows)" % (a.out, len(out)))

    for sp in sorted(set(o["split"] for o in out)):
        g = [o for o in out if o["split"] == sp]
        c = {k: sum(1 for o in g if o["size"] == k)
             for k in ("far", "mid", "near", "")}
        print("  %-20s %5d  far %5d  mid %5d  near %5d  no box %5d"
              % (sp, len(g), c["far"], c["mid"], c["near"], c[""]))

    print()
    print("per class, among QUERY images with a box:")
    q = [o for o in out if o["split"] == "query" and o["size"]]
    for c in sorted(set(o["species"] for o in q)):
        cg = [o for o in q if o["species"] == c]
        n_far = sum(1 for o in cg if o["size"] == "far")
        n_near = sum(1 for o in cg if o["size"] == "near")
        med = sorted(float(o["box_frac"]) for o in cg)[len(cg) // 2]
        print("    %-12s n=%4d  far %4d  near %4d  median box %5.2f%% of frame"
              % (c, len(cg), n_far, n_near, 100 * med))


if __name__ == "__main__":
    main()
