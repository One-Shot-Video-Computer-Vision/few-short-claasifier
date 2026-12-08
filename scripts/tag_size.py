#!/usr/bin/env python
"""Tag every test-set image near / far, from the LILA bounding boxes.

Why this axis matters for THIS project and not only as a breakdown: model C
was fine-tuned on MammalNet trimmed YouTube clips, where the animal is close,
centred and fills much of the frame, and DoRA's objective spends its capacity
finding and tracking that animal. ImageNet (model A) is also object-centric but
at photographic framing. Camera traps are the opposite case -- often a small
animal far away in clutter. So "how big is the animal" is the axis on which C's
fine-tuning data is most and least like the test image, and it is where C has
the best mechanical reason to beat A.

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
import argparse, csv, json, os, sys, urllib.request

BBOX_URL = ("https://storage.googleapis.com/public-datasets-lila/"
            "caltechcameratraps/labels/caltech_bboxes_20200316.json")


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 3e7:
        print(f"already have {dest} ({os.path.getsize(dest)/1e6:.0f} MB)")
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"downloading {url}\n  -> {dest}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        total, got = int(r.headers.get("content-length", 0)), 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if total:
                print(f"\r  {got/1e6:6.1f} / {total/1e6:.1f} MB", end="")
    print()
    os.replace(tmp, dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--bbox-json", default="data/lila_bbox/caltech_bboxes_20200316.json",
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
    want = {r["image_id"] for r in rows}
    print(f"manifest has {len(want)} images")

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
        x, y, bw, bh = an["bbox"]
        frac[an["image_id"]] = max(frac.get(an["image_id"], 0.0), bw * bh / (w * h))
    print(f"boxes cover {len(frac)}/{len(want)} of them "
          f"({100*len(frac)/len(want):.1f}%)")
    if not frac:
        sys.exit("no boxes matched -- the bbox file may use different image ids")

    qf = sorted(frac[r["image_id"]] for r in rows
                if r["split"] == "query" and r["image_id"] in frac)
    if len(qf) < 50:
        sys.exit(f"only {len(qf)} query images have a box -- too few to split")
    lo = qf[int(a.quantile * (len(qf) - 1))]
    hi = qf[int((1 - a.quantile) * (len(qf) - 1))]
    print(f"query box_frac: min {qf[0]:.5f}  q{a.quantile:.2f} {lo:.5f}  "
          f"median {qf[len(qf)//2]:.5f}  q{1-a.quantile:.2f} {hi:.5f}  "
          f"max {qf[-1]:.5f}   ({len(qf)} with a box)")

    out = []
    for r in rows:
        f = frac.get(r["image_id"])
        out.append(dict(image_id=r["image_id"], split=r["split"],
                        species=r["species"],
                        box_frac="" if f is None else round(f, 6),
                        size="" if f is None else
                             ("far" if f <= lo else "near" if f >= hi else "mid")))

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(f"\nwrote {a.out} ({len(out)} rows)")

    for sp in sorted({o["split"] for o in out}):
        g = [o for o in out if o["split"] == sp]
        c = {k: sum(1 for o in g if o["size"] == k)
             for k in ("far", "mid", "near", "")}
        print(f"  {sp:20s} {len(g):5d}  far {c['far']:5d}  mid {c['mid']:5d}  "
              f"near {c['near']:5d}  no box {c['']:5d}")

    print("\nper class, among QUERY images with a box:")
    q = [o for o in out if o["split"] == "query" and o["size"]]
    for c in sorted({o["species"] for o in q}):
        cg = [o for o in q if o["species"] == c]
        n_far = sum(1 for o in cg if o["size"] == "far")
        n_near = sum(1 for o in cg if o["size"] == "near")
        med = sorted(float(o["box_frac"]) for o in cg)[len(cg)//2]
        print(f"    {c:12s} n={len(cg):4d}  far {n_far:4d}  near {n_near:4d}  "
              f"median box {100*med:5.2f}% of frame")


if __name__ == "__main__":
    main()
