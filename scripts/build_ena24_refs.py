#!/usr/bin/env python
"""Build a cross-dataset reference pool: ENA24 images for the 11 Caltech classes.

Why this is worth a run. Every number in the project so far registers a species
from a Caltech Camera Traps photo and queries other Caltech cameras, so the
domain shift is camera-to-camera inside one project in California. The
realistic deployment is different: you register species once from whatever
reference library you have, and deploy somewhere else entirely. ENA24 is that
other library -- the same 11 species, photographed by the University of
Missouri in eastern North America, different cameras, different vegetation,
different IR hardware -- and it covers all eleven with 290 to 851 boxes each.

It also has bounding boxes, which Caltech's label file does not, so a reference
can be **cropped to the animal**. That is the reference a person would actually
choose from a field guide, and it is the one condition the existing test set
cannot offer.

Two reference styles are produced so the effect of cropping is separable:
  full  -- the whole frame, as Caltech references are
  crop  -- the largest box, padded, which is a clean portrait of the animal

  python scripts/build_ena24_refs.py --per-class 30
  python scripts/build_ena24_refs.py --per-class 30 --download
"""
import argparse
import csv
import json
import os
import sys
import time
import urllib.request

META_URL = "https://storage.googleapis.com/public-datasets-lila/ena24/ena24.json"
IMG_URL = "https://storage.googleapis.com/public-datasets-lila/ena24/images/{}"

# ENA24 category -> the Caltech class it stands for. Two ENA24 species map onto
# one Caltech class in two places, which is a fact about the label sets and not
# a choice: Caltech's "fox" does not distinguish grey from red, and its
# "squirrel" does not distinguish fox from grey squirrel.
MAP = {
    "Coyote": "coyote",
    "White_Tailed_Deer": "deer",
    "Eastern Cottontail": "rabbit",
    "Virginia Opossum": "opossum",
    "Northern Raccoon": "raccoon",
    "Bobcat": "bobcat",
    "Dog": "dog",
    "Eastern Fox Squirrel": "squirrel",
    "Eastern Gray Squirrel": "squirrel",
    "Domestic Cat": "cat",
    "Striped Skunk": "skunk",
    "Grey Fox": "fox",
    "Red Fox": "fox",
}


def fetch(url, dest, tries=5):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    tmp = dest + ".part"
    for a in range(1, tries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                f.write(r.read())
            os.replace(tmp, dest)
            return "ok"
        except Exception as e:
            if a == tries:
                return "fail: %s" % e
            time.sleep(2 ** (a - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", default="data/ena24/ena24.json")
    ap.add_argument("--out-dir", default="data/ena24/images")
    ap.add_argument("--manifest", default="outputs/testset/ena24_refs.csv")
    ap.add_argument("--per-class", type=int, default=30)
    ap.add_argument("--min-box-frac", type=float, default=0.01,
                    help="skip boxes smaller than this fraction of the frame: a "
                         "reference should actually show the animal")
    ap.add_argument("--one-box-only", action="store_true", default=True,
                    help="only images with a single animal box, so the crop is "
                         "unambiguous and the full frame has one subject")
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--seed", type=int, default=20261209)
    a = ap.parse_args()

    if not os.path.exists(a.meta):
        os.makedirs(os.path.dirname(a.meta) or ".", exist_ok=True)
        print("fetching " + META_URL)
        r = fetch(META_URL, a.meta)
        if r.startswith("fail"):
            sys.exit(r)
    d = json.load(open(a.meta, encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    dims = {i["id"]: (i["width"], i["height"], i["file_name"]) for i in d["images"]}

    # group annotations per image, so "single animal" can be enforced
    per_img = {}
    for an in d["annotations"]:
        per_img.setdefault(an["image_id"], []).append(an)

    cand = {}
    for iid, anns in per_img.items():
        animal = [x for x in anns if cats[x["category_id"]] in MAP]
        if not animal:
            continue
        if a.one_box_only and len(anns) != 1:
            continue                      # a second box means a human, vehicle or
                                          # a second species in frame
        an = animal[0]
        if "bbox" not in an:
            continue
        w, h, fn = dims[iid]
        bw, bh = an["bbox"][2], an["bbox"][3]
        frac = bw * bh / float(w * h)
        if frac < a.min_box_frac:
            continue
        cls = MAP[cats[an["category_id"]]]
        cand.setdefault(cls, []).append(dict(
            image_id=str(iid), file_name=fn, ena24_species=cats[an["category_id"]],
            species=cls, width=w, height=h,
            bbox_x=an["bbox"][0], bbox_y=an["bbox"][1],
            bbox_w=bw, bbox_h=bh, box_frac=round(frac, 6)))

    import random
    rng = random.Random(a.seed)
    rows = []
    print("candidates per class (single animal, box >= %.0f%% of frame):"
          % (100 * a.min_box_frac))
    for cls in sorted(cand):
        pool = cand[cls]
        # Prefer bigger boxes: a reference should be legible. Take the top half
        # by box area, then sample from it, so the pool is good but not just
        # the 30 biggest animals in the dataset.
        pool.sort(key=lambda r: -r["box_frac"])
        top = pool[:max(a.per_class, len(pool) // 2)]
        pick = rng.sample(top, min(a.per_class, len(top)))
        pick.sort(key=lambda r: -r["box_frac"])
        rows.extend(pick)
        print("  %-9s %4d candidates -> %2d chosen, box_frac %.3f..%.3f"
              % (cls, len(pool), len(pick), pick[-1]["box_frac"],
                 pick[0]["box_frac"]))

    missing = sorted(set(MAP.values()) - set(cand))
    if missing:
        print("  !! no candidates for: " + ", ".join(missing))

    os.makedirs(os.path.dirname(a.manifest) or ".", exist_ok=True)
    with open(a.manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote %s (%d rows, %d classes)"
          % (a.manifest, len(rows), len(set(r["species"] for r in rows))))

    if not a.download:
        print("re-run with --download to fetch the images")
        return

    os.makedirs(a.out_dir, exist_ok=True)
    counts = {"ok": 0, "skip": 0}
    for i, r in enumerate(rows, 1):
        dst = os.path.join(a.out_dir, r["file_name"])
        res = fetch(IMG_URL.format(r["file_name"]), dst)
        counts[res] = counts.get(res, 0) + 1
        if res.startswith("fail"):
            print("  !! %s: %s" % (r["file_name"], res))
        if i % 50 == 0 or i == len(rows):
            print("  [%d/%d] %s" % (i, len(rows), counts))
    print("images -> %s" % a.out_dir)


if __name__ == "__main__":
    main()
