"""Caltech Camera Traps metadata: species, camera, capture hour and box size for every image."""
import collections
import json
from functools import cache

import numpy as np
import pandas as pd

from common import CLASSES, META


@cache
def image_table():
    """One row per CCT image. `labels` joins the species names with '|'; box_frac is NaN without a box."""
    lab = json.load(open(META / "caltech_images_20210113.json"))
    splits = json.load(open(META / "CaltechCameraTrapsSplits_v0.json"))["splits"]
    boxes = json.load(open(META / "caltech_bboxes_20200316.json"))

    cats = {c["id"]: c["name"] for c in lab["categories"]}
    img_cats = collections.defaultdict(set)
    for a in lab["annotations"]:
        img_cats[a["image_id"]].add(cats[a["category_id"]])

    # Largest box as a fraction of the image area.
    box_img = {i["id"]: i for i in boxes["images"]}
    box_frac = {}
    for a in boxes["annotations"]:
        if "bbox" not in a:
            continue
        im = box_img[a["image_id"]]
        f = a["bbox"][2] * a["bbox"][3] / (im["width"] * im["height"])
        box_frac[a["image_id"]] = max(box_frac.get(a["image_id"], 0.0), f)

    split_of = {str(l): "train" for l in splits["train"]}
    split_of.update({str(l): "val" for l in splits["val"]})

    df = pd.DataFrame([dict(
        image_id=im["id"], file_name=im["file_name"], labels="|".join(sorted(img_cats.get(im["id"], ()))),
        split=split_of.get(str(im["location"])), location=im["location"], seq_id=im["seq_id"],
        date_captured=im.get("date_captured", ""), box_frac=box_frac.get(im["id"], np.nan),
    ) for im in lab["images"]])
    df["hour"] = pd.to_numeric(df.date_captured.str[11:13], errors="coerce")
    df["night_hour"] = (df.hour < 6) | (df.hour >= 18)
    return df


@cache
def near_threshold():
    """Per-class median box size over boxed images that contain exactly one of the 11 classes.

    An image is "near" when its largest box is at least its class's median.
    """
    df = image_table()
    one = df[df.labels.isin(CLASSES) & df.box_frac.notna()]
    return one.groupby("labels").box_frac.median()
