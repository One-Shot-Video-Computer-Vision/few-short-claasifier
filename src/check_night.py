"""Step 3: check day/night labels against the image itself.

Most night shots in CCT are infrared and grayscale (R = G = B), but the hour in
date_captured is not reliable on its own: some cameras store 12:xx AM as hour 12,
so infrared midnight shots look like noon. Some cameras use a white flash, so
their night shots are in colour.

Final rule: night = infrared OR hour-based night. `ir` keeps the image-only label.
"""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from common import IMAGES, load_index, run_dir


IR_THRESHOLD = 2.0  # images with chroma below this are infrared (no colour)


def chroma(path):
    """Mean absolute difference between colour channels, 0-255 scale."""
    im = Image.open(path)
    im.draft("RGB", (256, 256))
    x = np.asarray(im.convert("RGB"), dtype=np.float32)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    return float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--threshold", type=float, default=IR_THRESHOLD,
                    help="images with chroma below this are treated as infrared (night)")
    args = ap.parse_args()

    df = load_index(args.run)
    df["chroma"] = [chroma(IMAGES / f) for f in tqdm(df.file_name, desc="check night")]
    df["ir"] = df.chroma < args.threshold
    df["night"] = df.ir | df.night_hour
    df.to_csv(run_dir(args.run) / "images.csv", index=False)

    print("chroma histogram (count per bin):")
    hist, edges = np.histogram(df.chroma, bins=[0, 0.5, 1, 2, 3, 5, 10, 20, 1000])
    for n, lo, hi in zip(hist, edges[:-1], edges[1:]):
        print(f"  {lo:>5g}-{hi:<5g} {n}")
    print("\nhour-based label vs image-based label:")
    print(pd.crosstab(df.night_hour.map({False: "hour: day", True: "hour: night"}),
                      df.ir.map({False: "image: colour", True: "image: IR"})).to_string())
    changed = (df.night != df.night_hour).sum()
    flash = (df.night & ~df.ir).sum()
    print(f"\n{changed} of {len(df)} images ({100 * changed / len(df):.1f}%) moved from day to night "
          f"(infrared despite a daytime hour)")
    print(f"{flash} night images are colour (white flash); {df.night.sum()} night, {(~df.night).sum()} day in total")


if __name__ == "__main__":
    main()
