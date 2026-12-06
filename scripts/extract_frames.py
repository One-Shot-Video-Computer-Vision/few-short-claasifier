#!/usr/bin/env python
"""Extract the fine-tuning frames for Task 2 (DINO -> model A').

CLAUDE.md section 2 requires that C and A' see the SAME frames, or the
comparison is not valid. The only safe way to guarantee that is to derive the
frame list from the very same index the DoRA dataset iterates, rather than
re-sampling independently. So this script builds MammalNetClipDataset with the
identical arguments used for the DoRA run and dumps exactly the frames its
windows would read.

Output is an ImageFolder tree, which DINO's main_dino.py reads directly:
    out_dir/<species>/<clip_id>_f<frame_index>.jpg
"""
import argparse, csv, os, sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cvdora.clip_dataset import MammalNetClipDataset, _Decoder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    # These four MUST match the DoRA fine-tuning run.
    ap.add_argument("--num-frames", type=int, default=8)
    ap.add_argument("--step-between-clips", type=int, default=30)
    ap.add_argument("--windows-per-clip", type=int, default=4)
    ap.add_argument("--cuts-csv", default=None,
                    help="scene-cut CSV from detect_cuts.py. Drops the windows that "
                         "straddle a cut, exactly as the DoRA run does, so the two "
                         "runs still see the same frames. MUST match the C run.")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--max-side", type=int, default=0,
                    help="optionally downscale the long side; 0 keeps native size")
    args = ap.parse_args()

    ds = MammalNetClipDataset(
        args.clip_dir, num_frames=args.num_frames,
        step_between_clips=args.step_between_clips,
        windows_per_clip=args.windows_per_clip,
        transform=None, backend=args.backend, cuts_csv=args.cuts_csv)

    # Collapse the window index into one sorted frame list per clip, so each
    # clip is opened once and duplicate frames are written once.
    per_clip = {}
    for path, start in ds.index:
        idx = np.arange(start, start + ds.span, ds.step, dtype=int)[:args.num_frames]
        per_clip.setdefault(path, set()).update(int(i) for i in idx)

    dec = _Decoder(args.backend)
    os.makedirs(args.out_dir, exist_ok=True)
    rows, n_written, n_failed = [], 0, 0

    for n_clip, (path, frames) in enumerate(sorted(per_clip.items()), 1):
        species = os.path.basename(os.path.dirname(path))
        clip_id = os.path.splitext(os.path.basename(path))[0]
        dest_dir = os.path.join(args.out_dir, species)
        os.makedirs(dest_dir, exist_ok=True)
        wanted = sorted(frames)
        todo = [(i, os.path.join(dest_dir, f"{clip_id}_f{i:06d}.jpg")) for i in wanted]
        todo = [(i, d) for i, d in todo if not os.path.exists(d)]
        if todo:
            try:
                arr = dec.get_frames(path, [i for i, _ in todo])
            except Exception as e:
                print(f"  FAILED {clip_id}: {type(e).__name__}: {e}", flush=True)
                n_failed += 1
                continue
            for (i, dest), frame in zip(todo, arr):
                im = Image.fromarray(frame)
                if args.max_side and max(im.size) > args.max_side:
                    s = args.max_side / max(im.size)
                    im = im.resize((round(im.width * s), round(im.height * s)),
                                   Image.BICUBIC)
                im.save(dest, quality=args.jpeg_quality)
                n_written += 1
        for i in wanted:
            rows.append(dict(species=species, clip_id=clip_id, frame_index=i,
                             file=os.path.relpath(
                                 os.path.join(dest_dir, f"{clip_id}_f{i:06d}.jpg"),
                                 args.out_dir).replace("\\", "/")))
        if n_clip % 50 == 0:
            print(f"  [{n_clip}/{len(per_clip)}] {n_written} frames written", flush=True)

    man = os.path.join(args.out_dir, "_frames_manifest.csv")
    with open(man, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["species", "clip_id", "frame_index", "file"])
        w.writeheader(); w.writerows(rows)

    per_species = {}
    for r in rows:
        per_species[r["species"]] = per_species.get(r["species"], 0) + 1
    print(f"\nclips={len(per_clip)} failed={n_failed} "
          f"frames_total={len(rows)} newly_written={n_written}")
    for s in sorted(per_species):
        print(f"  {s:10s} {per_species[s]:6d}")
    print(f"wrote {man}")
    print("\nNOTE for the report: these are exactly the frames the DoRA run reads, "
          f"at num_frames={args.num_frames}, step={args.step_between_clips}, "
          f"windows_per_clip={args.windows_per_clip}, "
          f"cuts_csv={args.cuts_csv or 'none'}.")


if __name__ == "__main__":
    main()
