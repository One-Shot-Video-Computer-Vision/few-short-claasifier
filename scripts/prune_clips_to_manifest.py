#!/usr/bin/env python
"""Move clips that are not in a manifest out of the training clip directory.

Why this exists. Both `main.py --data_path` and `extract_frames.py --clip-dir`
scan a directory; neither consults the manifest. So a clip left over from an
earlier, differently-filtered manifest would be trained on by model C and would
contribute frames to model A', even though it is not part of the chosen clip
set. That silently breaks two project rules at once: the recorded clip set would
not be the one trained on, and C and A' would stop matching.

Files are MOVED, never deleted, so a wrong manifest costs nothing to undo.

  python scripts/prune_clips_to_manifest.py --manifest outputs/mammalnet_cap250.csv \
      --clip-dir data/clips --attic data/clips_unused
"""
import argparse
import csv
import os
import shutil


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--clip-dir", required=True)
    ap.add_argument("--attic", required=True,
                    help="where clips not in the manifest are moved to")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as fh:
        wanted = {r["clip_id"] for r in csv.DictReader(fh)}
    print(f"manifest lists {len(wanted)} clips")

    moved = kept = 0
    for root, _dirs, files in os.walk(args.clip_dir):
        # Skip the attic itself, in case it sits under the clip dir.
        if os.path.abspath(root).startswith(os.path.abspath(args.attic)):
            continue
        for name in files:
            if not name.lower().endswith((".mp4", ".mkv", ".webm")):
                continue
            clip_id = os.path.splitext(name)[0]
            if clip_id in wanted:
                kept += 1
                continue
            src = os.path.join(root, name)
            species = os.path.basename(root)
            dst_dir = os.path.join(args.attic, species)
            if not args.dry_run:
                os.makedirs(dst_dir, exist_ok=True)
                shutil.move(src, os.path.join(dst_dir, name))
            moved += 1

    verb = "would move" if args.dry_run else "moved"
    print(f"{kept} clips kept in {args.clip_dir}")
    print(f"{verb} {moved} clips not in the manifest -> {args.attic}")


if __name__ == "__main__":
    main()
