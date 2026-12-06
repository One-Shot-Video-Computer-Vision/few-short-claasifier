#!/usr/bin/env python3
"""Download one split of the locked test set from LILA.

The manifests in outputs/testset/ are in git; the images are not, being 2 GB.
So anything that reads images -- knn_sanity.py, run_eval.py, attention_maps.py
-- needs this first on a fresh machine such as a Colab VM.

Layout written is the one knn_sanity.load_manifest expects:
    <out-dir>/<split>/<species>/<file_name with "/" replaced by "_">

knn_sanity silently skips rows whose image is missing, so a partial download
quietly shrinks the evaluation instead of failing. This reports what it got and
exits non-zero if anything failed, and --require makes a short count fatal.
"""
import argparse
import csv
import os
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

UA = "cv-dora-testset-fetch"


def rows_for(manifest, split):
    with open(manifest, encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["split"] == split]


def dest_of(out_dir, r):
    return os.path.join(out_dir, r["split"], r["species"],
                        r["file_name"].replace("/", "_"))


def fetch(r, out_dir, timeout):
    """Return (status, dest): status is 'have', 'got' or an error string."""
    dest = dest_of(out_dir, r)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "have", dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(r["url"], headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=timeout) as resp, \
                open(tmp, "wb") as out:
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                out.write(chunk)
        if os.path.getsize(tmp) == 0:
            raise OSError("empty response")
        os.replace(tmp, dest)
        return "got", dest
    except (urllib.error.URLError, urllib.error.HTTPError, OSError,
            TimeoutError) as exc:
        if os.path.exists(tmp):
            os.remove(tmp)
        return f"{type(exc).__name__}: {exc}", dest


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="outputs/testset/testset_manifest.csv")
    ap.add_argument("--out-dir", default="data/cct_images")
    ap.add_argument("--split", default="validation",
                    help="validation (for checkpoint choice), query, or reference")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--limit", type=int, default=0, help="0 = all; for a quick trial run")
    ap.add_argument("--require", action="store_true",
                    help="exit non-zero unless every image is present at the end")
    args = ap.parse_args()

    rows = rows_for(args.manifest, args.split)
    if not rows:
        sys.exit(f"no rows with split={args.split!r} in {args.manifest}")
    if args.limit:
        rows = rows[:args.limit]
    print(f"{args.split}: {len(rows)} images -> {args.out_dir}")

    have = got = 0
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch, r, args.out_dir, args.timeout) for r in rows]
        for n, fut in enumerate(futures, 1):
            status, dest = fut.result()
            if status == "have":
                have += 1
            elif status == "got":
                got += 1
            else:
                errors.append((os.path.basename(dest), status))
            if n % 200 == 0 or n == len(rows):
                print(f"  [{n}/{len(rows)}] {got} downloaded, {have} already there,"
                      f" {len(errors)} failed", flush=True)

    print(f"\n{got} downloaded, {have} already present, {len(errors)} failed")
    for name, why in errors[:10]:
        print(f"  !! {name}: {why}")
    if len(errors) > 10:
        print(f"  ... and {len(errors) - 10} more")

    present = have + got
    if args.require and present != len(rows):
        sys.exit(f"only {present}/{len(rows)} images present; knn_sanity would "
                 f"silently evaluate on the subset")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
