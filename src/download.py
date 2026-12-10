"""Step 2: download only the images listed in runs/<run>/images.csv. Skips files already on disk."""
import argparse
import concurrent.futures as cf
import shutil
import time
import urllib.request

from tqdm import tqdm

from common import IMAGE_URL, IMAGES, load_index


def fetch(file_name, retries=3):
    dst = IMAGES / file_name
    if dst.exists() and dst.stat().st_size > 0:
        return "skipped"
    tmp = dst.with_name(dst.name + ".part")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(IMAGE_URL.format(file_name), timeout=60) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f)
            tmp.rename(dst)
            return "downloaded"
        except OSError as e:
            if attempt == retries - 1:
                return f"failed: {e}"
            time.sleep(2 ** attempt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    IMAGES.mkdir(parents=True, exist_ok=True)
    files = load_index(args.run).file_name.tolist()
    results = {}
    with cf.ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, f): f for f in files}
        for fut in tqdm(cf.as_completed(futures), total=len(files), desc="download"):
            results[futures[fut]] = fut.result()

    failed = {f: r for f, r in results.items() if r.startswith("failed")}
    print({s: sum(r == s for r in results.values()) for s in ("downloaded", "skipped")}, f"failed: {len(failed)}")
    for f, r in list(failed.items())[:10]:
        print(" ", f, r)
    if failed:
        raise SystemExit(f"{len(failed)} images failed; run again to retry them")


if __name__ == "__main__":
    main()
