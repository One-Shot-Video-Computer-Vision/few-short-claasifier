"""Multi-clip video dataset for DoRA fine-tuning (Task 1).

Why this exists
---------------
DoRA's upstream loader, `WT_dataset_1vid`, takes ONE long video file: it opens
`video_path` with decord and treats every frame index as a clip start. Our
fine-tuning data is ~400 separate MammalNet segments, so upstream cannot read it.

This class keeps the exact same output contract -- `transform(uint8 tensor
[T, H, W, C])` -- so DoRA's `DataAugmentationDINO` and training loop work
unchanged. It differs from upstream in three deliberate ways:

1. Windows never cross a clip boundary, because each clip is its own file.
   (Concatenating clips into one video would let a window straddle a cut, and
   the DoRA paper notes tracking fails across a cut.)
2. `windows_per_clip` fixes the epoch length. Upstream's `__len__` is
   `total_frames - num_frames*step`, i.e. ~one sample per frame: for 8 h of
   video that is ~860k samples per epoch, and a user on the DoRA tracker
   reported 2-3 DAYS per epoch. Here epoch size = n_clips * windows_per_clip.
3. A clip that fails to decode is skipped after a bounded number of retries.
   Upstream's `while True: try/except` retries a broken file forever.
"""
from __future__ import annotations

import json
import os
import random
from typing import Sequence

import numpy as np
import torch

VIDEO_EXT = (".mp4", ".mkv", ".webm", ".avi", ".mov")


# --------------------------------------------------------------------------- #
# decoding backends: decord on Linux/Colab, OpenCV as a local fallback
# --------------------------------------------------------------------------- #
class _Decoder:
    """Frame reader. Uses decord when available, else OpenCV."""

    def __init__(self, backend: str = "auto"):
        self.backend = backend
        if backend in ("auto", "decord"):
            try:
                import decord  # noqa: F401
                self.backend = "decord"
                return
            except ImportError:
                if backend == "decord":
                    raise
        import cv2  # noqa: F401
        self.backend = "cv2"

    def n_frames(self, path: str) -> int:
        if self.backend == "decord":
            import decord
            return len(decord.VideoReader(path, ctx=decord.cpu(0), num_threads=1))
        import cv2
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        return n

    def get_frames(self, path: str, indices: Sequence[int]) -> np.ndarray:
        """Return frames at `indices` as uint8 [T, H, W, C] RGB."""
        if self.backend == "decord":
            import decord
            vr = decord.VideoReader(path, ctx=decord.cpu(0), num_threads=1)
            out = vr.get_batch(list(indices)).asnumpy()
            del vr
            return out
        import cv2
        cap = cv2.VideoCapture(path)
        frames = []
        try:
            for i in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, fr = cap.read()
                if not ok:
                    raise RuntimeError(f"failed to read frame {i} of {path}")
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        return np.stack(frames)


# --------------------------------------------------------------------------- #
class MammalNetClipDataset(torch.utils.data.Dataset):
    """Windows of `num_frames` frames, `step_between_clips` apart, from many clips.

    Args:
        clip_dir: directory searched recursively for video files (the
            species subdirectories written by download_mammalnet_clips.py).
        num_frames: frames per sample (DoRA: 8).
        step_between_clips: stride in FRAMES, not seconds. At 30 fps, 30 means
            1 fps -- the sampling rate the DoRA paper describes. A window spans
            num_frames * step frames, so 8 x 30 = 240 frames = 8 s at 30 fps.
        windows_per_clip: evenly spaced window starts taken from each clip.
            Controls epoch length; see module docstring.
        transform: DoRA's DataAugmentationDINO, applied to a uint8 [T,H,W,C] tensor.
    """

    def __init__(self, clip_dir: str, num_frames: int = 8,
                 step_between_clips: int = 30, windows_per_clip: int = 4,
                 transform=None, cache: str | None = None, backend: str = "auto",
                 max_retries: int = 3, seed: int = 0, verbose: bool = True,
                 cuts_csv: str | None = None):
        self.num_frames = num_frames
        self.step = step_between_clips
        self.transform = transform
        self.max_retries = max_retries
        self.decoder = _Decoder(backend)
        self.span = num_frames * step_between_clips     # frames a window covers
        self._rng = random.Random(seed)

        # Filter by extension only. An earlier version also skipped names
        # starting with "_" to avoid the sidecar files, but YouTube ids may begin
        # with an underscore, so that silently dropped 5 of 429 real clips. The
        # extension test already excludes _frame_counts.json and _failures.csv.
        paths = sorted(
            os.path.join(r, f)
            for r, _, fs in os.walk(clip_dir) for f in fs
            if f.lower().endswith(VIDEO_EXT))
        if not paths:
            raise FileNotFoundError(f"no video files under {clip_dir}")

        cache = cache or os.path.join(clip_dir, "_frame_counts.json")
        counts = {}
        if os.path.exists(cache):
            try:
                counts = json.load(open(cache, encoding="utf-8"))
            except (ValueError, OSError):
                counts = {}

        # Optional: drop only the WINDOWS that straddle a scene cut, keeping the
        # rest of the clip. DoRA tracks objects across a window, and the paper
        # notes tracking fails across a cut. Measured on our clips: 13% of
        # windows contain a cut, concentrated in a few heavily edited clips;
        # dropping those windows removes the contamination at ~13% data cost,
        # which is cheaper than dropping whole clips (20% cost, 5% residual).
        cuts_by_clip: dict[str, list[int]] = {}
        if cuts_csv:
            import csv as _csv
            with open(cuts_csv, encoding='utf-8') as fh:
                for row in _csv.DictReader(fh):
                    frames = [int(x) for x in (row.get('cut_frames') or '').split(';') if x]
                    cuts_by_clip[row['clip']] = frames

        self.index: list[tuple[str, int]] = []
        self.n_windows_dropped = 0
        self.skipped: list[tuple[str, str]] = []
        fresh = False
        for p in paths:
            key = os.path.relpath(p, clip_dir).replace("\\", "/")
            if key not in counts:
                try:
                    counts[key] = int(self.decoder.n_frames(p))
                except Exception as e:                      # unreadable file
                    counts[key] = 0
                    self.skipped.append((key, f"{type(e).__name__}: {e}"))
                fresh = True
            n = counts[key]
            if n < self.span:
                if n > 0:
                    self.skipped.append((key, f"too short: {n} < {self.span} frames"))
                continue
            last_start = n - self.span
            if windows_per_clip == 1:
                starts = [last_start // 2]                  # middle window
            else:
                starts = np.linspace(0, last_start, windows_per_clip)
                starts = sorted({int(round(s)) for s in starts})
            cuts = cuts_by_clip.get(key)
            if cuts:
                kept = [s for s in starts
                        if not any(s < c < s + self.span for c in cuts)]
                self.n_windows_dropped += len(starts) - len(kept)
                starts = kept
            self.index.extend((p, s) for s in starts)

        if fresh:
            try:
                json.dump(counts, open(cache, "w", encoding="utf-8"))
            except OSError:
                pass

        self.clip_paths = sorted({p for p, _ in self.index})
        if verbose:
            print(f"MammalNetClipDataset: {len(self.clip_paths)} clips usable, "
                  f"{len(self.index)} windows ({windows_per_clip}/clip), "
                  f"{len(self.skipped)} clips skipped; window span = {self.span} "
                  f"frames ({num_frames}x{step_between_clips}), backend="
                  f"{self.decoder.backend}")
            if cuts_by_clip:
                print(f"  dropped {self.n_windows_dropped} windows that straddle "
                      f"a scene cut (from {len(cuts_by_clip)} clips in {cuts_csv})")
            for k, why in self.skipped[:5]:
                print(f"  skipped {k}: {why}")
            if len(self.skipped) > 5:
                print(f"  ... and {len(self.skipped)-5} more")

    def set_epoch(self, epoch: int):       # upstream API, kept for compatibility
        self.epoch = epoch

    def __len__(self):
        return len(self.index)

    def _load(self, i: int) -> np.ndarray:
        path, start = self.index[i]
        idx = np.arange(start, start + self.span, self.step, dtype=int)
        return self.decoder.get_frames(path, idx[: self.num_frames])

    def __getitem__(self, i: int):
        for attempt in range(self.max_retries):
            try:
                video = self._load(i)
                break
            except Exception as e:
                if attempt == self.max_retries - 1:
                    # Give up on this window and use another, rather than
                    # looping forever on a corrupt file as upstream does.
                    print(f"[clip_dataset] giving up on {self.index[i][0]}: {e}",
                          flush=True)
                    i = self._rng.randrange(len(self.index))
                    video = self._load(i)
        with torch.no_grad():
            video = torch.from_numpy(np.ascontiguousarray(video))
            if self.transform is not None:
                video = self.transform(video)
        return video
