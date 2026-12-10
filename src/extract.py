"""Step 4: extract one L2-normalized feature vector per image with a frozen extractor.

Rows follow runs/<run>/images.csv, so row i is the same image for every extractor.
Every torch extractor gets the same input: plain resize to 224x224 (no centre crop,
which would cut animals at the edges of wide camera-trap frames) and ImageNet
mean/std, except CLIP-style models, which get their own mean/std.

With --crop, each image is first cut to its animal (largest CCT box plus a 15% margin
on each side) and the features are saved as extractor "<ID>_crop".

    python src/extract.py --ext A
    python src/extract.py --ext A --crop
    python src/extract.py --ext B --ckpt checkpoints/dora_venice_100ep.pth

Pretrained weights download on first use. To use a saved copy instead (e.g. from Google Drive),
put the files in checkpoints/: the torch.hub .pth files of HUB_FILES, and open_clip models as
folders named in OPEN_CLIP_DIRS (open_clip_config.json + weights). weights.sha256 lists them.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torchvision.models as tvm
from PIL import Image
from skimage.feature import hog
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from common import CHECKPOINTS, CROP, CROP_MARGIN, EXTRACTORS, IMAGES, ext_name, feat_path, l2n, load_index

VIT_FROM_CHECKPOINT = {"B", "B300", "C", "D"}
OPEN_CLIP = {  # ID: (architecture, pretrained tag or hf-hub name)
    "CLIP": ("ViT-B-16-quickgelu", "openai"),
    "BIO": ("hf-hub:imageomics/bioclip", None),
    "BIO2": ("hf-hub:imageomics/bioclip-2", None),
}
IMAGENET_NORM = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))

# Saved weights in checkpoints/ that replace a download: torch.hub file names, open_clip folders.
HUB_FILES = {"R2": "dino_resnet50_pretrain.pth", "A": "dino_deitsmall16_pretrain.pth",
             "V2S": "dinov2_vits14_pretrain.pth", "V2B": "dinov2_vitb14_pretrain.pth"}
OPEN_CLIP_DIRS = {"BIO": "bioclip", "BIO2": "bioclip-2"}


def use_saved_hub_weights(ext):
    """If checkpoints/ holds this model's torch.hub file, link it into the hub cache so it isn't downloaded."""
    saved = CHECKPOINTS / HUB_FILES.get(ext, "-")
    if not saved.is_file():
        return
    cache = Path(torch.hub.get_dir()) / "checkpoints" / saved.name
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.symlink_to(saved.resolve())
    print(f"weights: {saved}" if cache.samefile(saved) else f"weights: {cache} (already cached)")


def open_clip_source(ext):
    """(architecture, pretrained tag), using a saved folder in checkpoints/ when there is one."""
    saved = CHECKPOINTS / OPEN_CLIP_DIRS.get(ext, "-")
    if (saved / "open_clip_config.json").is_file():
        print(f"weights: {saved}")
        return f"local-dir:{saved}", None
    return OPEN_CLIP[ext]


def torch_tf(norm=IMAGENET_NORM):
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(*norm)])



class ClipImage(torch.nn.Module):
    """The image tower of an open_clip model; outputs the projected image embedding."""

    def __init__(self, arch, tag):
        super().__init__()
        import open_clip
        clip, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=tag)
        self.clip = clip
        # Keep the plain 224x224 resize; take only the model's own mean/std.
        norm = next(t for t in preprocess.transforms if isinstance(t, transforms.Normalize))
        self.input_norm = (tuple(norm.mean), tuple(norm.std))

    def forward(self, x):
        return self.clip.encode_image(x)


def hog_tf(im):
    g = np.asarray(im.convert("L").resize((128, 128)), dtype=np.float32) / 255
    f = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    return torch.from_numpy(f.astype(np.float32))


def crop_to_box(im, box, margin=CROP_MARGIN):
    """Cut out a box given as (x, y, w, h) image fractions, grown by `margin` on each side."""
    x, y, w, h = box
    W, H = im.size
    return im.crop((max(0, (x - margin * w) * W), max(0, (y - margin * h) * H),
                    min(W, (x + w + margin * w) * W), min(H, (y + h + margin * h) * H)))


class Images(Dataset):
    """Images by path; with `boxes`, each image is cut to its box (NaN box = whole image)."""

    def __init__(self, paths, tf, boxes=None):
        self.paths, self.tf, self.boxes = [str(p) for p in paths], tf, boxes

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i])
        box = None if self.boxes is None or np.isnan(self.boxes[i]).any() else self.boxes[i]
        # Decode the 2048px JPEG at reduced scale; crops keep more pixels since animals can be small.
        im.draft("RGB", (448, 448) if box is None else (1024, 1024))
        im = im.convert("RGB")
        return self.tf(im if box is None else crop_to_box(im, box))


def load_vit_checkpoint(model, path):
    """Load a DINO/DoRA-style checkpoint into a ViT-S/16, failing loudly on key mismatch."""
    torch.serialization.add_safe_globals([argparse.Namespace])  # DINO-style checkpoints store their args
    sd = torch.load(path, map_location="cpu", weights_only=True)
    for key in ("teacher", "state_dict", "model", "student"):
        if isinstance(sd, dict) and key in sd:
            print(f"using checkpoint key '{key}'")
            sd = sd[key]
            break
    sd = {k.removeprefix("module.").removeprefix("backbone."): v for k, v in sd.items()}
    sd = {k: v for k, v in sd.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"{len(missing)} weights missing from checkpoint, e.g. {missing[:5]}")
    if unexpected:
        print(f"ignored {len(unexpected)} extra keys, e.g. {unexpected[:5]}")


def build_model(ext, ckpt):
    hub = "facebookresearch/dino:main"
    use_saved_hub_weights(ext)
    if ext == "R1":
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2)
        m.fc = torch.nn.Identity()  # 2048-d pooled feature, not class scores
    elif ext == "R2":
        m = torch.hub.load(hub, "dino_resnet50", trust_repo=True)
    elif ext == "A":
        m = torch.hub.load(hub, "dino_vits16", trust_repo=True)
    elif ext in VIT_FROM_CHECKPOINT:
        if not ckpt:
            raise SystemExit(f"--ckpt is required for {ext}")
        m = torch.hub.load(hub, "dino_vits16", pretrained=False, trust_repo=True)
        load_vit_checkpoint(m, ckpt)
    elif ext in ("V2S", "V2B"):
        name = {"V2S": "dinov2_vits14", "V2B": "dinov2_vitb14"}[ext]
        m = torch.hub.load("facebookresearch/dinov2", name, trust_repo=True)
    elif ext in OPEN_CLIP:
        m = ClipImage(*open_clip_source(ext))
    else:
        raise SystemExit(f"unknown extractor {ext}")
    return m.eval()


def load_extractor(ext, ckpt=None):
    """Returns (model, device). The model is None for HOG, which needs no network."""
    if ext == "H":
        return None, "cpu"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return build_model(ext, ckpt).to(device), device


@torch.inference_mode()
def extract_paths(paths, model, device, batch=32, workers=4, desc="extract", boxes=None):
    """L2-normalized features for a list of image paths, in the same order (cut to `boxes` if given)."""
    is_hog = model is None
    tf = hog_tf if is_hog else torch_tf(getattr(model, "input_norm", IMAGENET_NORM))
    loader = DataLoader(Images(paths, tf, boxes), batch_size=batch, num_workers=workers,
                        pin_memory=device == "cuda")
    feats = []
    for x in tqdm(loader, desc=desc):
        feats.append(x.numpy() if is_hog else model(x.to(device, non_blocking=True)).float().cpu().numpy())
    return l2n(np.concatenate(feats)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--ext", required=True, choices=list(EXTRACTORS))
    ap.add_argument("--ckpt", help="checkpoint path for B, B300, C, D")
    ap.add_argument("--crop", action="store_true", help="cut each image to its animal box first")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    index = load_index(args.run)
    ext = args.ext + (CROP if args.crop else "")
    boxes = None
    if args.crop:
        from cct import boxes_for
        boxes = boxes_for(index.file_name)
        if np.isnan(boxes).any():
            raise SystemExit(f"{np.isnan(boxes).any(1).sum()} images in images.csv have no CCT box")
    model, device = load_extractor(args.ext, args.ckpt)
    feats = extract_paths([IMAGES / f for f in index.file_name], model, device,
                          args.batch, args.workers, desc=f"extract {ext}", boxes=boxes)

    out = feat_path(args.run, ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feats=feats, image_ids=index.image_id.to_numpy(dtype=str), ckpt=str(args.ckpt or ""))
    print(f"{ext_name(ext)}: {feats.shape} -> {out}")

if __name__ == "__main__":
    main()
