"""Step 4: extract one L2-normalized feature vector per image with a frozen extractor.

Rows follow runs/<run>/images.csv, so row i is the same image for every extractor.
Every torch extractor gets the same input: plain resize to 224x224 (no centre crop,
which would cut animals at the edges of wide camera-trap frames) and ImageNet
mean/std.

    python src/extract.py --ext A
    python src/extract.py --ext B --ckpt checkpoints/dora_venice_100ep.pth
"""
import argparse

import numpy as np
import torch
import torchvision.models as tvm
from PIL import Image
from skimage.feature import hog
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from common import EXTRACTORS, IMAGES, feat_path, l2n, load_index

VIT_FROM_CHECKPOINT = {"B", "B300", "C", "D"}

TORCH_TF = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def hog_tf(im):
    g = np.asarray(im.convert("L").resize((128, 128)), dtype=np.float32) / 255
    f = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2))
    return torch.from_numpy(f.astype(np.float32))


class Images(Dataset):
    def __init__(self, paths, tf):
        self.paths, self.tf = [str(p) for p in paths], tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = Image.open(self.paths[i])
        im.draft("RGB", (448, 448))  # decode the 2048px JPEG at reduced scale
        return self.tf(im.convert("RGB"))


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
    else:
        raise SystemExit(f"unknown extractor {ext}")
    return m.eval()


def load_extractor(ext, ckpt=None):
    """Returns (model, device). The model is None for HOG, which needs no network."""
    if ext == "H":
        return None, "cpu"
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    return build_model(ext, ckpt).to(device), device


@torch.inference_mode()
def extract_paths(paths, model, device, batch=32, workers=4, desc="extract"):
    """L2-normalized features for a list of image paths, in the same order."""
    is_hog = model is None
    loader = DataLoader(Images(paths, hog_tf if is_hog else TORCH_TF), batch_size=batch, num_workers=workers)
    feats = []
    for x in tqdm(loader, desc=desc):
        feats.append(x.numpy() if is_hog else model(x.to(device)).float().cpu().numpy())
    return l2n(np.concatenate(feats)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="main")
    ap.add_argument("--ext", required=True, choices=list(EXTRACTORS))
    ap.add_argument("--ckpt", help="checkpoint path for B, B300, C, D")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    index = load_index(args.run)
    model, device = load_extractor(args.ext, args.ckpt)
    feats = extract_paths([IMAGES / f for f in index.file_name], model, device,
                          args.batch, args.workers, desc=f"extract {args.ext}")

    out = feat_path(args.run, args.ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, feats=feats, image_ids=index.image_id.to_numpy(dtype=str), ckpt=str(args.ckpt or ""))
    print(f"{EXTRACTORS[args.ext]}: {feats.shape} -> {out}")


if __name__ == "__main__":
    main()
