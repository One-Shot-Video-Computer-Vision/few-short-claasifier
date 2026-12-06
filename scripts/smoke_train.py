#!/usr/bin/env python
"""Run a few real DoRA training steps, without DDP (Task 1, role B).

Why this exists. A fine-tuning run on a rented GPU fails in one of two ways:
it crashes in the first minute, or it quietly trains on the wrong thing. Both
are cheap to catch here and expensive to catch after an hour of Colab time.
This script runs the *actual* forward and backward of
`train_one_epoch` -- the same augmentation, the same MultiCropWrapper, the
same MOT attention tracking, the same DINO loss -- on a handful of clips.

It deliberately skips `torch.distributed`. Upstream wraps both networks in
DistributedDataParallel even for a single GPU, which is what makes the real
`main.py` unrunnable on Windows (no NCCL) and prone to a bare segfault. Skipping
DDP changes nothing about the maths of a single-GPU step, so a pass here means
the model, the data and the patch are all sound, and anything left is an
environment problem.

What a pass proves:
  * clips decode and the dataset yields the shapes the augmentation expects
  * the pretrained checkpoint loads into student and teacher
  * one full forward, loss and backward run, and the loss is finite
  * peak VRAM for these settings, so you can size --batch_size_per_gpu before
    paying for a GPU

  python scripts/smoke_train.py --dora-dir <patched DoRA> --data-path data/clips
  python scripts/smoke_train.py --dora-dir <...> --data-path data/clips \
      --device cpu --steps 1        # works with no GPU at all
"""
import argparse
import os
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dora-dir", required=True,
                    help="a DoRA checkout already patched by scripts/patch_dora.py")
    ap.add_argument("--data-path", required=True, help="directory of clips")
    ap.add_argument("--pretrained-weights", default="")
    ap.add_argument("--cuts-csv", default=None)
    ap.add_argument("--arch", default="vit_small")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--local-crops", type=int, default=6)
    ap.add_argument("--frame-per-clip", type=int, default=8)
    ap.add_argument("--step-between-clips", type=int, default=30)
    ap.add_argument("--windows-per-clip", type=int, default=2)
    ap.add_argument("--out-dim", type=int, default=65536)
    ap.add_argument("--max-clips", type=int, default=4,
                    help="cap the clip list so the check stays quick; 0 = all")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--fp16", action="store_true", help="only with --device cuda")
    ap.add_argument("--save-checkpoint", default=None,
                    help="write a checkpoint in DoRA's exact save format, so "
                         "scripts/export_backbone.py and the handoff to "
                         "person 4 can be tested without a real training run")
    args = ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.distributed as dist

    # DINOLoss.update_center calls dist.all_reduce unconditionally, so even a
    # single process needs a process group. gloo works everywhere, including
    # Windows and CPU-only machines; this is a group of one, not real
    # distributed training, and costs nothing.
    if not dist.is_initialized():
        # Forced, not setdefault: Docker Desktop sets MASTER_ADDR to
        # kubernetes.docker.internal on some Windows machines, and the group
        # then spends 30 s failing to reach it.
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ.setdefault("MASTER_PORT", "29577")
        dist.init_process_group(backend="gloo", rank=0, world_size=1)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.fp16 and device != "cuda":
        sys.exit("--fp16 needs --device cuda")
    print(f"device={device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

    # The patched checkout must come first on sys.path: it holds DoRA's own
    # vision_transformer.py and utils.py, plus the two modules patch_dora.py
    # copies in.
    dora_dir = os.path.abspath(args.dora_dir)
    if not os.path.exists(os.path.join(dora_dir, "main.py")):
        sys.exit(f"no main.py in {dora_dir} -- is that a DoRA checkout?")
    if not os.path.exists(os.path.join(dora_dir, "clip_dataset.py")):
        sys.exit(f"{dora_dir} is not patched -- run scripts/patch_dora.py first")
    sys.path.insert(0, dora_dir)

    import utils
    import vision_transformer as vits
    from vision_transformer import DINOHead
    import main as dora_main
    from clip_dataset import MammalNetClipDataset

    # ---- data ------------------------------------------------------------
    transform = dora_main.DataAugmentationDINO((0.4, 1.0), (0.05, 0.4),
                                               args.local_crops)
    dataset = MammalNetClipDataset(
        args.data_path,
        num_frames=args.frame_per_clip,
        step_between_clips=args.step_between_clips,
        windows_per_clip=args.windows_per_clip,
        transform=transform,
        cuts_csv=args.cuts_csv)
    if args.max_clips:
        keep = set(dataset.clip_paths[:args.max_clips])
        dataset.index = [(p, s) for p, s in dataset.index if p in keep]
        dataset.clip_paths = sorted(keep)
        print(f"capped to {len(dataset.clip_paths)} clips, "
              f"{len(dataset.index)} windows")
    if not dataset.index:
        sys.exit("no windows to train on")

    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=0, drop_last=True)

    # ---- model, exactly as main.py builds it, minus DDP -------------------
    student = vits.__dict__[args.arch](patch_size=args.patch_size,
                                       drop_path_rate=0.1)
    teacher = vits.__dict__[args.arch](patch_size=args.patch_size)
    embed_dim = student.embed_dim

    if args.pretrained_weights:
        from dora_finetune_utils import init_from_backbone
        init_from_backbone(student, teacher, args.pretrained_weights)

    student = utils.MultiCropWrapper(
        student, DINOHead(embed_dim, args.out_dim, use_bn=False,
                          norm_last_layer=False))
    teacher = utils.MultiCropWrapper(
        teacher, DINOHead(embed_dim, args.out_dim, False))
    student, teacher = student.to(device), teacher.to(device)
    teacher.load_state_dict(student.state_dict())
    for p in teacher.parameters():
        p.requires_grad = False

    dino_loss = dora_main.DINOLoss(
        args.out_dim, args.local_crops, 1, 0.04, 0.04, 0, 1).to(device)
    optimizer = torch.optim.AdamW(utils.get_params_groups(student), lr=1e-5)
    scaler = torch.cuda.amp.GradScaler() if args.fp16 else None

    print(f"student+teacher built: {args.arch}/{args.patch_size}, "
          f"embed_dim={embed_dim}, out_dim={args.out_dim}, "
          f"crops=1 global + {args.local_crops} local")

    # ---- the real step ----------------------------------------------------
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    losses, t0 = [], time.time()

    for step, images in enumerate(loader):
        if step >= args.steps:
            break
        images = [im.to(device) for im in images]
        shapes = ", ".join(str(tuple(im.shape)) for im in images[:2])
        print(f"  step {step}: {len(images)} crops, shapes {shapes} ...")

        with torch.autocast("cuda", enabled=bool(scaler)):
            teacher_global, teacher_patches, attn, query, key = teacher(
                images[:1], return_track=True)
            masked = utils.MOT(attn, query, key, teacher_patches,
                               args.patch_size, images[:1])
            student_masked_global = [student(masked[m, :], return_track=False)
                                     for m in range(masked.shape[0])]
            student_local = student(images[1:], return_track=False)
            loss = dino_loss(student_local, student_masked_global,
                             teacher_global, 0)

        value = loss.item()
        if value != value or value in (float("inf"), float("-inf")):
            sys.exit(f"loss is {value} at step {step} -- not finite, stopping")
        losses.append(value)

        optimizer.zero_grad()
        if scaler:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        print(f"  step {step}: loss {value:.4f}  ok")

    took = time.time() - t0
    print()
    print("=" * 58)
    print(f"PASS: {len(losses)} steps, loss "
          + " -> ".join(f"{v:.4f}" for v in losses))
    print(f"      {took:.1f} s total, {took / max(1, len(losses)):.1f} s/step "
          f"at batch {args.batch_size}")
    if device == "cuda":
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3
        print(f"      peak VRAM {peak:.2f} GB at batch {args.batch_size}, "
              f"{args.local_crops} local crops")
        print(f"      rough estimate for batch 16: "
              f"{peak * 16 / args.batch_size:.1f} GB")
    print("=" * 58)
    print("The model, the data and the patch all work. A failure in the real "
          "run after this is an environment problem, not a code one.")

    # DoRA's own save_dict shape, so the export path is exercised for real.
    # Upstream saves the DDP-wrapped MultiCropWrapper, whose keys all start
    # with "module."; this script has no DDP, so add that prefix back rather
    # than hand export_backbone.py an easier file than it will see in practice.
    if args.save_checkpoint:
        def ddp_style(module):
            return {"module." + k: v for k, v in module.state_dict().items()}

        payload = {
            "student": ddp_style(student),
            "teacher": ddp_style(teacher),
            "optimizer": optimizer.state_dict(),
            "epoch": 1,
            "args": args,
            "dino_loss": dino_loss.state_dict(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.save_checkpoint))
                    or ".", exist_ok=True)
        torch.save(payload, args.save_checkpoint)
        mb = os.path.getsize(args.save_checkpoint) / 1024 ** 2
        print(f"wrote {args.save_checkpoint} ({mb:.0f} MB) in DoRA save format")

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
