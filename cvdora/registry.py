"""Model registry. Deliberately free of torch, so download scripts can use it.

Checkpoint ids and epoch counts were read off the DoRA_ICLR24 README
(github.com/shashankvkt/DoRA_ICLR24). All releases are ViT-S/16, backbone-only
(no optimizer state, no projection head).
"""
MODELS = {
    "A_dino_imagenet": dict(
        arch="vit_small", patch_size=16,
        url="https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/"
            "dino_deitsmall16_pretrain.pth",
        note="DINO ViT-S/16 trained on ImageNet. Reference row (A)."),
    "B_dora_venice_300ep": dict(
        arch="vit_small", patch_size=16,
        gdrive="1wo90aVHcIBVvkkI3hDDf--Hz7aCNCqg2",
        note="DoRA ViT-S/16, WT-Venice, 300 epochs. MAIN BASELINE (B)."),
    "B_dora_venice_100ep": dict(
        arch="vit_small", patch_size=16,
        gdrive="1lkgfwyWWpzG0jKbn8h3zNhZJYxJOjqnN",
        note="DoRA ViT-S/16, WT-Venice, 100 epochs."),
    "B_dora_wtall_100ep": dict(
        arch="vit_small", patch_size=16,
        gdrive="1SaULsFamQxYpkXHKk1V4IkOeCun-phhX",
        note="DoRA ViT-S/16, WT-all, 100 epochs."),
    "A_dino_venice_100ep": dict(
        arch="vit_small", patch_size=16,
        gdrive="15YuTs6ulBa3yDuZdkF3azksRAdbOYahh",
        note="DINO ViT-S/16 on WT-Venice, 100 epochs. Same-data image-method "
             "control for B -- better matched than ImageNet DINO."),
}
EMBED_DIM = {"vit_tiny": 192, "vit_small": 384, "vit_base": 768}
