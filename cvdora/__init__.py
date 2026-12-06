"""Shared code for the one-shot wildlife recognition capstone.

The two contracts every task depends on (agree on these, do not change silently):

  load_backbone(spec)  -> a frozen ViT-S/16 in eval mode, for any of A, B, A', C
  extract_features(..) -> float32 array [N, 384], L2-normalised, row i <-> path i

The torch-dependent names are imported lazily, so torch-free utilities (the
checkpoint downloader, manifest builders) can use cvdora.registry on a machine
with no torch installed.
"""
from .registry import MODELS, EMBED_DIM   # noqa: F401  (torch-free)

_LAZY = {
    "load_backbone": "features", "extract_features": "features",
    "EVAL_TRANSFORM": "features",
    "prototypes_from": "oneshot", "predict": "oneshot",
    "evaluate_oneshot": "oneshot", "repeated_oneshot": "oneshot",
    "format_report": "oneshot", "SPECIES_GROUP": "oneshot",
}
__all__ = ["MODELS", "EMBED_DIM", *_LAZY]


def __getattr__(name):
    if name in _LAZY:
        import importlib
        mod = importlib.import_module(f".{_LAZY[name]}", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
