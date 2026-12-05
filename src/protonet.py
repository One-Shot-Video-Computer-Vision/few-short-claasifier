"""Prototype bank and predict(): the part that turns any feature extractor into an animal-name predictor.

A prototype is the mean of a class's L2-normalized support features, normalized
again (Prototypical Networks rule, on a frozen backbone as in SimpleShot).
Prediction is cosine similarity against every prototype.

Optional centering (SimpleShot "CL2N"): subtract the mean support feature before
normalizing. Pass the same `center` to build_prototypes() and predict().
"""
import numpy as np

from common import l2n


def build_prototypes(feats, labels, classes, center=None):
    """feats: (N, D) L2-normalized features; labels: (N,) class names. Returns (C, D)."""
    labels = np.asarray(labels)
    if center is not None:
        feats = l2n(feats - center)
    return l2n(np.stack([feats[labels == c].mean(0) for c in classes]))


def predict(feats, protos, classes, topk=5, center=None):
    """Returns (names, scores), each (N, topk), best match first."""
    if center is not None:
        feats = l2n(feats - center)
    scores = feats @ protos.T
    order = np.argsort(-scores, axis=1)[:, :topk]
    return np.asarray(classes)[order], np.take_along_axis(scores, order, axis=1)


def save_bank(path, protos, classes, center=None):
    np.savez(path, protos=protos, classes=np.asarray(classes),
             center=center if center is not None else np.zeros(0))


def load_bank(path):
    z = np.load(path)
    center = z["center"] if z["center"].size else None
    return z["protos"], list(z["classes"]), center
