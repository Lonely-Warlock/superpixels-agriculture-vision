"""
demo/clf_model.py — classificador de superpixels na interface.

Avalia as árvores exportadas por experiments/clf_export.py com NumPy puro
(sem scikit-learn), calcula os atributos de cada superpixel com o mesmo código
do experimento e devolve, por classe, quais superpixels o modelo marca como
anômalos.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

MODELS_DIR = Path(__file__).parent / "models"


def predict_raw(P: dict, X: np.ndarray) -> np.ndarray:
    """Soma das folhas de todas as árvores + baseline (escala logit)."""
    X = np.asarray(X, np.float32)
    n = len(X)
    raw = np.full(n, P["base"][0], np.float64)
    rows = np.arange(n)
    for t in range(len(P["offs"]) - 1):
        o = P["offs"][t]
        node = np.zeros(n, np.int64)
        active = ~P["leaf"][o + node]
        while active.any():
            idx = o + node[active]
            go_left = X[rows[active], P["feat"][idx]] <= P["thr"][idx]
            node[active] = np.where(go_left, P["left"][idx], P["right"][idx])
            active = ~P["leaf"][o + node]
        raw += P["value"][o + node]
    return raw


def available_methods() -> list[str]:
    return sorted(p.stem for p in MODELS_DIR.glob("*.npz"))


def load(method: str) -> dict:
    z = np.load(MODELS_DIR / f"{method}.npz")
    out: dict = {}
    for k in z.files:
        cls, part = k.split("__", 1)
        out.setdefault(cls, {})[part] = z[k]
    return out


def classify(method: str, image: np.ndarray, seg: np.ndarray, valid: np.ndarray,
             labels: np.ndarray | None = None):
    """
    Devolve (pred, prob, kept): pred[c] e prob[c] por superpixel mantido
    (com pixels válidos); kept = ids dos superpixels na ordem dos atributos.
    `labels` (C×H×W) só é usado para as contagens do gabarito (oráculo).
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.clf_features import channels, sp_features, N_CLS

    seg = seg.astype(np.int64)
    if labels is None:
        labels = np.zeros((N_CLS,) + seg.shape, bool)
    F, vc, gtc, _ = sp_features(channels(image), seg, valid, labels)
    n = int(seg.max()) + 1
    kept = np.nonzero(np.bincount(seg[valid], minlength=n) > 0)[0]
    models = load(method)
    pred, prob = {}, {}
    for cls, P in models.items():
        p = 1 / (1 + np.exp(-predict_raw(P, F)))
        prob[cls] = p
        pred[cls] = p >= float(P["threshold"][0])
    return pred, prob, kept, vc, gtc
