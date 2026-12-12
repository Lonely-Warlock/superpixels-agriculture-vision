"""
experiments/clf_export.py — exporta os classificadores para a interface.

Refaz o ajuste de cada (método, classe) exatamente como em clf_train.py
(mesmos tiles, mesmos hiperparâmetros, random_state = 0), escolhe o limiar no
conjunto de ajuste e salva as árvores em arrays NumPy (demo/models/<método>.npz).
O formato não depende da versão do scikit-learn: a interface avalia as árvores
com NumPy puro (demo/clf_model.py).

Uso: python -m experiments.clf_export --feats FEATS --out demo/models [--methods ...]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import CLASSES  # noqa: E402
from experiments.clf_train import best_threshold, fit_one, oracle  # noqa: E402


def pack_hgb(clf) -> dict:
    trees = [p[0] for p in clf._predictors]          # binário: 1 árvore por iteração
    feat, thr, left, right, leaf, value, offs = [], [], [], [], [], [], [0]
    for t in trees:
        n = t.nodes
        feat.append(n["feature_idx"].astype(np.int16))
        thr.append(n["num_threshold"].astype(np.float32))
        left.append(n["left"].astype(np.int32))
        right.append(n["right"].astype(np.int32))
        leaf.append(n["is_leaf"].astype(bool))
        value.append(n["value"].astype(np.float32))
        offs.append(offs[-1] + len(n))
    return {"feat": np.concatenate(feat), "thr": np.concatenate(thr),
            "left": np.concatenate(left), "right": np.concatenate(right),
            "leaf": np.concatenate(leaf), "value": np.concatenate(value),
            "offs": np.array(offs, np.int64),
            "base": np.array([float(np.ravel(clf._baseline_prediction)[0])])}


def run(a):
    sys.path.insert(0, str(ROOT / "demo"))
    from clf_model import predict_raw
    from experiments.clf_full import load_method, split_tiles, sub, METHODS
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    feats = Path(a.feats)
    methods = a.methods or METHODS
    # mesma divisão ajuste/treino de clf_full.py (um método por vez, para caber na memória)
    tr_tiles = sorted(set.intersection(*[set(load_method(feats, "train", m, False)["tile"])
                                         for m in METHODS]))
    fit_tiles, tune_tiles = split_tiles(tr_tiles)
    for m in methods:
        if (out / f"{m}.npz").exists():
            continue
        tr = load_method(feats, "train", m)
        fit = sub(tr, np.isin(tr["tile"], list(fit_tiles)))
        tun = sub(tr, np.isin(tr["tile"], list(tune_tiles)))
        del tr
        Xf, Xt = fit["X"].astype(np.float32), tun["X"].astype(np.float32)
        y = oracle(fit)
        pack = {}
        for c, name in enumerate(CLASSES):
            clf = fit_one(Xf, y[:, c], fit["vc"].astype(np.float64))
            if clf is None:
                continue
            pt = clf.predict_proba(Xt)[:, 1]
            t = best_threshold(pt, tun, c)
            P = pack_hgb(clf)
            mine = 1 / (1 + np.exp(-predict_raw(P, Xt[:2000])))
            assert np.allclose(mine, pt[:2000], atol=1e-4), (m, name)
            for k, v in P.items():
                pack[f"{name}__{k}"] = v
            pack[f"{name}__threshold"] = np.array([t])
        np.savez_compressed(out / f"{m}.npz", **pack)
        print(m, "ok", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--feats", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="*")
    run(p.parse_args())
