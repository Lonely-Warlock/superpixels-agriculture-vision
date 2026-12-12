"""
experiments/clf_train.py — classificação de superpixels e avaliação.

Para cada método de superpixel:
  1. Rótulo de treino de cada superpixel = classes com cobertura >= tau.
  2. Um classificador binário por anomalia (HistGradientBoosting), com os
     mesmos atributos e hiperparâmetros para todos os métodos. Peso de cada
     superpixel = nº de pixels válidos, rebalanceado por classe.
  3. Limiar de decisão por classe escolhido num conjunto de ajuste
     (20 % dos talhões de treino, separados por talhão) para maximizar o IoU.
  4. Avaliação no val (talhões disjuntos do treino): IoU em pixels de cada
     classe, somando interseção e união em todos os tiles (métrica padrão do
     Agriculture-Vision). Comparado com o oráculo (rótulo do gabarito com
     cobertura >= tau) nos mesmos tiles.

Uso:
    python -m experiments.clf_train --feats FEATS_DIR --out OUT_DIR
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import CLASSES  # noqa: E402
from experiments.clf_features import FEATURE_NAMES  # noqa: E402

N_CLS = len(CLASSES)
TAU = 0.5
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def load_split(feats: Path, split: str) -> dict:
    """{method: dict(X, vc, gt, bg, tile)} juntando todos os blocos/grupos."""
    acc: dict = {}
    for f in sorted((feats / split).glob("*/shard_*[0-9].npz")):
        z = np.load(f)
        tids = z["tile_ids"]
        for key in z.files:
            if not key.endswith("__X"):
                continue
            m = key[:-3]
            d = acc.setdefault(m, {k: [] for k in ("X", "vc", "gt", "bg", "tile", "time")})
            d["X"].append(z[f"{m}__X"].astype(np.float32))
            d["vc"].append(z[f"{m}__vc"])
            d["gt"].append(z[f"{m}__gt"])
            d["bg"].append(z[f"{m}__bg"])
            d["tile"].append(tids[z[f"{m}__tile"]])
            d["time"].append(z[f"{m}__time"])
    return {m: {k: np.concatenate(v) for k, v in d.items()} for m, d in acc.items()}


def restrict(d: dict, tiles: set) -> dict:
    keep = np.isin(d["tile"], list(tiles))
    return {k: (v[keep] if k != "time" else v) for k, v in d.items()}


def iou_counts(pred: np.ndarray, d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Interseção e união em pixels por classe; pred: n_sp × N_CLS bool."""
    vc, gt = d["vc"][:, None].astype(np.int64), d["gt"].astype(np.int64)
    tp = (gt * pred).sum(0)
    fp = ((vc - gt) * pred).sum(0)
    fn = gt.sum(0) - tp
    return tp, tp + fp + fn


def oracle(d: dict) -> np.ndarray:
    return d["gt"] / np.maximum(d["vc"], 1)[:, None] >= TAU


def fit_one(X, y, w):
    pos = w[y].sum()
    neg = w[~y].sum()
    if pos == 0:
        return None
    sw = np.where(y, w * (neg / pos), w)
    sw = sw / sw.mean()
    clf = HistGradientBoostingClassifier(
        max_iter=250, learning_rate=0.1, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=15, random_state=0)
    clf.fit(X, y, sample_weight=sw)
    return clf


def best_threshold(p, d, c):
    vc, gt = d["vc"].astype(np.int64), d["gt"][:, c].astype(np.int64)
    best, best_t = -1.0, 0.5
    for t in THRESHOLDS:
        pr = p >= t
        tp = gt[pr].sum()
        fp = (vc - gt)[pr].sum()
        fn = gt.sum() - tp
        iou = tp / max(tp + fp + fn, 1)
        if iou > best:
            best, best_t = iou, float(t)
    return best_t


def run(args):
    feats, out = Path(args.feats), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_all, va_all = load_split(feats, "train"), load_split(feats, "val")
    methods = [m for m in args.methods if m in tr_all and m in va_all] if args.methods \
        else sorted(set(tr_all) & set(va_all))
    # mesmos tiles para todos os métodos
    tr_tiles = set.intersection(*[set(tr_all[m]["tile"]) for m in methods])
    va_tiles = set.intersection(*[set(va_all[m]["tile"]) for m in methods])
    fields = sorted({t.split("_")[0] for t in tr_tiles})
    rng = np.random.default_rng(42)
    tune_fields = set(rng.choice(fields, size=max(1, len(fields) // 5), replace=False))
    fit_tiles = {t for t in tr_tiles if t.split("_")[0] not in tune_fields}
    tune_tiles = tr_tiles - fit_tiles
    print(f"métodos: {methods}\ntreino {len(fit_tiles)} tiles + ajuste {len(tune_tiles)}"
          f" | val {len(va_tiles)} tiles", flush=True)

    probs = out / "probs"
    probs.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    data = {}
    for m in methods:
        fit = restrict(tr_all[m], fit_tiles)
        tun = restrict(tr_all[m], tune_tiles)
        va = restrict(va_all[m], va_tiles)
        data[m] = (fit, tun, va)
        if args.stage != "fit":
            continue
        y_fit = oracle(fit)
        for c, name in enumerate(CLASSES):
            f = probs / f"{m}__{name}.npz"
            if f.exists():
                continue
            if args.budget and time.perf_counter() - t_start > args.budget:
                print("PARCIAL (orçamento)", flush=True)
                return
            t0 = time.perf_counter()
            clf = fit_one(fit["X"], y_fit[:, c], fit["vc"].astype(np.float64))
            if clf is None:
                pt, pv, nit = np.zeros(len(tun["vc"])), np.zeros(len(va["vc"])), 0
            else:
                pt = clf.predict_proba(tun["X"])[:, 1]
                pv = clf.predict_proba(va["X"])[:, 1]
                nit = clf.n_iter_
            np.savez_compressed(f, p_tune=pt.astype(np.float32), p_val=pv.astype(np.float32),
                                chk=np.array([len(tun["vc"]), len(va["vc"]), int(va["vc"].sum())]),
                                n_iter=nit)
            print(f"{m} {name} {time.perf_counter() - t0:.0f}s it={nit}", flush=True)
    if args.stage == "fit":
        print("FIT COMPLETO")
        return

    rows, cls_rows = [], []
    for m in methods:
        fit, tun, va = data[m]
        pred = np.zeros((len(va["vc"]), N_CLS), bool)
        thr = {}
        for c, name in enumerate(CLASSES):
            z = np.load(probs / f"{m}__{name}.npz")
            assert list(z["chk"]) == [len(tun["vc"]), len(va["vc"]), int(va["vc"].sum())], m
            if not oracle(fit)[:, c].any():
                thr[name] = None
                continue
            thr[name] = best_threshold(z["p_tune"], tun, c)
            pred[:, c] = z["p_val"] >= thr[name]
        inter, union = iou_counts(pred, va)
        o_inter, o_union = iou_counts(oracle(va), va)
        iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan)
        o_iou = np.where(o_union > 0, o_inter / np.maximum(o_union, 1), np.nan)
        # superpixel: F1 ponderado por área (pixels) contra o rótulo do oráculo
        y_va = oracle(va)
        w = va["vc"][:, None].astype(np.float64)
        tp = (w * (pred & y_va)).sum(0)
        f1 = 2 * tp / np.maximum((w * pred).sum(0) + (w * y_va).sum(0), 1)
        rows.append({
            "method": m,
            "mIoU_a_clf": float(np.nanmean(iou)),
            "mIoU_a_oracle": float(np.nanmean(o_iou)),
            "gap": float(np.nanmean(o_iou) - np.nanmean(iou)),
            "retencao": float(np.nanmean(iou) / np.nanmean(o_iou)),
            "F1_sp": float(np.mean(f1)),
            "sp_por_tile": float(len(va["vc"]) / len(va_tiles)),
            "seg_s_por_tile": float(np.mean(va_all[m]["time"])),
            "n_train_sp": int(len(fit["vc"])),
        })
        for c, name in enumerate(CLASSES):
            cls_rows.append({"method": m, "classe": name, "IoU_clf": iou[c],
                             "IoU_oracle": o_iou[c], "limiar": thr[name],
                             "pix_val": int(va["gt"][:, c].sum())})
        print(f"{m:13s} clf {rows[-1]['mIoU_a_clf']:.3f}  oráculo "
              f"{rows[-1]['mIoU_a_oracle']:.3f}",
              flush=True)
        np.save(out / f"pred_{m}.npy", pred)

    res = pd.DataFrame(rows).sort_values("mIoU_a_clf", ascending=False)
    res.insert(0, "pos_clf", range(1, len(res) + 1))
    res["pos_oracle"] = res["mIoU_a_oracle"].rank(ascending=False, method="min").astype(int)
    res.to_csv(out / "resultados_classificador.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(out / "iou_por_classe.csv", index=False)
    json.dump({"metodos": methods, "tiles_fit": len(fit_tiles), "tiles_ajuste": len(tune_tiles),
               "tiles_val": len(va_tiles), "tau": TAU, "atributos": FEATURE_NAMES},
              open(out / "config_run.json", "w"), indent=1, ensure_ascii=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--feats", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="*")
    p.add_argument("--stage", choices=["fit", "report"], default="fit")
    p.add_argument("--budget", type=float, default=0)
    run(p.parse_args())
