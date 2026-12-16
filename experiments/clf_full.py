"""
experiments/clf_full.py — classificação de superpixels em escala (val completo).

Igual a clf_train.py, mas carrega um método por vez (memória) e guarda, por
tile, as contagens de acerto do classificador e do oráculo para o bootstrap.

Etapas (resumíveis):
    python -m experiments.clf_full fit    --feats FEATS --out OUT
    python -m experiments.clf_full report --feats FEATS --out OUT [--metrics CSV]
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import CLASSES  # noqa: E402
from experiments.clf_train import best_threshold, fit_one, oracle  # noqa: E402

N_CLS = len(CLASSES)
METHODS = ["SLIC", "SNIC", "GRID", "Felzenszwalb", "Watershed", "Quickshift",
           "SEEDS", "DISF", "ISF", "RSS"]


def _shard_files(feats: Path, split: str, m: str) -> list:
    """Blocos que contêm o método m. Uma pasta dedicada (por exemplo
    feats/val/slico) substitui a extração conjunta (feats/val/all) para
    esse método; assim o SLICO entra no lugar do SLIC da v5 sem apagar nada."""
    has = []
    for d in sorted(p for p in (feats / split).iterdir() if p.is_dir()):
        fs = sorted(d.glob("shard_*[0-9].npz"))
        if fs and f"{m}__vc" in np.load(fs[0]).files:
            has.append((d.name, fs))
    if len(has) > 1:
        has = [h for h in has if h[0] != "all"]
    return [f for _, fs in has for f in fs]


def load_method(feats: Path, split: str, m: str, with_x: bool = True) -> dict:
    acc = {k: [] for k in ("X", "vc", "gt", "tile", "time")}
    for f in _shard_files(feats, split, m):
        z = np.load(f)
        if f"{m}__vc" not in z.files:
            continue
        tids = z["tile_ids"]
        if with_x:
            acc["X"].append(z[f"{m}__X"])                 # float16
        acc["vc"].append(z[f"{m}__vc"])
        acc["gt"].append(z[f"{m}__gt"])
        acc["tile"].append(tids[z[f"{m}__tile"]])
        acc["time"].append(z[f"{m}__time"])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in acc.items()}


def split_tiles(tiles: list[str]):
    fields = sorted({t.split("_")[0] for t in tiles})
    rng = np.random.default_rng(42)
    tune = set(rng.choice(fields, size=max(1, len(fields) // 5), replace=False))
    fit = {t for t in tiles if t.split("_")[0] not in tune}
    return fit, set(tiles) - fit


def sub(d: dict, mask: np.ndarray) -> dict:
    return {k: (v[mask] if k != "time" else v) for k, v in d.items()}


def per_tile_counts(pred, d, tile_index):
    ti = np.array([tile_index[t] for t in d["tile"]])
    vc, gt = d["vc"][:, None].astype(np.int64), d["gt"].astype(np.int64)
    out = np.zeros((3, len(tile_index), N_CLS), np.int64)
    for k, arr in enumerate((gt * pred, (vc - gt) * pred, gt * ~pred)):
        np.add.at(out[k], ti, arr)
    return out


def fit(a):
    feats, out = Path(a.feats), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr_tiles = sorted(set.intersection(*[set(load_method(feats, "train", m, False)["tile"])
                                         for m in METHODS]))
    va_tiles = sorted(set.intersection(*[set(load_method(feats, "val", m, False)["tile"])
                                         for m in METHODS]))
    fit_t, tune_t = split_tiles(tr_tiles)
    json.dump({"tiles_fit": len(fit_t), "tiles_ajuste": len(tune_t),
               "tiles_val": len(va_tiles), "talhoes_val": len({t.split('_')[0] for t in va_tiles}),
               "talhoes_treino": len({t.split('_')[0] for t in tr_tiles})},
              open(out / "config_run.json", "w"), indent=1)
    tidx = {t: i for i, t in enumerate(va_tiles)}
    print(f"treino {len(fit_t)} + ajuste {len(tune_t)} | val {len(va_tiles)}", flush=True)
    for m in METHODS:
        if (out / f"counts_{m}.npz").exists():
            continue
        t0 = time.perf_counter()
        tr = load_method(feats, "train", m)
        in_fit = np.isin(tr["tile"], list(fit_t))
        in_tune = np.isin(tr["tile"], list(tune_t))
        f_, u_ = sub(tr, in_fit), sub(tr, in_tune)
        del tr
        Xf = f_["X"].astype(np.float32)
        yf, wf = oracle(f_), f_["vc"].astype(np.float64)
        models, thr = {}, {}
        for c, name in enumerate(CLASSES):
            clf = fit_one(Xf, yf[:, c], wf)
            if clf is None:
                continue
            pt = clf.predict_proba(u_["X"].astype(np.float32))[:, 1]
            thr[name] = best_threshold(pt, u_, c)
            models[name] = clf
        del Xf, f_, u_
        gc.collect()
        va = load_method(feats, "val", m)
        va = sub(va, np.isin(va["tile"], va_tiles))
        pred = np.zeros((len(va["vc"]), N_CLS), bool)
        for c, name in enumerate(CLASSES):
            if name not in models:
                continue
            for s in range(0, len(va["vc"]), 500_000):
                X = va["X"][s:s + 500_000].astype(np.float32)
                pred[s:s + 500_000, c] = models[name].predict_proba(X)[:, 1] >= thr[name]
        cnt = per_tile_counts(pred, va, tidx)
        ocnt = per_tile_counts(oracle(va), va, tidx)
        np.savez_compressed(out / f"counts_{m}.npz", clf=cnt, oracle=ocnt,
                            n_sp=np.array([len(va["vc"])]),
                            seg_time=np.array([float(np.mean(va["time"]))]),
                            thr=np.array([thr.get(n, np.nan) for n in CLASSES]))
        del va, pred
        gc.collect()
        print(f"{m}: {time.perf_counter() - t0:.0f}s", flush=True)
    json.dump(va_tiles, open(out / "val_tiles.json", "w"))
    print("FIT COMPLETO", flush=True)


def miou_a(c, valid):
    tp, fp, fn = c
    return float(np.mean((tp / np.maximum(tp + fp + fn, 1))[valid]))


def report(a):
    from scipy.stats import spearmanr
    out = Path(a.out)
    tiles = json.load(open(out / "val_tiles.json"))
    fields = np.array([t.split("_")[0] for t in tiles])
    uf = np.unique(fields)
    f_idx = [np.where(fields == f)[0] for f in uf]
    C = {m: np.load(out / f"counts_{m}.npz") for m in METHODS}
    tot = C[METHODS[0]]["oracle"]
    valid = (tot[0] + tot[2]).sum(0) > 0
    rows, cls_rows = [], []
    for m in METHODS:
        c, o = C[m]["clf"].sum(1), C[m]["oracle"].sum(1)
        iou = c[0] / np.maximum(c.sum(0), 1)
        oiou = o[0] / np.maximum(o.sum(0), 1)
        rows.append({"method": m, "mIoU_a_clf": miou_a(c, valid), "mIoU_a_oracle": miou_a(o, valid),
                     "sp_por_tile": float(C[m]["n_sp"][0] / len(tiles)),
                     "seg_s_por_tile": float(C[m]["seg_time"][0])})
        for j, n in enumerate(CLASSES):
            cls_rows.append({"method": m, "classe": n, "IoU_clf": iou[j], "IoU_oracle": oiou[j],
                             "limiar": float(C[m]["thr"][j]), "pix_val": int(o[0, j] + o[2, j])})
    res = pd.DataFrame(rows)
    res["retencao"] = res["mIoU_a_clf"] / res["mIoU_a_oracle"]
    res = res.sort_values("mIoU_a_clf", ascending=False)
    res.insert(0, "pos_clf", range(1, len(res) + 1))
    res["pos_oracle"] = res["mIoU_a_oracle"].rank(ascending=False, method="min").astype(int)
    methods = list(res["method"])
    rng = np.random.default_rng(0)
    B = a.boot
    boot, oboot = np.zeros((B, len(methods))), np.zeros((B, len(methods)))
    for b in range(B):
        pick = np.concatenate([f_idx[i] for i in rng.integers(0, len(uf), len(uf))])
        for j, m in enumerate(methods):
            boot[b, j] = miou_a(C[m]["clf"][:, pick].sum(1), valid)
            oboot[b, j] = miou_a(C[m]["oracle"][:, pick].sum(1), valid)
    point = res["mIoU_a_clf"].values
    best = int(np.argmax(point))
    ranks = (-boot).argsort(1).argsort(1) + 1
    bt = pd.DataFrame({"method": methods, "mIoU_a": point,
                       "IC95_inf": np.percentile(boot, 2.5, 0), "IC95_sup": np.percentile(boot, 97.5, 0),
                       "dif_vs_1o": point - point[best],
                       "dif_IC95_inf": np.percentile(boot - boot[:, [best]], 2.5, 0),
                       "dif_IC95_sup": np.percentile(boot - boot[:, [best]], 97.5, 0),
                       "P_1o_lugar": (ranks == 1).mean(0), "posicao_mediana": np.median(ranks, 0)})
    corr = [{"comparacao": "clf × oráculo (mesmos tiles)",
             "spearman": spearmanr(res["mIoU_a_clf"], res["mIoU_a_oracle"]).statistic}]
    rb = [spearmanr(boot[b], oboot[b]).statistic for b in range(B)]
    corr.append({"comparacao": "clf × oráculo: IC95 bootstrap",
                 "spearman": f"[{np.percentile(rb, 2.5):.2f}; {np.percentile(rb, 97.5):.2f}]"})
    if a.metrics and Path(a.metrics).exists():
        rk = pd.read_csv(a.metrics)
        rk = rk.set_index("Método" if "Método" in rk.columns else rk.columns[0])
        rk = rk.rename(columns={"Score SP": "ScSP"})
        r = res.set_index("method")
        for col, s in [("BR", 1), ("UE", -1), ("CO", 1), ("Reg", -1), ("ScSP", -1)]:
            corr.append({"comparacao": f"clf × {col} (reavaliação 500 tiles)",
                         "spearman": spearmanr(r["mIoU_a_clf"], s * rk.loc[r.index, col]).statistic})
    res.to_csv(out / "resultados_classificador.csv", index=False)
    bt.to_csv(out / "bootstrap_talhoes.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(out / "iou_por_classe.csv", index=False)
    pd.DataFrame(corr).to_csv(out / "correlacoes.csv", index=False)
    print(res.round(4).to_string(index=False))
    print(bt.round(4).to_string(index=False))
    print(pd.DataFrame(corr).to_string(index=False))
    print(f"talhões no val: {len(uf)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["fit", "report"])
    p.add_argument("--feats", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--metrics", default="")
    a = p.parse_args()
    fit(a) if a.stage == "fit" else report(a)
