"""
experiments/clf_analysis.py — incerteza e correlações do experimento com classificador.

Bootstrap por talhão (os tiles de um mesmo campo saem juntos) sobre o val:
IC de 95 % do mIoU-a de cada método e da diferença para o primeiro colocado.
Correlação de Spearman entre a ordem com classificador e (a) a ordem do
oráculo nos mesmos tiles e (b) as métricas de superpixel do experimento
completo (18.334 imagens).

Uso: python -m experiments.clf_analysis --feats FEATS --out OUT
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.dataset import CLASSES  # noqa: E402
from experiments.clf_train import load_split, oracle, restrict  # noqa: E402

N_CLS = len(CLASSES)


def per_tile(pred, d, tiles):
    """tp, fp, fn por tile × classe (ordem de `tiles`)."""
    idx = {t: i for i, t in enumerate(tiles)}
    ti = np.array([idx[t] for t in d["tile"]])
    vc, gt = d["vc"][:, None].astype(np.int64), d["gt"].astype(np.int64)
    out = []
    for arr in (gt * pred, (vc - gt) * pred, gt * ~pred):
        m = np.zeros((len(tiles), N_CLS), np.int64)
        np.add.at(m, ti, arr)
        out.append(m)
    return np.stack(out)  # 3 × T × C


def miou_a(c, valid_cls):
    tp, fp, fn = c
    u = tp + fp + fn
    return np.mean((tp / np.maximum(u, 1))[valid_cls])


def run(args):
    out = Path(args.out)
    res = pd.read_csv(out / "resultados_classificador.csv")
    methods = list(res["method"])
    va_all = load_split(Path(args.feats), "val")
    tiles = sorted(set.intersection(*[set(va_all[m]["tile"]) for m in methods]))
    fields = np.array([t.split("_")[0] for t in tiles])
    uf = np.unique(fields)
    f_idx = [np.where(fields == f)[0] for f in uf]

    counts, ocounts = {}, {}
    for m in methods:
        d = restrict(va_all[m], set(tiles))
        counts[m] = per_tile(np.load(out / f"pred_{m}.npy"), d, tiles)
        ocounts[m] = per_tile(oracle(d), d, tiles)
    # classes com pixels no val (storm_damage pode ter poucos)
    gt_tot = (counts[methods[0]][0] + counts[methods[0]][2]).sum(0)
    valid_cls = gt_tot > 0

    rng = np.random.default_rng(0)
    B = args.boot
    boot = np.zeros((B, len(methods)))
    oboot = np.zeros((B, len(methods)))
    for b in range(B):
        pick = np.concatenate([f_idx[i] for i in rng.integers(0, len(uf), len(uf))])
        for j, m in enumerate(methods):
            boot[b, j] = miou_a(counts[m][:, pick].sum(1), valid_cls)
            oboot[b, j] = miou_a(ocounts[m][:, pick].sum(1), valid_cls)
    point = np.array([miou_a(counts[m].sum(1), valid_cls) for m in methods])
    best = int(np.argmax(point))
    ranks = (-boot).argsort(1).argsort(1) + 1
    tab = pd.DataFrame({
        "method": methods,
        "mIoU_a": point,
        "IC95_inf": np.percentile(boot, 2.5, 0),
        "IC95_sup": np.percentile(boot, 97.5, 0),
        "dif_vs_1o": point - point[best],
        "dif_IC95_inf": np.percentile(boot - boot[:, [best]], 2.5, 0),
        "dif_IC95_sup": np.percentile(boot - boot[:, [best]], 97.5, 0),
        "P_1o_lugar": (ranks == 1).mean(0),
        "posicao_mediana": np.median(ranks, 0),
    })
    tab.to_csv(out / "bootstrap_talhoes.csv", index=False)

    # correlações
    r = res.set_index("method")
    corr = []
    def add(nome, x, y):
        rho = spearmanr(x, y).statistic
        corr.append({"comparacao": nome, "spearman": rho})
    add("clf × oráculo (mesmos tiles)", r["mIoU_a_clf"], r["mIoU_a_oracle"])
    if args.metrics:   # métricas de superpixel nos mesmos tiles (reavaliação corrigida)
        rk = pd.read_csv(args.metrics, index_col=0)
        for col, sign in [("BR", 1), ("UE", -1), ("CO", 1), ("Reg", -1), ("ScSP", -1),
                          ("mIoU_a", 1)]:
            add(f"clf × {col} (oráculo, mesmos 500 tiles)", r["mIoU_a_clf"],
                sign * rk.loc[r.index, col])
    rho_boot = [spearmanr(boot[b], oboot[b]).statistic for b in range(B)]
    corr.append({"comparacao": "clf × oráculo: IC95 bootstrap",
                 "spearman": f"[{np.percentile(rho_boot, 2.5):.2f}; "
                             f"{np.percentile(rho_boot, 97.5):.2f}]"})
    pd.DataFrame(corr).to_csv(out / "correlacoes.csv", index=False)
    print(tab.round(4).to_string(index=False))
    print(pd.DataFrame(corr).to_string(index=False))
    print("talhões no val:", len(uf), "| classes avaliadas:",
          [c for c, v in zip(CLASSES, valid_cls) if v])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--feats", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--metrics", default="")
    run(p.parse_args())
