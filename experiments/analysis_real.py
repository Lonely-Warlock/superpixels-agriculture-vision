"""
experiments/analysis_real.py
Análises adicionais sobre os resultados agregados do experimento real
(demo/data/ranking_final.csv — médias por método sobre k ∈ {200, 500, 1000}).

  1. correlação de Spearman entre as métricas (n = 10 métodos);
  2. estabilidade do ranking: retirar uma métrica por vez do Score SP;
  3. fronteira de Pareto entre delineamento (BR) e mIoU, e entre custo e mIoU.

Como o CSV publicado tem só as médias agregadas, os postos aqui são
recalculados a partir delas e podem diferir em décimos dos postos da
Tabela de ranking, que foram calculados por escala e depois promediados.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parent.parent
HIGHER = {"BR": True, "UE": False, "SIRS": True, "CO": True, "Reg": False, "mIoU": True}
SP_METRICS = ["BR", "UE", "SIRS", "CO", "Reg"]


def load() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "demo/data/ranking_final.csv").set_index("Método")
    # CO > 1 é artefato (quociente isoperimétrico ≤ 1); limita em 1 para o posto
    df["CO"] = df["CO"].clip(upper=1.0)
    return df


def ranks(df: pd.DataFrame, metrics) -> pd.DataFrame:
    return pd.DataFrame({m: df[m].rank(ascending=not HIGHER[m], method="min")
                         for m in metrics})


def score(df: pd.DataFrame, sp_metrics) -> pd.Series:
    r = ranks(df, list(sp_metrics) + ["mIoU"])
    sc_sp = r[list(sp_metrics)].mean(axis=1)
    return (sc_sp + r["mIoU"]) / 2


def correlation(df):
    # sinal ajustado para "maior = melhor" em todas
    oriented = pd.DataFrame({m: df[m] if HIGHER[m] else -df[m] for m in HIGHER})
    rho = oriented.corr(method="spearman")
    p = pd.DataFrame(np.ones_like(rho), index=rho.index, columns=rho.columns)
    for a in rho.index:
        for b in rho.columns:
            if a != b:
                p.loc[a, b] = spearmanr(oriented[a], oriented[b]).pvalue
    return rho, p


def stability(df):
    full = score(df, SP_METRICS)
    out = []
    for drop in [None] + SP_METRICS:
        mets = [m for m in SP_METRICS if m != drop]
        s = score(df, mets)
        order = s.sort_values(kind="stable").index.tolist()
        tau = kendalltau(full.rank(), s.rank()).statistic
        out.append({"sem": drop or "(nenhuma)", "top3": ", ".join(order[:3]),
                    "ultimo": order[-1], "kendall_tau": tau,
                    "pos_GRID": int(s.rank(method="min")["GRID"]),
                    "pos_DISF": int(s.rank(method="min")["DISF"])})
    return pd.DataFrame(out)


def pareto(df, x, y, x_higher=True, y_higher=True):
    pts = df[[x, y]].copy()
    sx = 1 if x_higher else -1
    sy = 1 if y_higher else -1
    front = []
    for m, (a, b) in pts.iterrows():
        dominated = any((sx * a2 >= sx * a) and (sy * b2 >= sy * b) and
                        ((sx * a2 > sx * a) or (sy * b2 > sy * b))
                        for m2, (a2, b2) in pts.iterrows() if m2 != m)
        if not dominated:
            front.append(m)
    return front


def main():
    df = load()
    pd.set_option("display.width", 200)
    rho, p = correlation(df)
    print("Spearman (orientado: maior = melhor)\n", rho.round(2), "\n")
    print("p-valores\n", p.round(3), "\n")
    print(stability(df).round(2).to_string(index=False), "\n")
    print("Pareto BR×mIoU:", pareto(df, "BR", "mIoU"))
    print("Pareto tempo×mIoU:", pareto(df, "tempo_s", "mIoU", x_higher=False))
    print("Pareto CO×BR:", pareto(df, "CO", "BR"))


if __name__ == "__main__":
    sys.exit(main())
