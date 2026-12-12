"""
experiments/clf_figures.py — figuras do experimento com classificador.

Uso: python -m experiments.clf_figures --out OUT
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.figures import BLUE, ORANGE, INK, INK2, MUTED, TEXT_W, _comma  # noqa: E402


def fig_ranking(out: Path):
    b = pd.read_csv(out / "bootstrap_talhoes.csv")
    r = pd.read_csv(out / "resultados_classificador.csv").set_index("method")
    b = b.sort_values("mIoU_a")                       # melhor no topo
    y = np.arange(len(b))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXT_W, 2.7),
                                 gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.55})

    # (a) mIoU-a com classificador, IC 95 % por talhão
    sig = b["dif_IC95_sup"] < 0                       # pior que o 1.º com 95 %
    a1.hlines(y, b["IC95_inf"], b["IC95_sup"], color=MUTED, lw=1.4)
    a1.scatter(b["mIoU_a"], y, s=34, zorder=3, edgecolor="white", linewidth=1.2,
               color=[ORANGE if s else BLUE for s in sig])
    a1.set_yticks(y, b["method"])
    a1.set_xlabel("mIoU das anomalias com classificador")
    a1.set_title("(a) Desempenho do classificador (IC de 95 %)", loc="left")
    a1.grid(axis="y", visible=False)
    a1.scatter([], [], color=BLUE, s=30, label="empatado com o 1.º")
    a1.scatter([], [], color=ORANGE, s=30, label="pior que o 1.º")
    a1.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, handletextpad=0.2,
               columnspacing=1.2)
    _comma(a1, "x")

    # (b) posição: oráculo × classificador
    m = list(b["method"])[::-1]                      # ordem do classificador
    po = r.loc[m, "pos_oracle"].values
    pc = r.loc[m, "pos_clf"].values
    for name, o, c in zip(m, po, pc):
        col = BLUE if c < o else (ORANGE if c > o else MUTED)
        a2.plot([0, 1], [o, c], color=col, lw=1.6, marker="o", ms=4,
                markeredgecolor="white", markeredgewidth=0.8)
        a2.text(-0.06, o, name, ha="right", va="center", fontsize=7, color=INK2)
        a2.text(1.06, c, name, ha="left", va="center", fontsize=7, color=INK)
    a2.set_xlim(-0.75, 1.75)
    a2.set_ylim(len(m) + 0.5, 0.5)
    a2.set_xticks([0, 1], ["oráculo", "classificador"])
    a2.set_yticks([])
    a2.grid(False)
    a2.spines["left"].set_visible(False)
    a2.set_title("(b) Posição no ranking", loc="left")
    fig.savefig(out / "fig_classificador_ranking.png", dpi=220)
    fig.savefig(out / "fig_classificador_ranking.pdf")
    plt.close(fig)


def fig_classes(out: Path):
    c = pd.read_csv(out / "iou_por_classe.csv")
    order = list(pd.read_csv(out / "resultados_classificador.csv")["method"])
    p = c.pivot(index="method", columns="classe", values="IoU_clf").loc[order]
    names = {"double_plant": "double plant", "drydown": "drydown", "endrow": "endrow",
             "nutrient_deficiency": "nutrient def.", "planter_skip": "planter skip",
             "storm_damage": "storm damage", "water": "water", "waterway": "waterway",
             "weed_cluster": "weed cluster"}
    cols = p.mean().sort_values(ascending=False).index
    p = p[cols]
    fig, ax = plt.subplots(figsize=(TEXT_W, 2.9))
    from experiments.figures import SEQ
    im = ax.imshow(p.values, cmap=SEQ, vmin=0, vmax=0.45, aspect="auto")
    ax.set_xticks(range(len(cols)), [names[k] for k in cols], rotation=30, ha="right")
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                    fontsize=6.5, color="white" if v > 0.28 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("IoU com classificador")
    cb.outline.set_visible(False)
    _comma(cb.ax, "y")
    ax.set_title("IoU por classe (métodos na ordem do classificador)", loc="left")
    fig.savefig(out / "fig_classificador_classes.png", dpi=220)
    fig.savefig(out / "fig_classificador_classes.pdf")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args()
    fig_ranking(Path(a.out))
    fig_classes(Path(a.out))
