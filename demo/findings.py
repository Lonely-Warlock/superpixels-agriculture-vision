"""
demo/findings.py
Dados da página "Achados": cada função devolve as tabelas de um achado do TCC,
a partir do que vem com o repositório (ranking publicado e results/controlled/).
Nenhuma imagem do Agriculture-Vision é necessária.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from demo.core import PROJECT_ROOT, load_bundled_ranking

CONTROLLED = PROJECT_ROOT / "results" / "controlled"

# tile real de endrow usado no artigo (Figura dos 10 métodos)
FEATURED_TILE = "PP7UHVZBR_853-3262-1365-3774"
FEATURED_CLASS = "endrow"

CLASS_LABELS = {
    "water": "Water", "waterway": "Waterway", "planter_skip": "Planter skip",
    "double_plant": "Double plant", "weed_cluster": "Weed cluster", "endrow": "Endrow",
    "drydown": "Drydown", "nutrient_deficiency": "Nutrient deficiency",
    "storm_damage": "Storm damage",
}


def available() -> dict[str, bool]:
    """Quais CSVs das análises complementares estão presentes."""
    names = ["real", "real_nir", "slic", "escala", "nir", "ruido"]
    return {n: (CONTROLLED / f"{n}.csv").exists() for n in names}


TEN = ["GRID", "SLIC", "SNIC", "Felzenszwalb", "Watershed", "Quickshift", "SEEDS",
       "ISF", "DISF", "RSS"]


def _csv(name: str, ten: bool = False) -> pd.DataFrame:
    """CSV de results/controlled/. Com ten=True, só os dez métodos do artigo
    (o SLIC é o SLICO; SLIC_v4 e SLIC_LabNIR ficam de fora)."""
    df = pd.read_csv(CONTROLLED / f"{name}.csv")
    return df[df["method"].isin(TEN)] if ten else df


# ── Achado 1: o mIoU mede vazamento ─────────────────────────────

def leakage() -> tuple[pd.DataFrame, float, float]:
    """Ranking publicado (18.334 imagens, k = 200, 500 e 1000) + Spearman(UE, mIoU) e
    Spearman(BR, mIoU) sobre os 10 métodos, como no artigo."""
    full = load_bundled_ranking()
    rho_ue = spearmanr(-full["UE"], full["mIoU"]).statistic
    rho_br = spearmanr(full["BR"], full["mIoU"]).statistic
    return full.copy(), float(rho_ue), float(rho_br)


# ── Achado 3: depende da classe ─────────────────────────────────

def iou_by_class_real() -> tuple[pd.DataFrame, pd.Series]:
    """IoU médio por classe e método na subamostra real (k = 500)."""
    df = _csv("real", ten=True)
    cols = [c for c in df.columns if c.startswith("iou_")]
    t = df.groupby("method")[cols].mean()
    t.columns = [c[4:] for c in cols]
    n = df[df.method == "GRID"][cols].notna().sum()
    n.index = [c[4:] for c in cols]
    t = t.loc[:, n > 0]
    return t, n[n > 0]


def miou_a_real() -> pd.Series:
    return _csv("real", ten=True).groupby("method")["mIoUa_t5"].mean().sort_values(ascending=False)


# ── Achado 4: o SLIC virou uma grade ────────────────────────────

def slic_curves(src: str = "real") -> pd.DataFrame:
    df = _csv("slic")
    df = df[df.src == src]
    return (df.groupby(["input", "m"])[["mIoUa_t5", "BR", "n_sp"]]
            .mean().reset_index())


# ── Achado 5: o NIR não ajudou ──────────────────────────────────

def _paired(a: pd.DataFrame, b: pd.DataFrame, col: str = "mIoUa_t5"):
    a, b = a.set_index("tile")[col], b.set_index("tile")[col]
    d = (a - b.reindex(a.index)).dropna()
    ci = 1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0.0
    return float(d.mean()), float(ci), int(len(d))


def nir_effect() -> pd.DataFrame:
    """Δ mIoU-a (com NIR − sem NIR) para SLIC (SLICO: Lab+NIR × Lab), SNIC e Watershed."""
    rows = []
    real, real_rgb = _csv("real"), _csv("real_nir")
    syn, syn_rgb = _csv("escala"), _csv("nir")
    syn, syn_rgb = syn[syn.k == 500], syn_rgb[syn_rgb.k == 500]
    for src, a_df, b_df, label in (("real", real, real_rgb, "Tiles reais"),
                                   ("sintetico", syn, syn_rgb, "Tiles sintéticos")):
        pairs = {
            "SLIC (SLICO)": (a_df[a_df.method == "SLIC_LabNIR"], a_df[a_df.method == "SLIC"]),
            "SNIC": (a_df[a_df.method == "SNIC"], b_df[b_df.method == "SNIC"]),
            "Watershed": (a_df[a_df.method == "Watershed"],
                          b_df[b_df.method == "Watershed"]),
        }
        for m, (a, b) in pairs.items():
            mean, ci, n = _paired(a, b)
            rows.append({"Método": m, "Dados": label, "delta": mean * 100,
                         "ic": ci * 100, "n": n})
    return pd.DataFrame(rows)


# ── Achado 6: com gabarito exato, a ordem se inverte ────────────

def scale_synthetic() -> pd.DataFrame:
    df = _csv("escala", ten=True)
    return df.groupby(["method", "k"])["mIoUa_t5"].mean().reset_index()
