"""
experiments/figures.py
Figuras do artigo (PDF vetorial) a partir de:
  - demo/data/ranking_final.csv       resultados agregados do experimento real
  - results/controlled/*.csv          experimento complementar controlado
  - demo/viz.py                       as mesmas sobreposições da interface

Uso:
  python3 -m experiments.figures --out <pasta>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

from experiments.analysis_real import HIGHER, SP_METRICS, load, pareto, ranks  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Paleta (slots categóricos validados; texto em tons neutros)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRIDC = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
SEQ = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#9ec5ee", "#2a78d6", "#0d3a73"])
DIV = LinearSegmentedColormap.from_list("div", ["#c24a1c", "#f3b597", "#f2f1ee", "#9ec5ee", "#1d5fae"])

ORDER = ["GRID", "SNIC", "SLIC", "DISF", "SEEDS", "Quickshift", "Watershed",
         "RSS", "ISF", "Felzenszwalb"]          # ordem do ranking real

TEXT_W = 6.3                                    # largura útil do SBC (polegadas)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRIDC, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def _comma(ax, axes="xy"):
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda x, _: f"{x:.10g}".replace(".", ","))
    if "x" in axes:
        ax.xaxis.set_major_formatter(fmt)
    if "y" in axes:
        ax.yaxis.set_major_formatter(fmt)


def _save(fig, out: Path, name: str):
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>":
            _comma(ax, "y")
            continue
        if ax.get_xscale() == "linear" and any(t.get_text() for t in ax.get_xticklabels()) and \
                all(t.get_text().replace("−", "").replace(".", "").replace(",", "").isdigit()
                    or t.get_text() == "" for t in ax.get_xticklabels()):
            _comma(ax, "x")
        if ax.get_yscale() == "linear" and any(t.get_text() for t in ax.get_yticklabels()) and \
                all(t.get_text().replace("−", "").replace(".", "").replace(",", "").isdigit()
                    or t.get_text() == "" for t in ax.get_yticklabels()):
            _comma(ax, "y")
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("  ", name)


# ─────────────────────────────────────────────────────────────────
# Experimento real
# ─────────────────────────────────────────────────────────────────

def fig_rank_heatmap(out):
    df = load()
    metrics = SP_METRICS + ["mIoU"]
    r = ranks(df, metrics).loc[ORDER]
    fig, ax = plt.subplots(figsize=(TEXT_W * 0.62, 2.9))
    ax.grid(False)
    im = ax.imshow(r.values, cmap=SEQ.reversed(), vmin=1, vmax=10, aspect="auto")
    ax.set_xticks(range(len(metrics)), [m + (" ↑" if HIGHER[m] else " ↓") for m in metrics])
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(len(ORDER)):
        for j in range(len(metrics)):
            v = r.values[i, j]
            ax.text(j, i, f"{v:g}", ha="center", va="center", fontsize=7,
                    color="white" if v <= 4 else INK)
    ax.axvline(len(SP_METRICS) - 0.5, color="white", lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[1, 5, 10])
    cb.ax.set_ylabel("posição (1 = melhor)", color=INK2)
    cb.outline.set_visible(False)
    _save(fig, out, "real_postos")


def fig_tradeoffs(out):
    df = load().loc[ORDER]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.5))
    # (a) BR × mIoU
    ax = axes[0]
    front = pareto(df, "BR", "mIoU")
    for m, row in df.iterrows():
        on = m in front
        ax.scatter(row.BR, row.mIoU, s=34 if on else 22, color=BLUE if on else MUTED,
                   edgecolor="white", linewidth=1.2, zorder=3)
    f = df.loc[front].sort_values("BR")
    ax.plot(f.BR, f.mIoU, color=BLUE, lw=1, ls="--", zorder=2)
    offs = {"SNIC": (4, 6), "SLIC": (4, -9), "GRID": (5, 2), "DISF": (-14, 6),
            "SEEDS": (-14, 5), "Quickshift": (3, -9), "Watershed": (4, -3),
            "RSS": (4, -3), "ISF": (-8, -10), "Felzenszwalb": (-30, 5)}
    for m, row in df.iterrows():
        if m == "SNIC":
            continue
        lab = "SLIC/SNIC" if m == "SLIC" else m
        ax.annotate(lab, (row.BR, row.mIoU), xytext=offs.get(m, (4, 2)),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xlabel("BR (média) ↑")
    ax.set_ylabel("mIoU ↑")
    ax.set_title("(a) Delineamento × mIoU", loc="left")
    # (b) tempo × mIoU
    ax = axes[1]
    for m, row in df.iterrows():
        on = m == "GRID"
        ax.scatter(row.tempo_s, row.mIoU, s=34 if on else 22, color=BLUE if on else MUTED,
                   edgecolor="white", linewidth=1.2, zorder=3)
    offs2 = {"SLIC": (4, -9), "GRID": (5, -3), "DISF": (-14, 6), "SEEDS": (4, 3),
             "Quickshift": (-30, -10), "Watershed": (-38, -6), "RSS": (4, -4),
             "ISF": (4, -6), "Felzenszwalb": (-48, 2)}
    for m, row in df.iterrows():
        if m == "SNIC":
            continue
        lab = "SLIC/SNIC" if m == "SLIC" else m
        ax.annotate(lab, (row.tempo_s, row.mIoU), xytext=offs2.get(m, (4, 2)),
                    textcoords="offset points", fontsize=7, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("tempo médio por imagem (s, escala log) ↓")
    ax.set_title("(b) Custo × mIoU", loc="left")
    fig.tight_layout(w_pad=2)
    _save(fig, out, "real_tradeoffs")


def fig_correlation(out):
    from experiments.analysis_real import correlation
    rho, p = correlation(load())
    names = list(rho.index)
    fig, ax = plt.subplots(figsize=(TEXT_W * 0.5, 2.5))
    ax.grid(False)
    mask = np.triu(np.ones_like(rho, bool), 0)
    data = np.where(mask, np.nan, rho.values)
    im = ax.imshow(data, cmap=DIV, norm=TwoSlopeNorm(0, -1, 1))
    for i in range(len(names)):
        for j in range(len(names)):
            if j > i or i == j:
                continue
            v = rho.values[i, j]
            star = "*" if p.values[i, j] < 0.05 else ""
            ax.text(j, i, f"{v:+.2f}{star}".replace(".", ","), ha="center", va="center",
                    fontsize=6.8, color="white" if abs(v) > 0.7 else INK)
    ax.set_xticks(range(len(names) - 1), names[:-1])
    ax.set_yticks(range(1, len(names)), names[1:])
    ax.set_xlim(-0.5, len(names) - 1.5)
    ax.set_ylim(len(names) - 0.5, 0.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, ticks=[-1, 0, 1])
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("ρ de Spearman", color=INK2)
    _save(fig, out, "real_correlacao")


# ─────────────────────────────────────────────────────────────────
# Experimento controlado
# ─────────────────────────────────────────────────────────────────

def _controlled(name):
    return pd.read_csv(ROOT / "results/controlled" / f"{name}.csv")


def fig_scale(out):
    df = _controlled("escala")
    g = df.groupby(["method", "k"])[["BR", "UE", "mIoUa_t5"]].mean().reset_index()
    order = (g[g.k == 500].set_index("method")["mIoUa_t5"]
             .sort_values(ascending=False).index.tolist())
    fig, axes = plt.subplots(2, 5, figsize=(TEXT_W, 2.9), sharex=True, sharey=True)
    series = [("BR", "BR ↑", BLUE), ("UE", "UE ↓", ORANGE), ("mIoUa_t5", "mIoU anomalias ↑", AQUA)]
    for ax, m in zip(axes.ravel(), order):
        d = g[g.method == m].sort_values("k")
        for col, lab, c in series:
            ax.plot(d.k, d[col], color=c, lw=1.6, marker="o", ms=3.2,
                    markeredgecolor="white", markeredgewidth=0.6, label=lab)
        ax.set_title(m, loc="left", fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks([200, 500, 1000], ["200", "500", "1000"])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("k")
    axes[0, 0].legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
                      bbox_to_anchor=(2.9, 1.42), ncol=3)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    _save(fig, out, "ctrl_escala")


def fig_noise(out):
    df = _controlled("ruido")
    g = df.groupby(["method", "noise"])[["mIoUa_t5", "BR"]].mean().reset_index()
    order = (g[g.noise == 0].set_index("method")["mIoUa_t5"]
             .sort_values(ascending=False).index.tolist())
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.4), sharex=True)
    for ax, col, title in ((axes[0], "BR", "(a) BR ↑"),
                           (axes[1], "mIoUa_t5", "(b) mIoU das anomalias ↑")):
        for m in order:
            d = g[g.method == m].sort_values("noise")
            ax.plot(d.noise, d[col], color="#c9c8c3", lw=1, zorder=1)
            if (m == "Quickshift") or (m == "SEEDS" and col != "BR"):
                ax.annotate(m, (d.noise.iloc[-1], d[col].iloc[-1]), xytext=(4, 0),
                            textcoords="offset points", fontsize=7, color=MUTED, va="center")
        for m, c in (("GRID", BLUE), ("DISF", ORANGE), ("Felzenszwalb", AQUA)):
            d = g[g.method == m].sort_values("noise")
            ax.plot(d.noise, d[col], color=c, lw=1.8, marker="o", ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.6, zorder=3, label=m)
            ax.annotate(m, (d.noise.iloc[-1], d[col].iloc[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=7, color=INK2, va="center")
        ax.set_title(title, loc="left")
        ax.set_xlabel("desvio padrão do ruído gaussiano σ")
        ax.set_xticks([0, 15, 30, 45])
        ax.set_xlim(-2, 58)
    fig.tight_layout(w_pad=2)
    _save(fig, out, "ctrl_ruido")


def fig_nir(out):
    rgbn = _controlled("escala")
    rgb = _controlled("nir")
    meths = ["SLIC", "SNIC", "Watershed"]
    cls = ["nutrient_deficiency", "water", "waterway", "weed_cluster", "planter_skip"]
    cls_lab = ["Nutr. def.", "Water", "Waterway", "Weed cl.", "Planter sk."]
    a = rgbn[rgbn.method.isin(meths)].set_index(["tile", "method", "k"])
    b = rgb.set_index(["tile", "method", "k"])
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.1), sharey=True)
    for ax, m in zip(axes, meths):
        deltas, errs = [], []
        for c in cls:
            col = f"iou_{c}"
            d = (a.xs(m, level="method")[col] - b.xs(m, level="method")[col]).dropna()
            deltas.append(d.mean())
            errs.append(1.96 * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else 0)
        y = np.arange(len(cls))
        colors = [BLUE if v >= 0 else ORANGE for v in deltas]
        ax.barh(y, deltas, color=colors, height=0.62, xerr=errs,
                error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
        ax.axvline(0, color=INK2, lw=0.7)
        ax.set_yticks(y, cls_lab)
        ax.invert_yaxis()
        ax.set_title(m, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ IoU (RGBN − RGB)")
    fig.tight_layout(w_pad=1)
    _save(fig, out, "ctrl_nir")


def fig_class_heatmap(out):
    df = _controlled("escala")
    df = df[df.k == 500]
    cls = ["water", "waterway", "planter_skip", "weed_cluster", "nutrient_deficiency"]
    lab = ["Water", "Waterway", "Planter skip", "Weed cluster", "Nutr. deficiency"]
    t = df.groupby("method")[[f"iou_{c}" for c in cls]].mean()
    t = t.loc[t.mean(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(TEXT_W * 0.62, 2.8))
    ax.grid(False)
    im = ax.imshow(t.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cls)), lab, rotation=20, ha="right")
    ax.set_yticks(range(len(t)), t.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                    fontsize=7, color="white" if v > 0.6 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, ticks=[0, 0.5, 1])
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("IoU (k = 500, τ = 0,5)", color=INK2)
    _save(fig, out, "ctrl_classes")


# ─────────────────────────────────────────────────────────────────
# Figuras qualitativas (mesmo código da interface)
# ─────────────────────────────────────────────────────────────────

def fig_examples(out, seeds=(3, 0, 6, 5)):
    from demo.viz import gt_overlay
    from experiments.synthetic import make_tile
    fig, axes = plt.subplots(3, len(seeds), figsize=(TEXT_W, TEXT_W * 3 / len(seeds) * 0.98))
    for j, s in enumerate(seeds):
        t = make_tile(s)
        gt = np.zeros_like(t.valid)
        for msk in t.labels.values():
            gt |= msk
        for i, img in enumerate([t.rgb, t.nir, gt_overlay(t.rgb, gt)]):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        cl = [c.replace("_", " ") for c in t.present_classes]
        names = ",\n".join(", ".join(cl[i:i + 2]) for i in range(0, len(cl), 2))
        axes[2, j].set_xlabel(names, fontsize=6.8, color=INK2)
    for i, lab in enumerate(["RGB", "NIR", "Gabarito"]):
        axes[i, 0].set_ylabel(lab)
    fig.tight_layout(h_pad=0.2, w_pad=0.2)
    _save(fig, out, "ctrl_exemplos")


def fig_qualitative(out, seed=6, k=500):
    from demo.core import evaluate, segment
    from demo.viz import boundaries, class_overlay
    from experiments.synthetic import make_tile
    t = make_tile(seed)
    img = t.image(True)
    gt_any = np.zeros_like(t.valid)
    for msk in t.labels.values():
        gt_any |= msk
    crop = (slice(96, 416), slice(96, 416))
    fig, axes = plt.subplots(4, 5, figsize=(TEXT_W, TEXT_W * 4 / 5 * 1.04))
    for idx, m in enumerate(ORDER):
        segs, _ = segment(m, img, k)
        ev = evaluate(t, img, segs, 0.5)
        pred_any = ev["pred"][..., 1:].any(-1)
        r, c = (idx // 5) * 2, idx % 5
        axes[r, c].imshow(boundaries(t.rgb, segs)[crop])
        axes[r + 1, c].imshow(class_overlay(t.rgb, gt_any, pred_any)[crop])
        axes[r, c].set_title(f"{m}  ({ev['n_sp']} sp)", fontsize=7.5, loc="left")
        anom = np.mean(list(ev["iou"].values()))
        axes[r + 1, c].set_xlabel(f"BR {ev['BR']:.2f} · mIoU-a {anom:.2f}".replace(".", ","),
                                  fontsize=6.8, color=INK2)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.tight_layout(h_pad=0.25, w_pad=0.25)
    _save(fig, out, "ctrl_qualitativo")


REAL_ROOT = Path("~/datasets/av_sub/Agriculture-Vision-2021").expanduser()


def _real(idx):
    from demo.core import list_tile_ids, load_tile
    ids = list_tile_ids(REAL_ROOT, "val")
    return load_tile(REAL_ROOT, "val", ids[idx])


def fig_av_examples(out, picks=((3, "water"), (87, "waterway"), (126, "weed_cluster"),
                                (61, "nutrient_deficiency"), (11, "planter_skip"),
                                (72, "endrow"))):
    from demo.viz import gt_overlay, invalid_overlay
    n = len(picks)
    fig, axes = plt.subplots(3, n, figsize=(TEXT_W, TEXT_W * 3 / n * 1.02))
    for j, (idx, cls) in enumerate(picks):
        t = _real(idx)
        imgs = [invalid_overlay(t.rgb, t.valid), t.nir, gt_overlay(t.rgb, t.labels[cls])]
        for i, img in enumerate(imgs):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None, vmin=0, vmax=255)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        axes[2, j].set_xlabel(cls.replace("_", " "), fontsize=7.5, color=INK2)
    for i, lab in enumerate(["RGB", "NIR", "Gabarito"]):
        axes[i, 0].set_ylabel(lab)
    fig.tight_layout(h_pad=0.2, w_pad=0.2)
    _save(fig, out, "av_exemplos")


def fig_qualitative_real(out, idx=119, cls="endrow", k=500):
    from demo.core import evaluate, segment
    from demo.viz import boundaries, class_overlay
    t = _real(idx)
    img = t.image(True)
    fig = plt.figure(figsize=(TEXT_W, TEXT_W * 4 / 5 * 1.1))
    gs = fig.add_gridspec(5, 5, height_ratios=[1, 1, 0.14, 1, 1], hspace=0.04,
                          wspace=0.04, left=0, right=1, bottom=0, top=0.965)
    rows_idx = [0, 1, 3, 4]
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(5)] for r in rows_idx])
    c_idx = None
    for n, m in enumerate(ORDER):
        segs, _ = segment(m, img, k)
        ev = evaluate(t, img, segs, 0.5)
        from data.dataset import CLASS_TO_IDX
        pred = ev["pred"][..., CLASS_TO_IDX[cls]].astype(bool)
        r, c = (n // 5) * 2, n % 5
        axes[r, c].imshow(boundaries(t.rgb, segs))
        axes[r + 1, c].imshow(class_overlay(t.rgb, t.labels[cls], pred))
        axes[r, c].set_title(f"{m}  ({ev['n_sp']} sp)", fontsize=7.5, loc="left")
        axes[r + 1, c].text(
            0.03, 0.04,
            f"IoU {ev['iou'].get(cls, float('nan')):.2f} · BR {ev['BR']:.2f}".replace(".", ","),
            transform=axes[r + 1, c].transAxes, fontsize=6.6, color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)

    _save(fig, out, "real_qualitativo")


# ─────────────────────────────────────────────────────────────────
# Subamostra real e estudo do SLIC
# ─────────────────────────────────────────────────────────────────

CLS_ALL = ["water", "waterway", "planter_skip", "double_plant", "weed_cluster",
           "endrow", "drydown", "nutrient_deficiency", "storm_damage"]
CLS_LAB = {"water": "Water", "waterway": "Waterway", "planter_skip": "Planter skip",
           "double_plant": "Double plant", "weed_cluster": "Weed cluster",
           "endrow": "Endrow", "drydown": "Drydown",
           "nutrient_deficiency": "Nutr. deficiency", "storm_damage": "Storm dmg.*"}


def fig_real_classes(out):
    df = _controlled("real")
    cols = [f"iou_{c}" for c in CLS_ALL]
    t = df.groupby("method")[cols].mean()
    t = t.loc[df.groupby("method")["mIoUa_t5"].mean().sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(TEXT_W, 3.0))
    ax.grid(False)
    im = ax.imshow(t.values, cmap=SEQ, vmin=0.3, vmax=1, aspect="auto")
    ax.set_xticks(range(len(CLS_ALL)), [CLS_LAB[c] for c in CLS_ALL], rotation=25, ha="right")
    ax.set_yticks(range(len(t)), t.index)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v:.2f}".replace(".", ","), ha="center", va="center",
                    fontsize=7, color="white" if v > 0.72 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015, ticks=[0.3, 0.6, 1])
    cb.outline.set_visible(False)
    cb.ax.set_ylabel("IoU médio (k = 500)", color=INK2)
    _save(fig, out, "real_classes")


def fig_slic_m(out, src="real"):
    df = pd.read_csv(ROOT / "results/controlled/slic.csv")
    df = df[df.src == src]
    g = df.groupby(["input", "m"])[["mIoUa_t5", "BR", "n_sp", "CO_w"]].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.2), sharex=True)
    colors = {"RGBN": BLUE, "Lab": ORANGE, "Lab+NIR": AQUA}
    names = {"RGBN": "RGBN bruto", "Lab": "Lab", "Lab+NIR": "Lab + NIR"}
    for ax, col, title in ((axes[0], "mIoUa_t5", "(a) mIoU das anomalias ↑"),
                           (axes[1], "BR", "(b) BR ↑"),
                           (axes[2], "n_sp", "(c) superpixels obtidos")):
        for inp in ["RGBN", "Lab", "Lab+NIR"]:
            d = g[g.input == inp].sort_values("m")
            ax.plot(d.m, d[col], color=colors[inp], lw=1.6, marker="o", ms=3.2,
                    markeredgecolor="white", markeredgewidth=0.6, label=names[inp])
        ax.set_xscale("log")
        ax.set_title(title, loc="left")
        ax.set_xlabel("compacidade m")
        ax.axvline(10, color=MUTED, lw=0.8, ls=":")
    axes[2].axhline(500, color=MUTED, lw=0.8, ls="--")
    axes[2].annotate("m = 10\n(experimento)", (10, 60), xytext=(-4, 0), textcoords="offset points",
                     ha="right", fontsize=6.5, color=INK2)
    axes[0].legend(loc="lower right")
    fig.tight_layout(w_pad=1.2)
    _save(fig, out, f"slic_m_{src}")


def _ci(d):
    d = d.dropna()
    return (d.mean(), 1.96 * d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else (np.nan, 0)


def fig_nir_all(out):
    slic = pd.read_csv(ROOT / "results/controlled/slic.csv")
    real, real_rgb = _controlled("real"), _controlled("real_nir")
    syn, syn_rgb = _controlled("escala"), _controlled("nir")
    syn, syn_rgb = syn[syn.k == 500], syn_rgb[syn_rgb.k == 500]
    rows = [("real", real, real_rgb, CLS_ALL[:-1]),
            ("sintetico", syn, syn_rgb,
             ["water", "waterway", "planter_skip", "weed_cluster", "nutrient_deficiency"])]
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_W, 4.2),
                             gridspec_kw={"height_ratios": [8, 5]})
    for r, (src, a_df, b_df, classes) in enumerate(rows):
        s = slic[(slic.src == src) & (slic.m == 0.1)]
        pairs = {
            "SLIC (m = 0,1)": (s[s.input == "Lab+NIR"].set_index("tile"),
                               s[s.input == "Lab"].set_index("tile")),
            "SNIC": (a_df[a_df.method == "SNIC"].set_index("tile"),
                     b_df[b_df.method == "SNIC"].set_index("tile")),
            "Watershed": (a_df[a_df.method == "Watershed"].set_index("tile"),
                          b_df[b_df.method == "Watershed"].set_index("tile")),
        }
        for c_i, (name, (a, b)) in enumerate(pairs.items()):
            ax = axes[r, c_i]
            vals = [_ci(a[f"iou_{c}"] - b[f"iou_{c}"]) for c in classes]
            vals.append(_ci(a["mIoUa_t5"] - b["mIoUa_t5"]))
            labels = [CLS_LAB[c].replace("*", "") for c in classes] + ["mIoU-a"]
            y = np.arange(len(labels))
            mean = [v[0] for v in vals]
            err = [v[1] for v in vals]
            ax.barh(y, mean, color=[BLUE if v >= 0 else ORANGE for v in mean], height=0.62,
                    xerr=err, error_kw={"ecolor": INK2, "elinewidth": 0.7, "capsize": 1.5})
            ax.axvline(0, color=INK2, lw=0.7)
            ax.axhline(len(labels) - 1.5, color=GRIDC, lw=0.8)
            ax.set_yticks(y, labels if c_i == 0 else [""] * len(labels))
            ax.invert_yaxis()
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(name, loc="left")
            if r == 1:
                ax.set_xlabel("Δ IoU (com NIR − sem NIR)")
        axes[r, 0].set_ylabel("Real" if r == 0 else "Sintético")
    lim = max(abs(np.array(ax.get_xlim())).max() for ax in axes.ravel())
    for ax in axes.ravel():
        ax.set_xlim(-lim, lim)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    _save(fig, out, "nir_delta")


def fig_time(out):
    df = _controlled("escala")
    g = df.groupby(["method", "k"])["time_s"].median().reset_index()
    order = g[g.k == 500].set_index("method")["time_s"].sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(TEXT_W * 0.6, 2.4))
    y = np.arange(len(order))
    for j, (k, c) in enumerate(((200, "#9ec5ee"), (500, BLUE), (1000, "#0d3a73"))):
        v = g[g.k == k].set_index("method").loc[order, "time_s"]
        ax.scatter(v, y, color=c, s=18, zorder=3, label=f"k = {k}", edgecolor="white", lw=0.6)
    ax.set_yticks(y, order)
    ax.set_xscale("log")
    ax.set_xlabel("tempo mediano por tile 512×512 (s, escala log)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    _save(fig, out, "tempo")


ALL = {
    "real_classes": fig_real_classes, "slic_m_real": fig_slic_m,
    "slic_m_sintetico": lambda o: fig_slic_m(o, "sintetico"),
    "nir_delta": fig_nir_all, "tempo": fig_time,
    "av_exemplos": fig_av_examples, "real_qualitativo": fig_qualitative_real,
    "real_postos": fig_rank_heatmap, "real_tradeoffs": fig_tradeoffs,
    "real_correlacao": fig_correlation, "ctrl_escala": fig_scale,
    "ctrl_ruido": fig_noise, "ctrl_nir": fig_nir, "ctrl_classes": fig_class_heatmap,
    "ctrl_exemplos": fig_examples, "ctrl_qualitativo": fig_qualitative,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/figuras")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, fn in ALL.items():
        if args.only and name not in args.only:
            continue
        fn(out)


if __name__ == "__main__":
    main()
