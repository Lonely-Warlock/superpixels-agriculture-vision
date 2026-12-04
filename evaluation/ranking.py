"""
evaluation/ranking.py
Gera a tabela de ranking final (análoga à Table I de Borlido et al. 2024)
a partir dos CSVs gerados por run_experiment.py.

Uso:
    python -m evaluation.ranking --results_dir results/rgbn
    python -m evaluation.ranking --results_dir results/rgbn --output results/ranking_rgbn.csv
"""

import argparse
import sys
from pathlib import Path

# Garante saída UTF-8 no Windows (cp1252 não suporta os símbolos usados abaixo).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd


def compute_ranking(results_dir: str, n_sp_target: int = None,
                    output: str = None) -> pd.DataFrame:
    """
    Lê os CSVs de resultados e gera tabela de ranking.

    Args:
        results_dir:   Pasta com results_superpixel.csv e results_miou.csv
        n_sp_target:   Filtrar por um n_superpixels_target específico (opcional)
        output:        Caminho para salvar CSV do ranking

    Returns:
        DataFrame com ranking final
    """
    results_dir = Path(results_dir)

    # ── Carregar resultados ──────────────────────────────────────
    sp_df = pd.read_csv(results_dir / "results_superpixel.csv")
    miou_df = pd.read_csv(results_dir / "results_miou.csv")

    if n_sp_target is not None:
        sp_df = sp_df[sp_df["n_superpixels_target"] == n_sp_target]
        miou_df = miou_df[miou_df["n_superpixels_target"] == n_sp_target]

    # ── Agregar por método: média sobre imagens e escalas ────────
    sp_agg = sp_df.groupby("method").agg(
        br_mean=("br_mean", "mean"),
        ue_mean=("ue_mean", "mean"),
        sirs=("sirs", "mean"),
        co=("co", "mean"),
        reg=("reg", "mean"),
        time_s=("time_s", "mean"),
    ).reset_index()

    miou_agg = miou_df.groupby("method").agg(
        miou=("miou", "mean"),
    ).reset_index()

    df = sp_agg.merge(miou_agg, on="method")

    # ── Rankings ─────────────────────────────────────────────────
    # BR: ↑ melhor → rank por descending
    # UE: ↓ melhor → rank por ascending
    # SIRS: ↑ melhor
    # CO:  ↑ melhor
    # Reg: ↓ melhor
    # mIoU: ↑ melhor

    rank_configs = {
        "br_rank":   ("br_mean",  False),   # descending = melhor primeiro
        "ue_rank":   ("ue_mean",  True),    # ascending
        "sirs_rank": ("sirs",     False),
        "co_rank":   ("co",       False),
        "reg_rank":  ("reg",      True),
        "miou_rank": ("miou",     False),
    }

    for rank_col, (metric_col, ascending) in rank_configs.items():
        df[rank_col] = df[metric_col].rank(ascending=ascending, method="min")

    # Score SP: média dos ranks (BR, UE, SIRS, CO, Reg)
    sp_rank_cols = ["br_rank", "ue_rank", "sirs_rank", "co_rank", "reg_rank"]
    df["score_sp"] = df[sp_rank_cols].mean(axis=1).round(3)

    # Score Final: média de score_sp e miou_rank
    df["score_final"] = ((df["score_sp"] + df["miou_rank"]) / 2).round(3)

    # ── Ordenar pelo score final ──────────────────────────────────
    df = df.sort_values("score_final").reset_index(drop=True)
    df.insert(0, "rank", range(1, len(df) + 1))

    # ── Formatar para exibição ───────────────────────────────────
    display_cols = [
        "rank", "method",
        "br_mean", "ue_mean", "sirs", "co", "reg",
        "score_sp",
        "miou", "miou_rank",
        "score_final",
        "time_s",
    ]
    display_df = df[display_cols].copy()

    for col in ["br_mean", "ue_mean", "sirs", "co"]:
        display_df[col] = display_df[col].round(4)
    display_df["reg"] = display_df["reg"].round(1)
    display_df["time_s"] = display_df["time_s"].round(3)
    display_df["miou"] = display_df["miou"].round(4)

    print("\n" + "="*80)
    print("RANKING FINAL — Superpixels no Agriculture-Vision 2021")
    if n_sp_target:
        print(f"Filtro: n_superpixels = {n_sp_target}")
    print("(Score mais baixo = melhor desempenho)")
    print("="*80)
    print(display_df.to_string(index=False))
    print("="*80 + "\n")

    if output:
        display_df.to_csv(output, index=False)
        print(f"Ranking salvo em: {output}")

    return display_df


def compute_ranking_per_scale(results_dir: str, output_dir: str = None):
    """Gera ranking para cada n_superpixels separadamente."""
    sp_df = pd.read_csv(Path(results_dir) / "results_superpixel.csv")
    scales = sorted(sp_df["n_superpixels_target"].unique())

    print(f"\nEscalas encontradas: {scales}")
    rankings = {}
    for n_sp in scales:
        out = None
        if output_dir:
            out = str(Path(output_dir) / f"ranking_nsp{n_sp}.csv")
        rankings[n_sp] = compute_ranking(results_dir, n_sp_target=n_sp, output=out)

    return rankings


def compare_rgbn_vs_rgb(rgbn_dir: str, rgb_dir: str, output: str = None) -> pd.DataFrame:
    """
    Compara resultados RGBN vs RGB-only.
    Ablação do canal NIR.
    """
    rgbn_df = pd.read_csv(Path(rgbn_dir) / "results_miou.csv")
    rgb_df = pd.read_csv(Path(rgb_dir) / "results_miou.csv")

    rgbn_agg = rgbn_df.groupby("method")["miou"].mean().rename("miou_rgbn")
    rgb_agg = rgb_df.groupby("method")["miou"].mean().rename("miou_rgb")

    comp = pd.concat([rgbn_agg, rgb_agg], axis=1).reset_index()
    comp["delta_miou"] = (comp["miou_rgbn"] - comp["miou_rgb"]).round(4)
    comp["delta_pct"] = ((comp["delta_miou"] / comp["miou_rgb"]) * 100).round(2)
    comp = comp.sort_values("delta_miou", ascending=False)

    print("\n" + "="*60)
    print("ABLAÇÃO: RGBN vs RGB-only (impacto do canal NIR)")
    print("delta_miou > 0 = NIR ajuda; < 0 = NIR prejudica")
    print("="*60)
    print(comp.to_string(index=False))

    if output:
        comp.to_csv(output, index=False)
        print(f"\nAblação salva em: {output}")

    return comp


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", required=True)
    p.add_argument("--n_sp", type=int, default=None)
    p.add_argument("--output", default=None)
    p.add_argument("--per_scale", action="store_true")
    p.add_argument("--ablation_rgb_dir", default=None,
                   help="Pasta dos resultados RGB-only para ablação")
    args = p.parse_args()

    if args.per_scale:
        compute_ranking_per_scale(args.results_dir, args.results_dir)
    elif args.ablation_rgb_dir:
        compare_rgbn_vs_rgb(args.results_dir, args.ablation_rgb_dir, args.output)
    else:
        compute_ranking(args.results_dir, n_sp_target=args.n_sp, output=args.output)
