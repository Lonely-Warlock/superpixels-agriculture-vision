"""
experiments/tables.py
Tabelas LaTeX do artigo geradas direto dos CSVs (evita digitar números à mão).

Uso:
  python3 -m experiments.tables --out <pasta>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.analysis_real import load, stability

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results/controlled"


def f(x, nd=3):
    if pd.isna(x):
        return "--"
    return f"{x:.{nd}f}".replace(".", ",")


def bold_best(series, higher, nd=3):
    best = series.max() if higher else series.min()
    return {k: (r"\textbf{" + f(v, nd) + "}" if np.isclose(v, best) else f(v, nd))
            for k, v in series.items()}


def tab_real(out):
    df = pd.read_csv(RES / "real.csv")
    g = df.groupby("method")
    t = g[["BR", "UE", "SIRS", "CO", "CO_w", "Reg", "mIoU_t5", "mIoUa_t5", "time_s"]].mean()
    t = t.sort_values("mIoUa_t5", ascending=False)
    cols = {"BR": True, "UE": False, "SIRS": True, "CO_w": True, "Reg": False,
            "mIoU_t5": True, "mIoUa_t5": True}
    fmt = {c: bold_best(t[c], h, 1 if c == "Reg" else 3) for c, h in cols.items()}
    lines = []
    for m, r in t.iterrows():
        lines.append(" & ".join([m, fmt["BR"][m], fmt["UE"][m], fmt["SIRS"][m],
                                 f(r.CO), fmt["CO_w"][m], fmt["Reg"][m],
                                 fmt["mIoU_t5"][m], fmt["mIoUa_t5"][m],
                                 f(r.time_s, 2)]) + r" \\")
    n = df.tile.nunique()
    body = "\n".join(lines)
    (out / "tab_real.tex").write_text(rf"""\begin{{table}}[!htb]
\centering
\caption{{Subamostra real estratificada ({n} tiles, $k = 500$, $\tau = 0{{,}}5$),
ordenada pelo mIoU das anomalias. CO é a compacidade da implementação
original; CO$_w$ é a compacidade ponderada por área (Seção~\ref{{sec:co}}).
Tempo em segundos por tile, medido num contêiner de 2 núcleos.}}
\label{{tab:real}}
\setlength{{\tabcolsep}}{{3.2pt}}
\footnotesize
\begin{{tabular}}{{lrrrrrrrrr}}
\toprule
\textbf{{Método}} & \textbf{{BR}}$\uparrow$ & \textbf{{UE}}$\downarrow$ & \textbf{{SIRS}}$\uparrow$ & \textbf{{CO}} & \textbf{{CO$_w$}}$\uparrow$ & \textbf{{Reg}}$\downarrow$ & \textbf{{mIoU}}$\uparrow$ & \textbf{{mIoU-a}}$\uparrow$ & \textbf{{Tempo}} \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")
    return t


def tab_stability(out):
    st = stability(load())
    lines = []
    for _, r in st.iterrows():
        lines.append(f"{r['sem']} & {r.top3} & {r.ultimo} & {f(r.kendall_tau, 2)} \\\\")
    body = "\n".join(lines)
    (out / "tab_estab.tex").write_text(rf"""\begin{{table}}[!htb]
\centering
\caption{{Estabilidade do ranking do experimento principal ao retirar uma
métrica do Score SP. $\tau_K$ é a correlação de Kendall entre o Score
Final resultante e o original.}}
\label{{tab:estab}}
\footnotesize
\begin{{tabular}}{{llll}}
\toprule
\textbf{{Métrica retirada}} & \textbf{{Três primeiros}} & \textbf{{Último}} & $\tau_K$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def tab_tau(out):
    df = pd.read_csv(RES / "real.csv")
    t = df.groupby("method")[["mIoUa_t3", "mIoUa_t5", "mIoUa_t7"]].mean()
    t = t.sort_values("mIoUa_t5", ascending=False)
    r = t.rank(ascending=False, method="min").astype(int)
    lines = [f"{m} & {f(a)} ({r.loc[m, 'mIoUa_t3']}) & {f(b)} ({r.loc[m, 'mIoUa_t5']}) & "
             f"{f(c)} ({r.loc[m, 'mIoUa_t7']}) \\\\"
             for m, (a, b, c) in t.iterrows()]
    body = "\n".join(lines)
    (out / "tab_tau.tex").write_text(rf"""\begin{{table}}[!htb]
\centering
\caption{{mIoU das anomalias na subamostra real para três limiares de
cobertura $\tau$ ($k = 500$). Entre parênteses, a posição do método em
cada coluna.}}
\label{{tab:tau}}
\footnotesize
\begin{{tabular}}{{lccc}}
\toprule
\textbf{{Método}} & $\tau = 0{{,}}3$ & $\tau = 0{{,}}5$ & $\tau = 0{{,}}7$ \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def tab_scale(out):
    df = pd.read_csv(RES / "escala.csv")
    t = df.pivot_table(index="method", columns="k", values="mIoUa_t5", aggfunc="mean")
    b = df.pivot_table(index="method", columns="k", values="BR", aggfunc="mean")
    t = t.sort_values(500, ascending=False)
    lines = [f"{m} & " + " & ".join(f(b.loc[m, k]) for k in (200, 500, 1000)) + " & "
             + " & ".join(f(t.loc[m, k]) for k in (200, 500, 1000)) + r" \\" for m in t.index]
    body = "\n".join(lines)
    (out / "tab_escala.tex").write_text(rf"""\begin{{table}}[!htb]
\centering
\caption{{Experimento controlado (40 tiles sintéticos): BR e mIoU das
anomalias por escala. Com $k = 1000$ o SEEDS produz no máximo 441
superpixels, o mesmo número que com $k = 500$.}}
\label{{tab:escala}}
\footnotesize
\begin{{tabular}}{{lcccccc}}
\toprule
& \multicolumn{{3}}{{c}}{{\textbf{{BR}}$\uparrow$}} & \multicolumn{{3}}{{c}}{{\textbf{{mIoU-a}}$\uparrow$}} \\
\cmidrule(lr){{2-4}}\cmidrule(lr){{5-7}}
\textbf{{Método}} & 200 & 500 & 1000 & 200 & 500 & 1000 \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
""")


def snic_vs_slic(df):
    a = df[df.method == "SNIC"].set_index("tile")
    out = {}
    for m in ["SLIC", "GRID"]:
        b = df[df.method == m].set_index("tile")
        common = a.index.intersection(b.index)
        d = a.loc[common, "mIoUa_t5"] - b.loc[common, "mIoUa_t5"]
        out[m] = (d.mean(), wilcoxon(d).pvalue, (d > 0).mean(), len(d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tab_stability(out)
    if (RES / "real.csv").exists():
        print(tab_real(out).round(3))
        tab_tau(out)
        print(snic_vs_slic(pd.read_csv(RES / "real.csv")))
    if (RES / "escala.csv").exists():
        tab_scale(out)


if __name__ == "__main__":
    main()
