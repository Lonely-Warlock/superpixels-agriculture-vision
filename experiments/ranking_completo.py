"""
experiments/ranking_completo.py — ranking do experimento principal no conjunto
completo, com SLIC (SLICO), SNIC (pysnic) e Quickshift refeitos nas 18.334
imagens do val e k ∈ {200, 500, 1000}.

Os outros métodos vêm de demo/data/ranking_final.csv (médias sobre imagens e
escalas do experimento principal). Os métodos refeitos são lidos dos CSVs por
imagem (results_superpixel.csv / results_miou.csv, um par por método e k).

Uso:
    python -m experiments.ranking_completo --dir RESULTADOS --out demo/data/ranking_final.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KS = [200, 500, 1000]
CLASSES = ["double_plant", "drydown", "endrow", "nutrient_deficiency", "planter_skip",
           "storm_damage", "water", "waterway", "weed_cluster"]
HIGHER = {"BR": True, "UE": False, "SIRS": True, "CO": True, "Reg": False, "mIoU": True}


def load_method(d: Path, m: str):
    sp, mi = [], []
    for k in KS:
        fs, fm = d / f"{m}_k{k}_superpixel.csv.gz", d / f"{m}_k{k}_miou.csv.gz"
        if not (fs.exists() and fm.exists()):
            return None
        sp.append(pd.read_csv(fs)); mi.append(pd.read_csv(fm))
    sp, mi = pd.concat(sp), pd.concat(mi)
    mi["miou_a"] = mi[[f"iou_{c}" for c in CLASSES]].mean(axis=1, skipna=True)
    per_k = {k: {"BR": g.br_mean.mean(), "UE": g.ue_mean.mean(), "SIRS": g.sirs.mean(),
                 "CO": g.co.mean(), "Reg": g.reg.mean(), "n": g.n_superpixels_actual.mean(),
                 "tempo_s": g.time_s.mean(), "imagens": g.img_id.nunique()}
             for k, g in sp.groupby("n_superpixels_target")}
    for k, g in mi.groupby("n_superpixels_target"):
        per_k[k].update(mIoU=g.miou.mean(), mIoU_a=g.miou_a.mean())
    row = {c: np.mean([per_k[k][c] for k in KS]) for c in per_k[KS[0]]}
    row["imagens"] = int(min(per_k[k]["imagens"] for k in KS))
    return row, per_k


def rank_table(df: pd.DataFrame) -> pd.DataFrame:
    co = df["CO"].clip(upper=1.0)  # CO > 1 é artefato; limita em 1 para o posto
    r = pd.DataFrame({m: (co if m == "CO" else df[m]).rank(ascending=not HIGHER[m], method="min")
                      for m in HIGHER})
    df = df.copy()
    df["Score SP"] = r[["BR", "UE", "SIRS", "CO", "Reg"]].mean(axis=1)
    df["Score final"] = (df["Score SP"] + r["mIoU"]) / 2
    df = df.sort_values(["Score final", "mIoU"], ascending=[True, False])
    df.insert(0, "Posição", range(1, len(df) + 1))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--base", default=str(ROOT / "demo/data/ranking_banca_v4.csv"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--perk", default=None, help="CSV com as médias por k dos métodos refeitos")
    a = ap.parse_args()
    base = pd.read_csv(a.base).set_index("Método")
    rows, perk = {}, []
    for m in ["SLIC", "SNIC", "Quickshift"]:
        res = load_method(Path(a.dir), m)
        if res is None:
            print(f"{m}: incompleto, mantido o valor anterior")
            continue
        row, pk = res
        rows[m] = row
        for k, v in pk.items():
            perk.append({"Método": m, "k": k, **v})
    df = base[["BR", "UE", "SIRS", "CO", "Reg", "mIoU", "tempo_s", "imagens", "nota"]].copy()
    df["mIoU-a"] = np.nan
    df["nota"] = df["nota"].fillna("")
    for m, r in rows.items():
        df.loc[m, ["BR", "UE", "SIRS", "CO", "Reg", "mIoU", "tempo_s", "imagens", "mIoU-a"]] = [
            r["BR"], r["UE"], r["SIRS"], r["CO"], r["Reg"], r["mIoU"], r["tempo_s"], r["imagens"], r["mIoU_a"]]
        df.loc[m, "nota"] = {"SLIC": "SLICO em Lab; refeito nas 18.334 imagens (dez/2026); tempo medido com 11 processos em paralelo",
                             "SNIC": "pysnic; refeito nas 18.334 imagens (dez/2026); tempo medido com 11 processos em paralelo",
                             "Quickshift": "Refeito nas 18.334 imagens (dez/2026); tempo medido com 11 processos em paralelo"}[m]
    out = rank_table(df).reset_index()
    cols = ["Posição", "Método", "BR", "UE", "SIRS", "CO", "Reg", "Score SP", "mIoU",
            "Score final", "tempo_s", "imagens", "nota"]
    out = out[cols]
    print(out.round(4).to_string(index=False))
    if a.out:
        o = out.copy()
        for c in ["BR", "UE", "SIRS", "CO", "mIoU"]:
            o[c] = o[c].round(4)
        o["Reg"] = o["Reg"].round(1); o["tempo_s"] = o["tempo_s"].round(3)
        o["Score SP"] = o["Score SP"].round(1); o["Score final"] = o["Score final"].round(1)
        o.to_csv(a.out, index=False)
    if a.perk and perk:
        pd.DataFrame(perk).to_csv(a.perk, index=False)


if __name__ == "__main__":
    main()
