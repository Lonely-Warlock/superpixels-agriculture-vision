"""
experiments/controlled.py
Experimento complementar controlado sobre tiles sintéticos com gabarito.

Sub-experimentos (cada um grava um CSV em results/controlled/):
  E1  escala       10 métodos × k ∈ {200, 500, 1000} × N tiles, entrada RGBN
                   (mesmo protocolo do experimento real). Inclui SNIC real,
                   compacidade ponderada por área e mIoU em τ ∈ {0,3; 0,5; 0,7}.
  E2  nir          SLIC, SNIC e Watershed com entrada só RGB (o par RGBN vem do E1).
  E3  ruido        10 métodos × σ ∈ {0, 15, 30, 45} × k = 500.
  R1  real         10 métodos × k = 500 sobre tiles reais do Agriculture-Vision
                   (subamostra estratificada por classe), entrada RGBN.
  R2  real_nir     SNIC e Watershed com entrada só RGB nos mesmos tiles reais.

Uso:
  python3 -m experiments.controlled --tiles 40 --noise_tiles 15 --workers 2
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import CLASSES, CLASS_TO_IDX, N_CLASSES, build_gt_tensor  # noqa: E402
from demo.core import METHODS, available_methods, segment  # noqa: E402
from evaluation.metrics import (assign_labels, evaluate_superpixels,  # noqa: E402
                                iou_per_class, reconstruct_prediction)
from experiments.synthetic import make_tile  # noqa: E402

KS = [200, 500, 1000]
BASE_COLS = ["exp", "tile", "method", "k", "input", "noise", "time_s", "n_sp", "BR", "UE",
             "SIRS", "CO", "CO_w", "Reg", "classes",
             "mIoU_t3", "mIoUa_t3", "mIoU_t5", "mIoUa_t5", "mIoU_t7", "mIoUa_t7"]
COLUMNS = BASE_COLS + [f"iou_{c}" for c in CLASSES] + [f"br_{c}" for c in CLASSES] + ["error"]
TAUS = [0.3, 0.5, 0.7]
NOISES = [0.0, 15.0, 30.0, 45.0]
NIR_METHODS = ["SLIC", "SNIC", "Watershed"]


def compactness_weighted(segments: np.ndarray) -> float:
    """Compacidade de Schick et al. (2012): quociente isoperimétrico de cada
    superpixel ponderado pela sua área, com perímetro contado em arestas de
    pixel (4-vizinhança). Fica em [0, 1] por construção."""
    s = segments
    H, W = s.shape
    n = int(s.max()) + 1
    area = np.bincount(s.ravel(), minlength=n).astype(float)
    per = np.zeros(n)
    # arestas internas entre rótulos diferentes contam para os dois lados
    dv = s[1:, :] != s[:-1, :]
    dh = s[:, 1:] != s[:, :-1]
    for a, b in ((s[1:, :][dv], s[:-1, :][dv]), (s[:, 1:][dh], s[:, :-1][dh])):
        per += np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    # arestas na borda da imagem
    for edge in (s[0, :], s[-1, :], s[:, 0], s[:, -1]):
        per += np.bincount(edge, minlength=n)
    ok = per > 0
    q = np.zeros(n)
    # em grade de pixels o perímetro de um disco tende a 4·d (métrica L1),
    # então normaliza pelo quadrado (16·A/P² = 1 para quadrados).
    q[ok] = np.minimum(1.0, 16.0 * area[ok] / per[ok] ** 2)
    return float((q * area).sum() / area.sum())


def get_tile(job: dict):
    if job.get("real_id"):
        from demo.core import load_tile
        return load_tile(job["root"], "val", job["real_id"])
    return make_tile(job["seed"], noise=job["noise"])


def run_job(job: dict) -> list[dict]:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    tile = get_tile(job)
    eval_img = tile.image(True)                       # SIRS sempre sobre RGBN
    seg_img = tile.image(job["input"] == "RGBN")
    gt = build_gt_tensor(tile.labels, tile.valid)
    rows = []
    for method in job["methods"]:
        for k in job["ks"]:
            try:
                segs, t = segment(method, seg_img, k)
            except Exception as exc:                  # registra e segue
                rows.append({"exp": job["exp"], "tile": tile.img_id, "method": method,
                             "k": k, "error": repr(exc)[:200]})
                continue
            sp = evaluate_superpixels(eval_img, segs, tile.labels, tile.valid)
            r = {"exp": job["exp"], "tile": tile.img_id, "method": method, "k": k,
                 "input": job["input"], "noise": job["noise"], "time_s": t,
                 "n_sp": sp["n_superpixels_actual"], "BR": sp["br_mean"],
                 "UE": sp["ue_mean"], "SIRS": sp["sirs"], "CO": sp["co"],
                 "CO_w": compactness_weighted(segs), "Reg": sp["reg"],
                 "classes": "|".join(tile.present_classes)}
            for tau in TAUS:
                lab = assign_labels(segs, tile.labels, tile.valid, tau=tau)
                pred = reconstruct_prediction(segs, lab, CLASS_TO_IDX, N_CLASSES, tile.valid)
                ious = iou_per_class(pred, gt, tile.valid)
                anom = [ious[CLASS_TO_IDX[c]] for c in tile.present_classes]
                tag = f"{int(tau * 10):d}"
                r[f"mIoU_t{tag}"] = float(np.nanmean(ious))          # com fundo (protocolo)
                r[f"mIoUa_t{tag}"] = float(np.mean(anom)) if anom else np.nan
                if tau == 0.5:
                    for c in CLASSES:
                        present = c in tile.present_classes
                        r[f"iou_{c}"] = float(ious[CLASS_TO_IDX[c]]) if present else np.nan
                        r[f"br_{c}"] = sp["br_per_class"].get(c, np.nan) if present else np.nan
            rows.append(r)
    return rows


def build_jobs(n_tiles: int, n_noise: int, methods: list[str]) -> dict[str, list[dict]]:
    jobs = {"escala": [], "nir": [], "ruido": []}
    for s in range(n_tiles):
        # um job por (tile, método) equilibra a carga entre processos
        for m in methods:
            jobs["escala"].append({"exp": "escala", "seed": s, "noise": 9.0,
                                   "input": "RGBN", "methods": [m], "ks": KS})
        jobs["nir"].append({"exp": "nir", "seed": s, "noise": 9.0, "input": "RGB",
                            "methods": [m for m in NIR_METHODS if m in methods], "ks": KS})
    for s in range(n_noise):
        for sigma in NOISES:
            for m in methods:
                jobs["ruido"].append({"exp": "ruido", "seed": 1000 + s, "noise": sigma,
                                      "input": "RGBN", "methods": [m], "ks": [500]})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=int, default=40)
    ap.add_argument("--noise_tiles", type=int, default=15)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/controlled")
    ap.add_argument("--only", nargs="*", default=None, help="escala nir ruido real real_nir")
    ap.add_argument("--real_root", default=None,
                    help="raiz do Agriculture-Vision (com val/) para R1 e R2")
    args = ap.parse_args()

    methods = available_methods()
    missing = [m for m in METHODS if m not in methods]
    print(f"Métodos: {methods}" + (f"  (indisponíveis: {missing})" if missing else ""))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_jobs = build_jobs(args.tiles, args.noise_tiles, methods)
    if args.real_root:
        from demo.core import list_tile_ids
        ids = list_tile_ids(args.real_root, "val")
        all_jobs["real"] = [{"exp": "real", "real_id": i, "root": args.real_root, "noise": 0.0,
                             "input": "RGBN", "methods": [m], "ks": [500]}
                            for i in ids for m in methods]
        all_jobs["real_nir"] = [{"exp": "real_nir", "real_id": i, "root": args.real_root,
                                 "noise": 0.0, "input": "RGB",
                                 "methods": ["SNIC", "Watershed"], "ks": [500]} for i in ids]
    for name, jobs in all_jobs.items():
        if args.only and name not in args.only:
            continue
        final = out / f"{name}.csv"
        part = out / f"{name}.part.csv"
        if final.exists():
            print(f"{name}: já existe ({final}), pulando")
            continue
        # retomada: pula jobs cujo (tile, método) já está no arquivo parcial
        done = set()
        if part.exists():
            prev = pd.read_csv(part)
            done = set(zip(prev["tile"], prev["method"], prev["exp"]))
        def key(j):
            tid = j.get("real_id") or f"sint-{j['seed']:03d}"
            return all((tid, m, j["exp"]) in done for m in j["methods"])
        todo = [j for j in jobs if not key(j)]
        print(f"{name}: {len(todo)}/{len(jobs)} jobs a fazer", flush=True)
        t0 = time.time()
        with Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(run_job, todo), 1):
                if res:
                    pd.DataFrame(res).reindex(columns=COLUMNS).to_csv(part, mode="a", header=not part.exists(),
                                             index=False)
                if i % max(1, len(todo) // 20) == 0:
                    print(f"  {name}: {i}/{len(todo)}  ({time.time() - t0:.0f}s)", flush=True)
        df = pd.read_csv(part)
        df.to_csv(final, index=False)
        part.unlink()
        print(f"{name}: {len(df)} linhas em {time.time() - t0:.0f}s -> {final}")

if __name__ == "__main__":
    main()
