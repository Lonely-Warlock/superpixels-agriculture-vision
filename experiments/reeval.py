"""
experiments/reeval.py — reavaliação (oráculo) de métodos numa lista fixa de tiles.

Usado na correção do artigo: SLIC corrigido, SNIC real (pysnic) e os demais
métodos nos mesmos 500 tiles do val do experimento com classificador, com o
mesmo protocolo do experimento principal (métricas de superpixel + mIoU por
imagem com cobertura >= tau). Gera results_superpixel.csv e results_miou.csv
no formato de run_experiment.py, em blocos resumíveis.

Uso:
    python -m experiments.reeval --root DATASET --ids ids.txt --out DIR \
        --methods SLIC SNIC ... --k 500 --workers 2 [--budget 150]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.dataset import (CLASSES, CLASS_TO_IDX, N_CLASSES,  # noqa: E402
                          AgricultureVisionDataset, build_gt_tensor)
from evaluation.metrics import (assign_labels, evaluate_superpixels,  # noqa: E402
                                iou_per_class, reconstruct_prediction)

_G: dict = {}


def _init(root, ids, methods, k, params, bench):
    from methods import get_method, tier3_imscience
    if bench:
        tier3_imscience.set_benchmark_root(bench)
    ds = AgricultureVisionDataset(root, split="val")
    ds.img_ids = ids
    _G.update(ds=ds, methods=methods, k=k, params=params, get_method=get_method)


def _work(i):
    s = _G["ds"][i]
    image, labels, valid, img_id = s["image"], s["labels"], s["valid"], s["img_id"]
    gt = build_gt_tensor(labels, valid)
    sp_rows, mi_rows = [], []
    for m in _G["methods"]:
        t0 = time.perf_counter()
        seg = _G["get_method"](m, _G["k"], _G["params"].get(m, {})).segment(image)
        dt = time.perf_counter() - t0
        ev = evaluate_superpixels(image, seg, labels, valid)
        sp_rows.append({"method": m, "n_superpixels_target": _G["k"], "img_id": img_id,
                        "n_superpixels_actual": ev["n_superpixels_actual"],
                        "br_mean": ev["br_mean"], "ue_mean": ev["ue_mean"],
                        "sirs": ev["sirs"], "co": ev["co"], "reg": ev["reg"],
                        "time_s": dt})
        lab = assign_labels(seg, labels, valid, tau=0.5)
        pred = reconstruct_prediction(seg, lab, CLASS_TO_IDX, N_CLASSES, valid)
        ious = iou_per_class(pred, gt, valid)
        r = {"method": m, "n_superpixels_target": _G["k"], "tau": 0.5, "img_id": img_id,
             "miou": float(np.nanmean(ious)), "iou_background": ious[0]}
        for j, c in enumerate(CLASSES):
            r[f"iou_{c}"] = ious[j + 1]
        mi_rows.append(r)
    return sp_rows, mi_rows


def run(a):
    import multiprocessing as mp
    params = yaml.safe_load(open(ROOT / "config.yaml")).get("method_params", {})
    params.pop("SLIC", None)  # SLIC corrigido usa os padrões da classe (Lab, m = 10)
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    out = Path(a.out)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    blocks = [list(range(i, min(i + a.shard, len(ids)))) for i in range(0, len(ids), a.shard)]
    todo = [b for b, _ in enumerate(blocks) if not (out / "parts" / f"sp_{b:04d}.csv").exists()]
    t0 = time.perf_counter()
    if todo:
        with mp.get_context("fork").Pool(a.workers, _init,
                                          (a.root, ids, a.methods, a.k, params, a.bench)) as pool:
            for b in todo:
                if a.budget and time.perf_counter() - t0 > a.budget:
                    break
                res = pool.map(_work, blocks[b], chunksize=1)
                sp = pd.DataFrame([r for x in res for r in x[0]])
                mi = pd.DataFrame([r for x in res for r in x[1]])
                mi.to_csv(out / "parts" / f"mi_{b:04d}.csv", index=False)
                sp.to_csv(out / "parts" / f"sp_{b:04d}.csv", index=False)
                print(f"bloco {b + 1}/{len(blocks)} {time.perf_counter() - t0:.0f}s", flush=True)
    done = len(list((out / "parts").glob("sp_*.csv")))
    if done == len(blocks):
        for kind, name in (("sp", "results_superpixel.csv"), ("mi", "results_miou.csv")):
            pd.concat([pd.read_csv(f) for f in sorted((out / "parts").glob(f"{kind}_*.csv"))]
                      ).to_csv(out / name, index=False)
        print("COMPLETO")
    else:
        print(f"PARCIAL {done}/{len(blocks)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--ids", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument("--k", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--shard", type=int, default=10)
    p.add_argument("--budget", type=float, default=0)
    p.add_argument("--bench", default="")
    run(p.parse_args())
