"""
experiments/slic_study.py
Sensibilidade do SLIC à compacidade m e ablação do NIR sem confusão de escala.

O scikit-image (≥ 0.19) reescala a imagem inteira para [0, 1] antes do SLIC e
só converte para CIELAB quando a entrada tem exatamente 3 canais. No
experimento principal o SLIC recebeu RGBN (4 canais) com m = 10: sem Lab, as
distâncias de cor ficam em [0, 1] e o termo espacial domina, aproximando o SLIC
de uma grade regular. Com entrada RGB (3 canais) o mesmo m = 10 passa a operar
em Lab — outro regime. Por isso comparar "SLIC RGBN" com "SLIC RGB" mistura o
efeito do NIR com o do espaço de cor.

Aqui as três entradas são montadas antes e passadas com convert2lab=False, de
modo que todas sofrem a mesma reescala global e a única diferença entre
"Lab" e "Lab + NIR" é o quarto canal:

  RGBN      R, G, B, NIR brutos           (igual ao experimento principal)
  Lab       L*, a*, b*
  Lab+NIR   L*, a*, b*, NIR·100/255

  m ∈ {0,003; 0,01; 0,03; 0,1; 0,3; 1; 10}, k = 500.
  Para a entrada Lab, m ≈ 0,1 equivale ao padrão m = 10 em unidades Lab.

Uso:
  python3 -m experiments.slic_study --synthetic 40
  python3 -m experiments.slic_study --real_root ~/datasets/av_sub/Agriculture-Vision-2021
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.color import rgb2lab
from skimage.segmentation import slic

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.dataset import CLASSES, CLASS_TO_IDX, N_CLASSES, build_gt_tensor  # noqa: E402
from evaluation.metrics import (assign_labels, evaluate_superpixels,  # noqa: E402
                                iou_per_class, reconstruct_prediction)
from experiments.controlled import compactness_weighted, get_tile  # noqa: E402
from methods.tier1_skimage import _relabel  # noqa: E402

INPUTS = ["RGBN", "Lab", "Lab+NIR"]
MS = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
K = 500


def build_input(tile, kind):
    if kind == "RGBN":
        return tile.image(True).astype(float)
    lab = rgb2lab(tile.rgb)
    if kind == "Lab":
        return lab
    return np.dstack([lab, tile.nir.astype(float) / 255.0 * 100.0])


def run(job):
    tile = get_tile(job)
    gt = build_gt_tensor(tile.labels, tile.valid)
    rows = []
    for kind in INPUTS:
        img = build_input(tile, kind)
        for m in MS:
            t0 = time.perf_counter()
            segs = _relabel(slic(img, n_segments=K, compactness=m, channel_axis=-1,
                                 convert2lab=False, start_label=0))
            t = time.perf_counter() - t0
            sp = evaluate_superpixels(tile.image(True), segs, tile.labels, tile.valid)
            lab = assign_labels(segs, tile.labels, tile.valid, tau=0.5)
            pred = reconstruct_prediction(segs, lab, CLASS_TO_IDX, N_CLASSES, tile.valid)
            ious = iou_per_class(pred, gt, tile.valid)
            pres = tile.present_classes
            r = {"src": job["src"], "tile": tile.img_id, "input": kind, "m": m, "k": K,
                 "time_s": t, "n_sp": sp["n_superpixels_actual"], "BR": sp["br_mean"],
                 "UE": sp["ue_mean"], "SIRS": sp["sirs"], "CO": sp["co"],
                 "CO_w": compactness_weighted(segs), "Reg": sp["reg"],
                 "mIoU_t5": float(np.nanmean(ious)),
                 "mIoUa_t5": float(np.mean([ious[CLASS_TO_IDX[c]] for c in pres])) if pres else np.nan}
            for c in CLASSES:
                r[f"iou_{c}"] = float(ious[CLASS_TO_IDX[c]]) if c in pres else np.nan
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=int, default=0)
    ap.add_argument("--real_root", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="results/controlled")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [{"src": "sintetico", "seed": s, "noise": 9.0} for s in range(args.synthetic)]
    if args.real_root:
        from demo.core import list_tile_ids
        jobs += [{"src": "real", "real_id": i, "root": args.real_root}
                 for i in list_tile_ids(args.real_root, "val")]
    final, part = out / "slic.csv", out / "slic.part.csv"
    if part.exists():
        done = set(pd.read_csv(part)["tile"])
        jobs = [j for j in jobs
                if (j.get("real_id") or f"sint-{j['seed']:03d}") not in done]
    print(f"slic: {len(jobs)} tiles a fazer", flush=True)
    cols = None
    t0 = time.time()
    with Pool(args.workers) as p:
        for i, res in enumerate(p.imap_unordered(run, jobs), 1):
            df = pd.DataFrame(res)
            if part.exists():
                cols = cols or list(pd.read_csv(part, nrows=0).columns)
                df = df.reindex(columns=cols)
            df.to_csv(part, mode="a", header=not part.exists(), index=False)
            if i % 20 == 0:
                print(f"  slic: {i}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    df = pd.read_csv(part)
    df.to_csv(final, index=False)
    part.unlink()
    print(f"slic: {len(df)} linhas em {time.time() - t0:.0f}s")

if __name__ == "__main__":
    main()
