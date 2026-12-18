"""Refaz o SLIC (agora SLICO em Lab) e o SLICO com Lab+NIR nos experimentos
complementares (subamostra real, tiles sintéticos e ruído), substituindo as
linhas do SLIC v4. Grava em results/controlled_v7/."""
import sys
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from experiments.controlled import COLUMNS, KS, NOISES, run_job  # noqa: E402
from demo.core import list_tile_ids  # noqa: E402

ROOT = "/root/datasets/av_sub/Agriculture-Vision-2021"
OUT = Path("results/controlled_v7"); OUT.mkdir(parents=True, exist_ok=True)
ids = list_tile_ids(ROOT, "val")
jobs = {
 "real": [{"exp": "real", "real_id": i, "root": ROOT, "noise": 0.0, "input": "RGBN",
           "methods": ["SLIC", "SLIC_LabNIR"], "ks": [500]} for i in ids],
 "escala": [{"exp": "escala", "seed": s, "noise": 9.0, "input": "RGBN",
             "methods": ["SLIC", "SLIC_LabNIR"], "ks": KS} for s in range(40)],
 "ruido": [{"exp": "ruido", "seed": 1000 + s, "noise": sg, "input": "RGBN",
            "methods": ["SLIC"], "ks": [500]} for s in range(15) for sg in NOISES],
}
for name, js in jobs.items():
    with Pool(2) as p:
        rows = [r for res in p.imap_unordered(run_job, js) for r in res]
    new = pd.DataFrame(rows).reindex(columns=COLUMNS)
    old = pd.read_csv(f"results/controlled/{name}.csv")
    old["method"] = old["method"].replace({"SLIC": "SLIC_v4"})
    pd.concat([old, new]).to_csv(OUT / f"{name}.csv", index=False)
    print(name, len(new), "linhas novas; erros:", new["error"].notna().sum(), flush=True)
