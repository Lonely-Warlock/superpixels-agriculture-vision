"""
run_experiment.py
Script principal: roda todos os métodos de superpixel configurados
sobre o Agriculture-Vision 2021 e salva os resultados em CSV.

Uso:
    python run_experiment.py --config config.yaml
    python run_experiment.py --config config.yaml --n_superpixels 500 --max_images 50
    python run_experiment.py --config config.yaml --methods SLIC DISF RSS
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Garante saída UTF-8 no Windows (cp1252 não suporta os símbolos usados abaixo).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import yaml
from tqdm import tqdm

# ── Módulos locais ──────────────────────────────────────────────
from data import AgricultureVisionDataset, CLASSES, CLASS_TO_IDX, N_CLASSES, build_gt_tensor
from methods import get_method, list_methods
from methods.tier2_binary import set_benchmark_root
from evaluation import (
    assign_labels, reconstruct_prediction,
    iou_per_class, miou,
    evaluate_superpixels,
)


# ─────────────────────────────────────────────────────────────────
# Argparse
# ─────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="TCC2 — Superpixel Benchmark no Agriculture-Vision")
    p.add_argument("--config", default="config.yaml", help="Caminho para config.yaml")
    p.add_argument("--n_superpixels", type=int, nargs="+",
                   help="Sobrescreve n_superpixels do config (ex: --n_superpixels 200 500 1000)")
    p.add_argument("--methods", nargs="+",
                   help="Sobrescreve lista de métodos (ex: --methods SLIC DISF RSS)")
    p.add_argument("--max_images", type=int, default=None,
                   help="Limitar número de imagens (debug)")
    p.add_argument("--tau", type=float, default=None,
                   help="Threshold de cobertura para atribuição multi-label")
    p.add_argument("--rgb_only", action="store_true",
                   help="Usar apenas canais RGB (sem NIR)")
    p.add_argument("--resume", action="store_true",
                   help="Retomar de onde parou (padrão: automático se CSV existir)")
    p.add_argument("--dry_run", action="store_true",
                   help="Testar configuração sem rodar segmentação")
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────
# Carregar config
# ─────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    return cfg


# ─────────────────────────────────────────────────────────────────
# Loop principal de experimento
# ─────────────────────────────────────────────────────────────────

def run_experiment(cfg: dict, args):
    # Sobrescrever cfg com argumentos CLI
    if args.n_superpixels:
        cfg["n_superpixels"] = args.n_superpixels
    if args.methods:
        cfg["methods"] = args.methods
    if args.max_images is not None:
        cfg["max_images"] = args.max_images
    if args.tau is not None:
        cfg["coverage_threshold"] = args.tau

    # Configurar benchmark root para métodos Tier 2/3
    set_benchmark_root(cfg.get("benchmark_root", "extern/superpixel-benchmark"))

    # Canais
    channels = cfg.get("channels_rgb", [0, 1, 2]) if args.rgb_only else cfg.get("channels_rgbn", [0, 1, 2, 3])
    suffix = "rgb" if args.rgb_only else "rgbn"

    # Dataset
    print(f"\n{'='*60}")
    print(f"Dataset:  {cfg['dataset_root']}")
    print(f"Split:    {cfg['split']}")
    print(f"Canais:   {channels} ({'RGB' if args.rgb_only else 'RGBN'})")
    print(f"Métodos:  {cfg['methods']}")
    print(f"n_sp:     {cfg['n_superpixels']}")
    print(f"tau:      {cfg['coverage_threshold']}")
    print(f"{'='*60}\n")

    dataset = AgricultureVisionDataset(
        root=cfg["dataset_root"],
        split=cfg["split"],
        channels=channels,
        max_images=cfg.get("max_images"),
    )
    print(f"Total de imagens no split '{cfg['split']}': {len(dataset)}")

    # Lookup O(1) de img_id -> índice no dataset (evita .index() O(n) no loop)
    id_to_idx = {img_id: i for i, img_id in enumerate(dataset.img_ids)}

    if args.dry_run:
        print("\n[dry_run] Configuração OK. Saindo.")
        return

    # Preparar output
    out_dir = Path(cfg["output_dir"]) / suffix
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV principal de resultados
    csv_path = out_dir / "results_superpixel.csv"
    miou_csv_path = out_dir / "results_miou.csv"

    sp_fieldnames = [
        "method", "n_superpixels_target", "img_id",
        "n_superpixels_actual", "br_mean", "ue_mean", "sirs", "co", "reg",
        "time_s",
    ] + [f"br_{cls}" for cls in CLASSES] + [f"ue_{cls}" for cls in CLASSES]

    miou_fieldnames = [
        "method", "n_superpixels_target", "tau", "img_id",
        "miou",
    ] + [f"iou_{cls}" for cls in CLASSES] + ["iou_background"]

    # ── Modo resume: carregar combinações já processadas ─────────
    done: set[tuple] = set()
    resume_mode = csv_path.exists() and csv_path.stat().st_size > 0
    if resume_mode:
        import pandas as pd
        try:
            existing = pd.read_csv(csv_path, usecols=["method", "n_superpixels_target", "img_id"])
            for _, row in existing.iterrows():
                done.add((row["method"], int(row["n_superpixels_target"]), row["img_id"]))
            print(f"[resume] {len(done)} combinações já processadas — pulando.")
        except Exception as e:
            print(f"[resume] Não foi possível ler CSV existente ({e}). Começando do zero.")
            resume_mode = False

    # Abrir CSVs em modo append (resume) ou write (novo)
    file_mode = "a" if resume_mode else "w"

    # ── Loop sobre métodos e escalas ────────────────────────────
    with open(csv_path, file_mode, newline="") as sp_f, \
         open(miou_csv_path, file_mode, newline="") as miou_f:

        sp_writer = csv.DictWriter(sp_f, fieldnames=sp_fieldnames)
        miou_writer = csv.DictWriter(miou_f, fieldnames=miou_fieldnames)
        if not resume_mode:
            sp_writer.writeheader()
            miou_writer.writeheader()

        for method_name in cfg["methods"]:
            method_params = cfg.get("method_params", {}).get(method_name, {})

            # ── Subamostragem para métodos computacionalmente caros ──
            # Alguns métodos (ex: Quickshift) custam segundos por imagem
            # em 512×512, tornando o dataset completo (18.334 imgs × 3
            # escalas) inviável em tempo hábil. Para esses métodos,
            # processa-se apenas uma subamostra fixa e determinística
            # (mesma seed entre escalas, para comparabilidade), e essa
            # decisão é registrada explicitamente no log e no artigo.
            slow_sample_cfg = cfg.get("slow_methods_sample_size", {})
            sample_size = slow_sample_cfg.get(method_name)

            if sample_size is not None and sample_size < len(dataset):
                rng = np.random.default_rng(cfg.get("seed", 42))
                sampled_idx = rng.choice(len(dataset), size=sample_size, replace=False)
                sampled_idx.sort()
                method_img_ids = [dataset.img_ids[i] for i in sampled_idx]
                print(f"\n[amostragem] {method_name}: usando {sample_size}/{len(dataset)} "
                      f"imagens (seed={cfg.get('seed', 42)}) — método computacionalmente caro.")
            else:
                method_img_ids = dataset.img_ids

            for n_sp in cfg["n_superpixels"]:
                print(f"\n▶ {method_name} | n_sp={n_sp}")

                try:
                    method = get_method(method_name, n_superpixels=n_sp, params=method_params)
                except Exception as e:
                    print(f"  ✗ Erro ao instanciar {method_name}: {e}")
                    continue

                # Barra de progresso por imagem (sobre a amostra, se aplicável)
                pbar = tqdm(method_img_ids, desc=f"  {method_name}", unit="img",
                            ncols=80, leave=False)

                sp_metrics_accum = []
                miou_accum = []

                for img_id in pbar:
                    # Pular se já processado (modo resume) — checagem ANTES
                    # de carregar a imagem do disco, evitando I/O desnecessário
                    if (method_name, n_sp, img_id) in done:
                        continue

                    idx = id_to_idx[img_id]
                    sample = dataset[idx]

                    image = sample["image"]
                    labels = sample["labels"]
                    valid = sample["valid"]

                    # ── Segmentação ──────────────────────────────
                    t0 = time.perf_counter()
                    try:
                        segments = method.segment(image)
                    except Exception as e:
                        tqdm.write(f"    ✗ {img_id}: {e}")
                        continue
                    elapsed = time.perf_counter() - t0

                    # ── Métricas de superpixel ───────────────────
                    sp_eval = evaluate_superpixels(image, segments, labels, valid)

                    sp_row = {
                        "method": method_name,
                        "n_superpixels_target": n_sp,
                        "img_id": img_id,
                        "n_superpixels_actual": sp_eval["n_superpixels_actual"],
                        "br_mean": round(sp_eval["br_mean"], 5),
                        "ue_mean": round(sp_eval["ue_mean"], 5),
                        "sirs": round(sp_eval["sirs"], 5),
                        "co": round(sp_eval["co"], 5),
                        "reg": round(sp_eval["reg"], 2),
                        "time_s": round(elapsed, 4),
                    }
                    for cls in CLASSES:
                        sp_row[f"br_{cls}"] = round(sp_eval["br_per_class"].get(cls, np.nan), 5)
                        sp_row[f"ue_{cls}"] = round(sp_eval["ue_per_class"].get(cls, np.nan), 5)

                    sp_writer.writerow(sp_row)
                    sp_metrics_accum.append(sp_eval)

                    # ── mIoU ─────────────────────────────────────
                    tau = cfg["coverage_threshold"]
                    sp_labels = assign_labels(segments, labels, valid, tau=tau)
                    gt_tensor = build_gt_tensor(labels, valid)
                    pred_tensor = reconstruct_prediction(
                        segments, sp_labels, CLASS_TO_IDX, N_CLASSES, valid
                    )
                    ious = iou_per_class(pred_tensor, gt_tensor, valid)
                    miou_val = float(np.nanmean(ious))

                    miou_row = {
                        "method": method_name,
                        "n_superpixels_target": n_sp,
                        "tau": tau,
                        "img_id": img_id,
                        "miou": round(miou_val, 5),
                        "iou_background": round(float(ious[0]), 5) if not np.isnan(ious[0]) else "",
                    }
                    for i, cls in enumerate(CLASSES):
                        val = ious[i + 1]
                        miou_row[f"iou_{cls}"] = round(float(val), 5) if not np.isnan(val) else ""
                    miou_writer.writerow(miou_row)
                    miou_accum.append(miou_val)

                    pbar.set_postfix(mIoU=f"{miou_val:.3f}", t=f"{elapsed:.2f}s")

                pbar.close()

                # Sumário por método/escala
                if sp_metrics_accum:
                    br_vals  = [m["br_mean"] for m in sp_metrics_accum if not np.isnan(m["br_mean"])]
                    ue_vals  = [m["ue_mean"] for m in sp_metrics_accum if not np.isnan(m["ue_mean"])]
                    sirs_vals = [m["sirs"] for m in sp_metrics_accum]
                    print(
                        f"  ✓ Média — BR: {np.mean(br_vals):.4f}  "
                        f"UE: {np.mean(ue_vals):.4f}  "
                        f"SIRS: {np.mean(sirs_vals):.4f}  "
                        f"mIoU: {np.mean(miou_accum):.4f}"
                    )

    print(f"\n{'='*60}")
    print(f"Resultados salvos em:")
    print(f"  {csv_path}")
    print(f"  {miou_csv_path}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)
    run_experiment(cfg, args)
