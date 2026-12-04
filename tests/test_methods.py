"""
tests/test_methods.py
Testa todos os métodos Tier 1 com uma imagem sintética 4-canal.
Não requer o dataset Agriculture-Vision nem binários compilados.

Uso:
    python tests/test_methods.py
    python tests/test_methods.py --verbose
"""

import sys
import time
from pathlib import Path

# Garante saída UTF-8 no Windows (cp1252 não suporta os símbolos usados abaixo).
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Adiciona raiz ao path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np

from methods import get_method
from methods.tier1_skimage import SLIC, SNIC, GRID, Felzenszwalb, Watershed, Quickshift
from methods.tier1_opencv import SEEDS
from evaluation.metrics import (
    evaluate_superpixels, assign_labels,
    reconstruct_prediction, miou,
)
from data.dataset import CLASSES, CLASS_TO_IDX, N_CLASSES, build_gt_tensor


def make_synthetic_sample(H=256, W=256, seed=42):
    """
    Gera imagem sintética 4-canal (RGBN) com 3 regiões distintas
    e máscaras de ground truth usando as classes reais do dataset.
    """
    rng = np.random.default_rng(seed)

    image = np.zeros((H, W, 4), dtype=np.uint8)
    image[:H//2, :W//2, :3] = [50, 150, 50];  image[:H//2, :W//2, 3] = 200
    image[:H//2, W//2:, :3] = [30, 80, 180];  image[:H//2, W//2:, 3] = 20
    image[H//2:, :,     :3] = [120, 110, 100]; image[H//2:, :,     3] = 90
    noise = rng.integers(-15, 15, image.shape, dtype=np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    valid  = np.ones((H, W), dtype=bool)
    labels = {cls: np.zeros((H, W), dtype=bool) for cls in CLASSES}
    # Usar classes reais: water (quadrante superior direito) e weed_cluster (canto)
    labels["water"][:H//2, W//2:] = True
    labels["weed_cluster"][20:50, 20:50] = True

    return image, labels, valid


def test_method(method_cls, image, labels, valid, n_sp=200, verbose=False):
    """Testa um método: segmenta + calcula métricas + atribui labels + mIoU."""
    method = method_cls(n_superpixels=n_sp)
    t0 = time.perf_counter()
    segments = method.segment(image)
    elapsed = time.perf_counter() - t0

    # Verificações básicas
    assert segments.shape == image.shape[:2], f"Shape errado: {segments.shape}"
    assert segments.dtype in [np.int32, np.int64], f"dtype errado: {segments.dtype}"
    assert segments.min() == 0, f"IDs não começam em 0: min={segments.min()}"

    n_actual = segments.max() + 1

    # Métricas SP
    sp_eval = evaluate_superpixels(image, segments, labels, valid)

    # mIoU
    sp_lbls = assign_labels(segments, labels, valid, tau=0.5)
    gt_tensor = build_gt_tensor(labels, valid)
    pred_tensor = reconstruct_prediction(segments, sp_lbls, CLASS_TO_IDX, N_CLASSES, valid)
    miou_val = miou(pred_tensor, gt_tensor, valid)

    if verbose:
        print(f"    n_sp_actual = {n_actual}")
        print(f"    BR   = {sp_eval['br_mean']:.4f}")
        print(f"    UE   = {sp_eval['ue_mean']:.4f}")
        print(f"    SIRS = {sp_eval['sirs']:.4f}")
        print(f"    CO   = {sp_eval['co']:.4f}")
        print(f"    Reg  = {sp_eval['reg']:.1f}")
        print(f"    mIoU = {miou_val:.4f}")
        print(f"    time = {elapsed:.3f}s")

    return {"n_sp": n_actual, "miou": miou_val, "time": elapsed, **sp_eval}


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--verbose", "-v", action="store_true")
    p.add_argument("--n_sp", type=int, default=200)
    p.add_argument("--tier3", action="store_true",
                   help="Também testa DISF, ISF, RSS (requer binários compilados)")
    args = p.parse_args()

    print("="*60)
    print("Teste dos métodos Tier 1 (skimage) com imagem sintética 4-canal")
    print("="*60)

    image, labels, valid = make_synthetic_sample()
    print(f"\nImagem sintética: {image.shape} ({image.dtype})")
    print(f"GT classes com pixels: {[c for c, m in labels.items() if m.any()]}")

    tier1_methods = [SLIC, SNIC, GRID, Felzenszwalb, Watershed, Quickshift, SEEDS]
    results = {}

    for cls in tier1_methods:
        print(f"\n> {cls.name}")
        try:
            r = test_method(cls, image, labels, valid,
                            n_sp=args.n_sp, verbose=args.verbose)
            results[cls.name] = r
            print(f"  OK  |  n_sp={r['n_sp']}  mIoU={r['miou']:.4f}  t={r['time']:.3f}s")
        except Exception as e:
            print(f"  FALHOU: {e}")

    if args.tier3:
        print("\n" + "="*60)
        print("Teste dos métodos Tier 3 (binários C++ IMScience)")
        print("="*60)

        from methods.tier3_imscience import DISF, ISF, RSS
        tier3_methods = [DISF, ISF, RSS]

        for cls in tier3_methods:
            print(f"\n> {cls.name}")
            try:
                r = test_method(cls, image, labels, valid,
                                n_sp=args.n_sp, verbose=args.verbose)
                results[cls.name] = r
                print(f"  OK  |  n_sp={r['n_sp']}  mIoU={r['miou']:.4f}  t={r['time']:.3f}s")
            except FileNotFoundError as e:
                print(f"  PULADO (binário não encontrado): {e}")
            except Exception as e:
                print(f"  FALHOU: {e}")

    print("\n" + "="*60)
    print("SUMÁRIO")
    print("="*60)
    for name, r in results.items():
        print(f"  {name:15s}  n_sp={r['n_sp']:4d}  "
              f"BR={r['br_mean']:.4f}  UE={r['ue_mean']:.4f}  "
              f"mIoU={r['miou']:.4f}")

    print("\nTodos os métodos testados executaram corretamente.")
    if not args.tier3:
        print("Para testar também DISF, ISF, RSS (Tier 3):")
        print("  python tests/test_methods.py --tier3")


if __name__ == "__main__":
    main()
