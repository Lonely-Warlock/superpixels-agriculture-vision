"""
demo/viz.py
Sobreposições desenhadas sobre a imagem RGB do tile.

Cores (paleta categórica validada, slots 1 e 2):
  predição  -> azul   #2a78d6 (preenchimento semitransparente)
  GT        -> laranja #eb6834 (contorno)
  bordas dos superpixels -> amarelo, como nas figuras de Borlido et al.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation
from skimage.segmentation import find_boundaries

PRED_RGB = np.array([0x2A, 0x78, 0xD6], float)
GT_RGB = np.array([0xEB, 0x68, 0x34], float)
BOUNDARY_RGB = np.array([255, 221, 0], float)


def boundaries(rgb: np.ndarray, segments: np.ndarray) -> np.ndarray:
    out = rgb.astype(float).copy()
    edges = find_boundaries(segments, mode="inner")
    out[edges] = BOUNDARY_RGB
    return out.astype(np.uint8)


def _contour(mask: np.ndarray, width: int = 2) -> np.ndarray:
    edge = find_boundaries(mask, mode="inner")
    if width > 1:
        edge = binary_dilation(edge, iterations=width - 1) & mask | edge
    return edge


def class_overlay(rgb: np.ndarray, gt_mask: np.ndarray | None,
                  pred_mask: np.ndarray | None, alpha: float = 0.45) -> np.ndarray:
    """Predição preenchida em azul + contorno do GT em laranja."""
    out = rgb.astype(float).copy()
    if pred_mask is not None and pred_mask.any():
        out[pred_mask] = (1 - alpha) * out[pred_mask] + alpha * PRED_RGB
    if gt_mask is not None and gt_mask.any():
        out[_contour(gt_mask, 3)] = GT_RGB
    return out.astype(np.uint8)


def gt_overlay(rgb: np.ndarray, gt_mask: np.ndarray, alpha: float = 0.35) -> np.ndarray:
    out = rgb.astype(float).copy()
    if gt_mask is not None and gt_mask.any():
        out[gt_mask] = (1 - alpha) * out[gt_mask] + alpha * GT_RGB
        out[_contour(gt_mask, 3)] = GT_RGB
    return out.astype(np.uint8)


def invalid_overlay(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Escurece pixels fora do campo (máscara de válidos)."""
    out = rgb.astype(float).copy()
    out[~valid] *= 0.35
    return out.astype(np.uint8)
