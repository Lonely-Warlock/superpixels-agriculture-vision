"""
methods/tier1_opencv.py
Métodos Tier 1 via OpenCV (opencv-python já instalado como dependência do RSS).

Métodos implementados:
  - SEEDS (Superpixels Extracted via Energy-Driven Sampling)

Referência: Van den Bergh et al., IJCV 2015.
"""

import numpy as np

from .base import SuperpixelMethod, register


def _relabel(labels: np.ndarray) -> np.ndarray:
    flat   = labels.ravel()
    unique = np.unique(flat)
    mapping = {old: new for new, old in enumerate(unique)}
    return np.vectorize(mapping.get)(flat).reshape(labels.shape).astype(np.int32)


# ─────────────────────────────────────────────────────────────────
# SEEDS
# ─────────────────────────────────────────────────────────────────
@register
class SEEDS(SuperpixelMethod):
    """
    Superpixels Extracted via Energy-Driven Sampling (SEEDS).
    Método de evolução de bordas coarse-to-fine: começa com blocos
    e refina pixel a pixel por função de energia (histograma de cor
    + regularização de forma).

    Boundary evolution — boa regularidade e homogeneidade.
    Aparece nos papers de Borlido et al. (2024) e Barcelos et al. (2024).

    Implementação: cv2.ximgproc.createSuperpixelSEEDS
    Requer: opencv-contrib-python ou opencv-python com ximgproc.

    Referência: Van den Bergh et al., IJCV 2015.
    """

    name = "SEEDS"

    def __init__(self, n_superpixels: int, n_levels: int = 4,
                 prior: int = 2, histogram_bins: int = 5,
                 double_step: bool = False, num_iterations: int = 10,
                 **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.n_levels        = n_levels
        self.prior           = prior
        self.histogram_bins  = histogram_bins
        self.double_step     = double_step
        self.num_iterations  = num_iterations

    def segment(self, image: np.ndarray) -> np.ndarray:
        try:
            import cv2
            _ = cv2.ximgproc.createSuperpixelSEEDS
        except (ImportError, AttributeError):
            raise ImportError(
                "cv2.ximgproc não encontrado. Instale com:\n"
                "  pip install opencv-contrib-python --break-system-packages"
            )

        img_rgb = image[..., :3].astype(np.uint8)
        img_bgr = img_rgb[..., ::-1]
        H, W    = img_bgr.shape[:2]

        # n_levels controla a hierarquia de blocos: cada nível tem
        # (H/2^n) × (W/2^n) blocos. O total de superpixels inicial é
        # esse produto. Para ter n_superpixels ≥ alvo, precisamos de
        # n_levels pequeno o suficiente:
        # (H/2^n) * (W/2^n) >= n_superpixels
        # n <= log2(sqrt(H*W/n_superpixels))
        import math
        n_levels = min(
            self.n_levels,
            max(1, int(math.log2(math.sqrt(H * W / self.n_superpixels))))
        )

        seeds = cv2.ximgproc.createSuperpixelSEEDS(
            image_width     = W,
            image_height    = H,
            image_channels  = 3,
            num_superpixels = self.n_superpixels,
            num_levels      = n_levels,
            prior           = self.prior,
            histogram_bins  = self.histogram_bins,
            double_step     = self.double_step,
        )
        seeds.iterate(img_bgr, num_iterations=self.num_iterations)

        labels = seeds.getLabels().astype(np.int32)
        return _relabel(labels)
