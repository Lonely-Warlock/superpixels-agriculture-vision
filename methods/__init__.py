"""
methods/__init__.py

10 métodos disponíveis nesta configuração:

  Tier 1 — skimage (sem compilação):
    SLIC, SNIC, GRID, Felzenszwalb, Watershed, Quickshift

  Tier 1 — OpenCV ximgproc (sem compilação, requer opencv-contrib-python):
    SEEDS

  Tier 3 — C++ IMScience (requer compilação via setup_benchmark.py):
    DISF, ISF, RSS

ERS, ETPS e GMMSP não estão disponíveis — são MATLAB/MEX no benchmark.
Ver methods/tier2_binary.py para detalhes.
"""

from .base import SuperpixelMethod, get_method, list_methods

# Tier 1 — skimage
from .tier1_skimage import SLIC, SNIC, GRID, Felzenszwalb, Watershed, Quickshift

# Tier 1 — OpenCV
from .tier1_opencv import SEEDS

# Tier 2 — placeholder (ERS, ETPS, GMMSP indisponíveis)
from . import tier2_binary

# Tier 3 — C++ IMScience
from .tier3_imscience import DISF, ISF, RSS

__all__ = [
    "SuperpixelMethod",
    "get_method",
    "list_methods",
    # Tier 1 skimage
    "SLIC", "SNIC", "GRID", "Felzenszwalb", "Watershed", "Quickshift",
    # Tier 1 OpenCV
    "SEEDS",
    # Tier 3
    "DISF", "ISF", "RSS",
]
