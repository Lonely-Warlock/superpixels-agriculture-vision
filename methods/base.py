"""
methods/base.py
Classe base para todos os métodos de superpixel.
Cada método deve herdar de SuperpixelMethod e implementar segment().
"""

from abc import ABC, abstractmethod
import numpy as np


class SuperpixelMethod(ABC):
    """
    Interface comum para todos os métodos de superpixel.

    Analogia: é como uma tomada padronizada — não importa se é SLIC ou DISF,
    a chamada é sempre a mesma para o pipeline.
    """

    name: str = "BaseMethod"

    def __init__(self, n_superpixels: int, **kwargs):
        """
        Args:
            n_superpixels: Número alvo de superpixels.
            **kwargs:      Parâmetros específicos do método.
        """
        self.n_superpixels = n_superpixels
        self.params = kwargs

    @abstractmethod
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        Segmenta a imagem em superpixels.

        Args:
            image: np.uint8, shape H×W×C (C pode ser 3 ou 4).

        Returns:
            labels: np.int32, shape H×W.
                    Cada pixel recebe o ID inteiro do seu superpixel (0-indexado).
                    IDs devem ser contíguos após merge de componentes desconexos.
        """
        ...

    def __repr__(self):
        return f"{self.name}(n={self.n_superpixels})"


# ─────────────────────────────────────────────
# Registro global: name -> class
# ─────────────────────────────────────────────
_REGISTRY: dict[str, type] = {}


def register(cls):
    """Decorador: registra a classe no _REGISTRY pelo seu .name."""
    _REGISTRY[cls.name] = cls
    return cls


def get_method(name: str, n_superpixels: int, params: dict = None) -> SuperpixelMethod:
    """
    Instancia um método pelo nome.

    Exemplo:
        method = get_method("SLIC", n_superpixels=500, params={"compactness": 10})
    """
    if name not in _REGISTRY:
        # Verifica se é um dos métodos conhecidos mas indisponíveis
        # (ERS, ETPS, GMMSP — apenas MATLAB/MEX no benchmark)
        from .tier2_binary import check_unavailable
        check_unavailable(name)

        available = list(_REGISTRY.keys())
        raise ValueError(f"Método '{name}' não registrado. Disponíveis: {available}")
    cls = _REGISTRY[name]
    return cls(n_superpixels=n_superpixels, **(params or {}))


def list_methods() -> list[str]:
    return sorted(_REGISTRY.keys())
