"""
methods/tier1_skimage.py
Métodos Tier 1: disponíveis via scikit-image, sem compilação.

Métodos implementados:
  - SLIC
  - SNIC
  - GRID
  - Felzenszwalb
  - Watershed
  - Quickshift
"""

import numpy as np
from skimage.segmentation import slic, felzenszwalb, quickshift, watershed
from skimage.filters import sobel
from skimage.util import img_as_float
from skimage.color import rgb2gray

from .base import SuperpixelMethod, register


# ─────────────────────────────────────────────────────────────────
# Utilitário: renumerar IDs para 0..K-1 contíguos
# ─────────────────────────────────────────────────────────────────
def _relabel(labels: np.ndarray) -> np.ndarray:
    """Garante IDs contíguos 0..K-1 sem depender de skimage.segmentation.relabel."""
    flat = labels.ravel()
    unique = np.unique(flat)
    mapping = np.zeros(unique.max() + 1, dtype=np.int32)
    for new_id, old_id in enumerate(unique):
        mapping[old_id] = new_id
    return mapping[flat].reshape(labels.shape).astype(np.int32)


# ─────────────────────────────────────────────────────────────────
# SLIC
# ─────────────────────────────────────────────────────────────────
@register
class SLIC(SuperpixelMethod):
    """
    Simple Linear Iterative Clustering (Achanta et al., TPAMI 2012).

    Entrada: RGB convertido para CIELAB, como no artigo original. O NIR
    fica de fora por padrão (`use_nir=True` o anexa como 4.ª dimensão em
    [0, 100]); com ele o SLIC fica irregular onde o NIR tem textura.
    Variante SLICO (sem parâmetro): m adaptado a cada superpixel.

    Correção (dez/2026): o scikit-image reescala a entrada inteira para
    [0, 1] antes do agrupamento e só converte para Lab quando há exatamente
    3 canais. A versão usada no artigo v4 passava RGBN com m = 10; nessa
    escala o termo espacial domina e o SLIC vira uma grade regular (484
    superpixels de mesmo tamanho, praticamente idênticos ao GRID). Aqui o
    Lab(+NIR) é montado antes e m é dividido pela amplitude dos atributos,
    o que desfaz a reescala e devolve o SLIC ao regime do artigo original.
    `legacy=True` reproduz a versão antiga.

    Segunda correção (dez/2026): com m fixo = 10, o SLIC degenera nas
    lavouras com linhas de plantio finas. Os centros se prendem às linhas e
    a etapa de conectividade funde tudo em poucas faixas (17 superpixels
    para k = 500; 2 com o NIR; 31% dos tiles da subamostra com menos de
    250). O SLIC de referência do OpenCV faz o mesmo. Por isso o padrão
    passa a ser o SLICO (`slic_zero=True`), a variante sem parâmetro dos
    mesmos autores (Achanta et al., TPAMI 2012), que adapta m a cada
    superpixel pela maior distância de cor observada nele.
    `slic_zero=False, use_nir=True` reproduz a versão v5 (Lab+NIR, m = 10).
    """

    name = "SLIC"

    def __init__(self, n_superpixels: int, compactness: float = 10.0,
                 enforce_connectivity: bool = True, legacy: bool = False,
                 slic_zero: bool = True, use_nir: bool = False, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.compactness = compactness
        self.enforce_connectivity = enforce_connectivity
        self.legacy = legacy
        self.slic_zero = slic_zero
        self.use_nir = use_nir

    def segment(self, image: np.ndarray) -> np.ndarray:
        if self.legacy:
            labels = slic(img_as_float(image), n_segments=self.n_superpixels,
                          compactness=self.compactness,
                          enforce_connectivity=self.enforce_connectivity,
                          channel_axis=-1, start_label=0)
            return _relabel(labels)
        from skimage.color import rgb2lab
        feats = rgb2lab(image[..., :3].astype(np.uint8))
        if self.use_nir and image.ndim == 3 and image.shape[-1] >= 4:
            feats = np.dstack([feats, image[..., 3].astype(np.float64) / 255.0 * 100.0])
        span = float(feats.max() - feats.min()) or 1.0
        labels = slic(feats, n_segments=self.n_superpixels,
                      compactness=self.compactness / span,
                      slic_zero=self.slic_zero,
                      enforce_connectivity=self.enforce_connectivity,
                      channel_axis=-1, convert2lab=False, start_label=0)
        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# SNIC
# ─────────────────────────────────────────────────────────────────
@register
class SNIC(SuperpixelMethod):
    """
    Superpixels and Polygons using Simple Non-Iterative Clustering.
    Garante conectividade por design (sem pós-processamento).

    O scikit-image NÃO tem SNIC. Versões anteriores deste wrapper caíam
    silenciosamente no SLIC, o que fez SLIC e SNIC produzirem números
    idênticos no experimento. Agora usa o pacote `pysnic`
    (implementação em Python puro do algoritmo original) e falha com
    erro explícito se ele não estiver instalado.

    Entrada: RGB convertido para CIELAB (como no artigo original). Com
    4 canais, o NIR é anexado como 4ª dimensão, reescalado para [0, 100]
    para ter a mesma faixa do canal L.

    Referência: Achanta & Süsstrunk, CVPR 2017.
    """

    name = "SNIC"

    def __init__(self, n_superpixels: int, compactness: float = 10.0, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.compactness = compactness

    def segment(self, image: np.ndarray) -> np.ndarray:
        try:
            from pysnic.algorithms.snic import snic as _snic
        except ImportError as e:
            raise ImportError(
                "SNIC requer o pacote pysnic: pip install pysnic"
            ) from e
        from skimage.color import rgb2lab

        lab = rgb2lab(image[..., :3].astype(np.uint8))
        if image.ndim == 3 and image.shape[-1] >= 4:
            nir = image[..., 3].astype(np.float64) / 255.0 * 100.0
            feats = np.dstack([lab, nir])
        else:
            feats = lab

        seg, _, _ = _snic(feats.tolist(), int(self.n_superpixels),
                          float(self.compactness))
        return _relabel(np.asarray(seg, dtype=np.int64))


# ─────────────────────────────────────────────────────────────────
# GRID
# ─────────────────────────────────────────────────────────────────
@register
class GRID(SuperpixelMethod):
    """
    Segmentação em grade regular.
    Baseline estrutural: superpixels quadrados de tamanho uniforme.

    Útil para comparar com métodos adaptativos.
    patch_size calculado a partir de n_superpixels se não fornecido.
    """

    name = "GRID"

    def __init__(self, n_superpixels: int, patch_size: int = None, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self._patch_size = patch_size  # None = calcular

    def segment(self, image: np.ndarray) -> np.ndarray:
        H, W = image.shape[:2]

        if self._patch_size is not None:
            ph = pw = self._patch_size
        else:
            # Calcular patch_size a partir do n_superpixels alvo
            # n_sp ≈ (H/ph) * (W/pw) com ph≈pw → ph ≈ sqrt(H*W / n_sp)
            ph = pw = max(1, int(np.sqrt(H * W / self.n_superpixels)))

        labels = np.zeros((H, W), dtype=np.int32)
        sp_id = 0
        for row_start in range(0, H, ph):
            for col_start in range(0, W, pw):
                labels[row_start:row_start + ph, col_start:col_start + pw] = sp_id
                sp_id += 1

        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# Felzenszwalb
# ─────────────────────────────────────────────────────────────────
@register
class Felzenszwalb(SuperpixelMethod):
    """
    Graph-based segmentation de Felzenszwalb & Huttenlocher.
    Controle de escala via parâmetro 'scale'; n_superpixels é alvo aproximado.

    Como o número de segmentos não é controlável diretamente, ajusta 'scale'
    em no máximo 3 tentativas (tolerância 25%).

    NOTA DE PERFORMANCE: reduzido de 10 para 3 tentativas em relação à
    primeira versão — em imagens 512×512 com textura de lavoura, várias
    imagens não convergem rapidamente e gastavam as 10 chamadas completas,
    custando ~1s/img em vez de ~0.1-0.3s/img. Com 18.334 imagens × 3
    escalas, isso significava horas adicionais sem ganho relevante de
    precisão no n_superpixels_actual (que é sempre registrado no CSV de
    qualquer forma).

    Referência: Felzenszwalb & Huttenlocher, IJCV 2004.
    """

    name = "Felzenszwalb"

    def __init__(self, n_superpixels: int, scale: float = 100.0,
                 sigma: float = 0.5, min_size: int = 50,
                 max_retries: int = 3, tolerance: float = 0.25, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.scale = scale
        self.sigma = sigma
        self.min_size = min_size
        self.max_retries = max_retries
        self.tolerance = tolerance

    def segment(self, image: np.ndarray) -> np.ndarray:
        img_f = img_as_float(image)

        # Se imagem tem 4 canais, usar só RGB para Felzenszwalb
        # (felzenszwalb aceita multichannel mas foi projetado para RGB)
        if img_f.ndim == 3 and img_f.shape[-1] == 4:
            img_input = img_f[..., :3]
        else:
            img_input = img_f

        # Ajuste automático de scale para aproximar n_superpixels
        scale = self.scale
        for _ in range(self.max_retries):
            labels = felzenszwalb(
                img_input,
                scale=scale,
                sigma=self.sigma,
                min_size=self.min_size,
                channel_axis=-1,
            )
            n_actual = labels.max() + 1
            if abs(n_actual - self.n_superpixels) / self.n_superpixels < self.tolerance:
                break  # dentro da tolerância — aceitar
            # Ajustar scale proporcionalmente
            scale = scale * (n_actual / self.n_superpixels)

        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# Watershed
# ─────────────────────────────────────────────────────────────────
@register
class Watershed(SuperpixelMethod):
    """
    Segmentação por Watershed baseado em gradiente morfológico.
    Sementes iniciais em grade; gradiente Sobel como mapa de elevação.
    Aceita N canais — usa o máximo do gradiente Sobel por canal,
    capturando bordas espectrais no NIR também.

    Referência: Vincent & Soille, TPAMI 1991.
    """

    name = "Watershed"

    def __init__(self, n_superpixels: int, compactness: float = 0.001,
                 **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.compactness = compactness

    def segment(self, image: np.ndarray) -> np.ndarray:
        H, W = image.shape[:2]
        img_f = img_as_float(image)

        # Gradiente: máximo Sobel entre todos os canais (inclui NIR)
        if img_f.ndim == 3:
            gradient = np.max(
                np.stack([sobel(img_f[..., c])
                          for c in range(img_f.shape[-1])], axis=-1),
                axis=-1
            )
        else:
            gradient = sobel(img_f)

        # Sementes em grade — controla n_superpixels aproximado
        ph = pw = max(1, int(np.sqrt(H * W / self.n_superpixels)))
        markers = np.zeros((H, W), dtype=np.int32)
        marker_id = 1
        for r in range(ph // 2, H, ph):
            for c in range(pw // 2, W, pw):
                markers[r, c] = marker_id
                marker_id += 1

        labels = watershed(gradient, markers=markers,
                           compactness=self.compactness)
        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# Quickshift
# ─────────────────────────────────────────────────────────────────
@register
class Quickshift(SuperpixelMethod):
    """
    Quickshift: segmentação por estimativa de densidade no espaço
    cor × posição (mode seeking). Opera sobre RGB (3 canais);
    se RGBN, usa os 3 primeiros canais.

    O número de superpixels não é controlado diretamente — o wrapper
    ajusta max_dist em no máximo 2 tentativas (tolerância 30%).

    NOTA DE PERFORMANCE: cada chamada ao Quickshift é cara (O(n²) no
    pior caso, varia de ~0.3s a vários segundos por imagem 512×512
    dependendo da textura). Por isso o número de tentativas foi
    reduzido de 8 para 2 em relação à primeira versão — uma única
    chamada extra já encarece o processamento do dataset completo em
    horas. A primeira tentativa usa max_dist calculado analiticamente
    a partir de n_superpixels, então normalmente já fica dentro da
    tolerância sem precisar de retry.

    Referência: Vedaldi & Soatto, ECCV 2008.
    """

    name = "Quickshift"

    def __init__(self, n_superpixels: int, kernel_size: float = 5.0,
                 sigma: float = 0.0, max_retries: int = 2,
                 tolerance: float = 0.30, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.max_retries = max_retries
        self.tolerance = tolerance

    def segment(self, image: np.ndarray) -> np.ndarray:
        img_f = img_as_float(image)

        # Quickshift só aceita até 3 canais
        img_input = img_f[..., :3] if (img_f.ndim == 3 and
                                        img_f.shape[-1] > 3) else img_f

        H, W = img_input.shape[:2]
        # max_dist inicial: proporcional ao raio de um superpixel circular
        max_dist = np.sqrt(H * W / self.n_superpixels) * 0.8

        for _ in range(self.max_retries):
            labels = quickshift(img_input,
                                kernel_size=self.kernel_size,
                                max_dist=max_dist,
                                sigma=self.sigma,
                                convert2lab=True)
            n_actual = labels.max() + 1
            ratio = n_actual / self.n_superpixels
            if abs(ratio - 1.0) < self.tolerance:
                break
            max_dist = max(1.0, max_dist * (ratio ** 0.5))

        return _relabel(labels)


@register
class SLIC_v4(SLIC):
    """SLIC como rodou no artigo v4 (RGBN reescalado, m = 10): equivale a uma grade."""

    name = "SLIC_v4"

    def __init__(self, n_superpixels: int, **kwargs):
        kwargs["legacy"] = True
        super().__init__(n_superpixels, **kwargs)


@register
class SLIC_v5(SLIC):
    """SLIC como na v5 do artigo (Lab+NIR, m = 10 fixo): degenera nas linhas de plantio."""

    name = "SLIC_v5"

    def __init__(self, n_superpixels: int, **kwargs):
        kwargs["slic_zero"] = False
        kwargs["use_nir"] = True
        super().__init__(n_superpixels, **kwargs)


@register
class SLIC_LabNIR(SLIC):
    """SLICO com Lab+NIR, para comparação com o padrão (só Lab)."""

    name = "SLIC_LabNIR"

    def __init__(self, n_superpixels: int, **kwargs):
        kwargs["use_nir"] = True
        super().__init__(n_superpixels, **kwargs)
