"""
evaluation/metrics.py
Implementação das métricas de avaliação de superpixel e segmentação semântica.

Métricas de superpixel (protocolo Borlido et al. 2024):
  - BR  — Boundary Recall
  - UE  — Undersegmentation Error
  - SIRS — Similarity between Image and Reconstruction from Superpixels
  - CO  — Compactness Index
  - Reg — Regularity (desvio padrão das áreas)

Métricas de segmentação semântica (Agriculture-Vision):
  - assign_labels   — atribuição multi-label por threshold de cobertura
  - miou            — mIoU modificado para multi-label
  - iou_per_class   — IoU por classe
"""

import numpy as np
from scipy.ndimage import binary_dilation


# ─────────────────────────────────────────────────────────────────
# Atribuição de labels por superpixel
# ─────────────────────────────────────────────────────────────────

def assign_labels(segments: np.ndarray, gt_labels: dict, valid: np.ndarray,
                  tau: float = 0.5) -> dict:
    """
    Atribui labels multi-label a cada superpixel por threshold de cobertura.

    Analogia: é como uma eleição — se mais de tau% dos votos (pixels)
    de um superpixel são da classe C, esse superpixel recebe a label C.

    Implementação vetorizada com np.bincount: para cada classe, conta de
    uma vez (sem loop Python por superpixel) quantos pixels válidos e
    quantos pixels da classe caem em cada superpixel. Complexidade
    O(n_classes × H × W) em vez de O(n_classes × n_superpixels × H × W).

    Args:
        segments:  H×W, int — mapa de IDs dos superpixels (0..K-1 contíguos).
        gt_labels: dict {class_name: H×W bool} — ground truth por pixel.
        valid:     H×W bool — máscara de pixels válidos.
        tau:       Threshold de cobertura [0, 1]. Padrão = 0.5.

    Returns:
        dict {sp_id: list[class_name]} — labels de cada superpixel.
    """
    seg_flat   = segments.ravel()
    valid_flat = valid.ravel()
    n_sp = int(seg_flat.max()) + 1

    sp_labels = {sp: [] for sp in range(n_sp)}

    # Contagem de pixels válidos por superpixel (denominador da cobertura)
    valid_count = np.bincount(seg_flat[valid_flat], minlength=n_sp)

    for cls, mask in gt_labels.items():
        mask_flat = mask.ravel()
        # Pixels que são da classe E válidos, contados por superpixel
        cls_count = np.bincount(
            seg_flat[mask_flat & valid_flat], minlength=n_sp
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            coverage = np.where(valid_count > 0, cls_count / np.maximum(valid_count, 1), 0)

        for sp in np.nonzero(coverage >= tau)[0]:
            sp_labels[int(sp)].append(cls)

    return sp_labels


def reconstruct_prediction(segments: np.ndarray, sp_labels: dict,
                            class_to_idx: dict, n_classes: int,
                            valid: np.ndarray) -> np.ndarray:
    """
    Reconstrói máscara de predição pixel-a-pixel a partir dos labels dos SPs.

    Implementação vetorizada: constrói uma tabela de lookup
    (n_superpixels × n_classes) e indexa todos os pixels de uma vez,
    em vez de varrer a imagem uma vez por superpixel.
    Complexidade O(H×W + n_superpixels×n_classes) em vez de
    O(n_superpixels × H × W).

    Returns:
        pred: H×W×n_classes, uint8
    """
    H, W = segments.shape
    n_sp = max(sp_labels.keys()) + 1 if sp_labels else int(segments.max()) + 1

    # Tabela de lookup: para cada superpixel, quais classes (incl. background)
    lookup = np.zeros((n_sp, n_classes), dtype=np.uint8)
    for sp, labels in sp_labels.items():
        lookup[sp, 0] = 1  # background sempre marcado (ajustado por `valid` abaixo)
        for cls in labels:
            lookup[sp, class_to_idx[cls]] = 1

    # Indexar a tabela pelos IDs de superpixel de cada pixel — vetorizado
    pred = lookup[segments]  # H×W×n_classes

    # Zerar pixels inválidos em todas as classes
    pred[~valid] = 0

    return pred


# ─────────────────────────────────────────────────────────────────
# mIoU multi-label
# ─────────────────────────────────────────────────────────────────

def iou_per_class(pred: np.ndarray, gt: np.ndarray,
                  valid: np.ndarray = None) -> np.ndarray:
    """
    Calcula IoU por classe para predições multi-label.

    Args:
        pred: H×W×C, uint8 ou bool
        gt:   H×W×C, uint8 ou bool
        valid: H×W bool (opcional) — aplica máscara de pixels válidos

    Returns:
        ious: array de tamanho C com IoU por classe (NaN se classe ausente)
    """
    C = pred.shape[-1]
    ious = np.full(C, np.nan)

    for c in range(C):
        p = pred[..., c].astype(bool)
        g = gt[..., c].astype(bool)

        if valid is not None:
            p = p & valid
            g = g & valid

        intersection = (p & g).sum()
        union = (p | g).sum()

        if union > 0:
            ious[c] = intersection / union

    return ious


def miou(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray = None) -> float:
    """
    mIoU médio sobre todas as classes (ignora NaN).

    Modificado para multi-label: aceita qualquer label correta como acerto.
    """
    ious = iou_per_class(pred, gt, valid)
    valid_ious = ious[~np.isnan(ious)]
    return float(np.mean(valid_ious)) if len(valid_ious) > 0 else 0.0


# ─────────────────────────────────────────────────────────────────
# Boundary Recall (BR)
# ─────────────────────────────────────────────────────────────────

def boundary_recall(gt_mask: np.ndarray, segments: np.ndarray,
                    r: float = 0.0025) -> float:
    """
    Fração das bordas do GT recuperadas pelo superpixel.

    ↑ maior = melhor. Máximo = 1.0.

    Args:
        gt_mask:  H×W bool — máscara de um objeto (ground truth de borda).
        segments: H×W int — mapa de superpixels.
        r:        Raio de tolerância como fração da diagonal. Padrão = 0.0025.
    """
    from skimage.segmentation import find_boundaries

    H, W = gt_mask.shape
    diag = np.sqrt(H**2 + W**2)
    radius = max(1, int(r * diag))

    # Borda GT
    gt_bounds = find_boundaries(gt_mask, mode='outer')

    # Borda dos superpixels
    sp_bounds = find_boundaries(segments, mode='outer')

    # Dilatar borda dos SPs pelo raio r
    struct = _disk_struct(radius)
    sp_dilated = binary_dilation(sp_bounds, structure=struct)

    # BR = |GT_bounds ∩ SP_dilated| / |GT_bounds|
    gt_count = gt_bounds.sum()
    if gt_count == 0:
        return 1.0  # sem borda GT — superpixel perfeito por definição
    return float((gt_bounds & sp_dilated).sum() / gt_count)


def boundary_recall_all_classes(gt_labels: dict, segments: np.ndarray,
                                 r: float = 0.0025) -> dict:
    """Calcula BR para cada classe separadamente."""
    return {
        cls: boundary_recall(mask, segments, r)
        for cls, mask in gt_labels.items()
        if mask.any()
    }


# ─────────────────────────────────────────────────────────────────
# Undersegmentation Error (UE)
# ─────────────────────────────────────────────────────────────────

def undersegmentation_error(gt_mask: np.ndarray, segments: np.ndarray) -> float:
    """
    Erro de sub-segmentação: quanto de regiões externas "vaza" para dentro
    de um superpixel que pertence ao objeto GT.

    ↓ menor = melhor. Mínimo = 0.0.
    """
    error = 0.0
    total = gt_mask.sum()
    if total == 0:
        return 0.0

    sp_ids = np.unique(segments[gt_mask])  # SPs que tocam o objeto GT

    for sp in sp_ids:
        sp_mask = segments == sp
        # Parte do SP que está dentro do GT
        inside = (sp_mask & gt_mask).sum()
        # Parte do SP que está fora do GT
        outside = sp_mask.sum() - inside
        error += min(inside, outside)

    return float(error / total)


# ─────────────────────────────────────────────────────────────────
# SIRS — Similarity between Image and Reconstruction from Superpixels
# ─────────────────────────────────────────────────────────────────

def sirs(image: np.ndarray, segments: np.ndarray, k: int = 3) -> float:
    """
    Homogeneidade de cor: quão bem cada superpixel pode ser reconstruído
    pelos k cores mais representativos de seus pixels.

    ↑ maior = melhor. Faixa [0, 1].

    Args:
        image:    H×W×C, uint8 — imagem original.
        segments: H×W int — mapa de superpixels.
        k:        Número de cores representativas por SP.
    """
    img_f = image.astype(np.float32) / 255.0
    H, W, C = img_f.shape
    total_pixels = H * W
    total_error = 0.0

    for sp in np.unique(segments):
        px = img_f[segments == sp]  # N×C
        if len(px) == 0:
            continue

        # k-means simplificado: amostrar k centroides por percentis
        k_actual = min(k, len(px))
        indices = np.linspace(0, len(px) - 1, k_actual, dtype=int)
        centroids = px[indices]  # k×C

        # Para cada pixel, achar o centroide mais próximo
        dists = np.linalg.norm(px[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=-1)
        best = np.argmin(dists, axis=1)
        reconstructed = centroids[best]

        # MEE = Mean Exponential Error
        diff = np.abs(px - reconstructed).mean(axis=-1)
        mee = np.exp(-diff).mean()
        total_error += mee * len(px)

    return float(total_error / total_pixels)


# ─────────────────────────────────────────────────────────────────
# Compactness (CO) e Regularity (Reg)
# ─────────────────────────────────────────────────────────────────

def compactness(segments: np.ndarray) -> float:
    """
    Índice de compacidade médio dos superpixels.
    Baseado no quociente isoperimétrico: 4π·Area / Perimeter².

    ↑ maior = melhor. Máximo teórico = 1.0 (círculo perfeito).
    """
    from skimage.measure import regionprops

    props = regionprops(segments + 1)  # regionprops requer labels >= 1
    co_values = []

    for prop in props:
        area = prop.area
        perimeter = prop.perimeter
        if perimeter > 0:
            co = (4 * np.pi * area) / (perimeter ** 2)
            co_values.append(co)

    return float(np.mean(co_values)) if co_values else 0.0


def compactness_schick(segments: np.ndarray) -> float:
    """
    Compacidade de Schick et al. (ICPR 2012): quociente isoperimétrico de cada
    superpixel ponderado pela área, com perímetro contado em arestas de pixel.

    Corrige dois problemas de `compactness` acima: (1) a média não ponderada
    dá o mesmo peso a regiões de 2–3 pixels, cujo perímetro o regionprops
    subestima e que chegam a Q > 1; (2) o resultado agora fica em [0, 1].
    Em grade de pixels um quadrado tem P = 4·lado, então normalizamos por
    16·A/P² (quadrado = 1). ↑ maior = melhor.
    """
    s = segments
    n = int(s.max()) + 1
    area = np.bincount(s.ravel(), minlength=n).astype(float)
    per = np.zeros(n)
    dv = s[1:, :] != s[:-1, :]
    dh = s[:, 1:] != s[:, :-1]
    for a, b in ((s[1:, :][dv], s[:-1, :][dv]), (s[:, 1:][dh], s[:, :-1][dh])):
        per += np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    for edge in (s[0, :], s[-1, :], s[:, 0], s[:, -1]):
        per += np.bincount(edge, minlength=n)
    ok = per > 0
    q = np.zeros(n)
    q[ok] = np.minimum(1.0, 16.0 * area[ok] / per[ok] ** 2)
    return float((q * area).sum() / area.sum())


def regularity(segments: np.ndarray) -> float:
    """
    Desvio padrão das áreas dos superpixels.
    Mede quão uniformes são os tamanhos.

    ↓ menor = melhor. GRID retorna 0.0 (perfeito).
    """
    sp_ids, counts = np.unique(segments, return_counts=True)
    return float(np.std(counts))


# ─────────────────────────────────────────────────────────────────
# Função agregadora: calcula todas as métricas SP de uma vez
# ─────────────────────────────────────────────────────────────────

def evaluate_superpixels(image: np.ndarray, segments: np.ndarray,
                          gt_labels: dict, valid: np.ndarray) -> dict:
    """
    Calcula BR, UE, SIRS, CO, Reg para um método/imagem.

    Returns:
        dict com chaves: br_mean, ue_mean, sirs, co, reg, n_superpixels_actual,
                         br_per_class, ue_per_class
    """
    n_sp = int(segments.max()) + 1

    # BR e UE por classe, depois média
    br_per_class = {}
    ue_per_class = {}
    for cls, mask in gt_labels.items():
        if not mask.any():
            continue
        br_per_class[cls] = boundary_recall(mask, segments)
        ue_per_class[cls] = undersegmentation_error(mask, segments)

    return {
        "n_superpixels_actual": n_sp,
        "br_mean": float(np.mean(list(br_per_class.values()))) if br_per_class else np.nan,
        "ue_mean": float(np.mean(list(ue_per_class.values()))) if ue_per_class else np.nan,
        "sirs": sirs(image, segments),
        "co": compactness(segments),
        "reg": regularity(segments),
        "br_per_class": br_per_class,
        "ue_per_class": ue_per_class,
    }


# ─────────────────────────────────────────────────────────────────
# Auxiliar interno
# ─────────────────────────────────────────────────────────────────

def _disk_struct(radius: int) -> np.ndarray:
    """Cria elemento estruturante circular para dilatação."""
    size = 2 * radius + 1
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x**2 + y**2 <= radius**2).astype(bool)
