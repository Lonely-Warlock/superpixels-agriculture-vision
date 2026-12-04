"""
experiments/synthetic.py
Gerador paramétrico de tiles sintéticos no formato do Agriculture-Vision
(RGB + NIR, máscara de válidos e máscaras binárias por classe).

Serve ao experimento complementar controlado (experiments/controlled.py):
como o gabarito é conhecido por construção, dá para variar ruído, escala e
canais de entrada isoladamente — o que não é possível no dataset real.

Cada tile tem linhas de plantio com orientação e espaçamento aleatórios,
variação suave de iluminação e de 1 a 3 anomalias sorteadas entre:
  planter_skip         linhas ausentes num trecho (falha de plantio)
  water                mancha de água: escura no RGB e muito escura no NIR
  waterway             faixa sinuosa de vegetação contínua (canal gramado)
  weed_cluster         aglomerado de ervas daninhas entre as linhas
  nutrient_deficiency  cultura levemente amarelada no RGB, com queda forte
                       no NIR (estresse reduz a reflectância no infravermelho)

A última classe é a que separa RGB de RGBN: no RGB o contraste é pequeno,
no NIR é grande. É uma suposição do gerador (inspirada no comportamento
espectral da vegetação), e não um resultado — ver a discussão no artigo.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

from data.dataset import CLASSES
from demo.core import Sample

ANOMALIES = ["planter_skip", "water", "waterway", "weed_cluster",
             "nutrient_deficiency"]


def _smooth_field(rng, H, W, sigma):
    f = gaussian_filter(rng.normal(size=(H, W)), sigma)
    return (f - f.mean()) / (f.std() + 1e-9)


def _blob(rng, H, W, sigma, frac):
    """Região irregular contínua cobrindo ~frac do tile."""
    f = _smooth_field(rng, H, W, sigma)
    cy, cx = rng.integers(H // 5, 4 * H // 5), rng.integers(W // 5, 4 * W // 5)
    yy, xx = np.mgrid[0:H, 0:W]
    f -= 3.0 * np.hypot(yy - cy, xx - cx) / H          # concentra num local
    thr = np.quantile(f, 1 - frac)
    return f > thr


def make_tile(seed: int, size: int = 512, noise: float = 9.0,
              n_anomalies: tuple[int, int] = (1, 3),
              force: list[str] | None = None) -> Sample:
    rng = np.random.default_rng(seed)
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W].astype(float)

    # ── lavoura ──────────────────────────────────────────────────
    theta = rng.uniform(0, np.pi)
    period = rng.uniform(10, 18)
    duty = rng.uniform(0.45, 0.6)
    u = xx * np.cos(theta) + yy * np.sin(theta)
    v = -xx * np.sin(theta) + yy * np.cos(theta)
    row_id = np.floor(u / period)
    rows = (u / period - row_id) < duty

    soil = np.array([118, 96, 72]) + rng.normal(0, 10, 3)
    crop = np.array([70, 132, 58]) + rng.normal(0, 10, 3)
    nir_soil, nir_crop = 95 + rng.normal(0, 8), 190 + rng.normal(0, 8)

    img = np.where(rows[..., None], crop, soil).astype(float)
    nir = np.where(rows, nir_crop, nir_soil).astype(float)

    labels = {c: np.zeros((H, W), bool) for c in CLASSES}
    painted = np.zeros((H, W), bool)

    def claim(region, cls):
        nonlocal painted
        for c in labels:                 # a última anomalia pintada vence
            labels[c] &= ~region
        labels[cls] |= region
        painted |= region

    chosen = list(force) if force else list(
        rng.choice(ANOMALIES, rng.integers(n_anomalies[0], n_anomalies[1] + 1),
                   replace=False))

    for cls in chosen:
        if cls == "planter_skip":
            r0 = rng.integers(int(row_id.min()) + 3, int(row_id.max()) - 3)
            nrows = rng.integers(1, 3)
            vmin, vmax = np.quantile(v, [0.1, 0.5])
            v0 = rng.uniform(vmin, vmax)
            length = rng.uniform(0.25, 0.5) * size
            region = (row_id >= r0) & (row_id < r0 + nrows) & (v > v0) & (v < v0 + length)
            img[region] = soil
            nir[region] = nir_soil
            claim(region, cls)

        elif cls == "water":
            cy, cx = rng.integers(100, H - 100), rng.integers(100, W - 100)
            ry, rx = rng.uniform(30, 80), rng.uniform(40, 110)
            ang = np.arctan2(yy - cy, xx - cx)
            wobble = 1 + 0.15 * np.sin(3 * ang + rng.uniform(0, 6)) \
                       + 0.08 * np.sin(5 * ang + rng.uniform(0, 6))
            region = ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 < wobble ** 2
            img[region] = np.array([52, 78, 104]) + rng.normal(0, 6, 3)
            nir[region] = 18 + rng.normal(0, 4)
            claim(region, cls)

        elif cls == "waterway":
            phase, amp = rng.uniform(0, 2 * np.pi), rng.uniform(20, 60)
            width = rng.uniform(10, 22)
            horizontal = rng.random() < 0.5
            a, b = (yy, xx) if horizontal else (xx, yy)
            center = rng.uniform(0.3, 0.7) * size + amp * np.sin(2 * np.pi * b / size + phase)
            region = np.abs(a - center) < width
            img[region] = crop * 0.9 + np.array([0, 10, 0])
            nir[region] = nir_crop * 0.85
            claim(region, cls)

        elif cls == "weed_cluster":
            region = np.zeros((H, W), bool)
            cy, cx = rng.integers(80, H - 80), rng.integers(80, W - 80)
            for _ in range(rng.integers(5, 12)):
                by, bx = cy + rng.normal(0, 40), cx + rng.normal(0, 40)
                region |= (yy - by) ** 2 + (xx - bx) ** 2 < rng.uniform(80, 600)
            region &= ~painted
            img[region & ~rows] = np.array([96, 150, 44]) + rng.normal(0, 6, 3)
            nir[region & ~rows] = 150
            claim(region, cls)

        elif cls == "nutrient_deficiency":
            region = _blob(rng, H, W, sigma=35, frac=rng.uniform(0.08, 0.2)) & ~painted
            crop_def = region & rows
            img[crop_def] += np.array([16, 4, -2])        # amarelado sutil
            nir[crop_def] -= 60                           # queda forte no NIR
            claim(region, cls)

    # ── iluminação, ruído e máscara de válidos ───────────────────
    light = 1 + 0.08 * _smooth_field(rng, H, W, 60)
    img *= light[..., None]
    nir *= light
    img += rng.normal(0, noise, img.shape)
    nir += rng.normal(0, noise, nir.shape)

    valid = np.ones((H, W), bool)
    if rng.random() < 0.3:                                # borda do talhão
        valid = (xx + yy * rng.uniform(0.3, 1.5)) > rng.uniform(0.1, 0.3) * size
    img[~valid] = 0
    nir[~valid] = 0
    for c in labels:
        labels[c] &= valid

    return Sample(f"sint-{seed:03d}", np.clip(img, 0, 255).astype(np.uint8),
                  np.clip(nir, 0, 255).astype(np.uint8), valid, labels, True)
