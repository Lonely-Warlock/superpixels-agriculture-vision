"""
demo/core.py
Lógica da interface de demonstração, separada do Streamlit para poder
ser testada isoladamente: catálogo de métodos, disponibilidade, carga de
tiles do Agriculture-Vision, exemplo sintético, segmentação + métricas e
agregação dos CSVs do experimento.
"""

from __future__ import annotations

import importlib.util
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from data.dataset import CLASSES, CLASS_TO_IDX, N_CLASSES, build_gt_tensor
from evaluation.metrics import (
    assign_labels,
    evaluate_superpixels,
    iou_per_class,
    reconstruct_prediction,
)
from methods import get_method
from methods import tier3_imscience

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEMO_DATA = Path(__file__).resolve().parent / "data"

# Nomes das classes para exibição
CLASS_LABELS = {
    "double_plant": "Double plant",
    "drydown": "Drydown",
    "endrow": "Endrow",
    "nutrient_deficiency": "Nutrient deficiency",
    "planter_skip": "Planter skip",
    "storm_damage": "Storm damage",
    "water": "Water",
    "waterway": "Waterway",
    "weed_cluster": "Weed cluster",
}


# ─────────────────────────────────────────────────────────────────
# Catálogo de métodos
# ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MethodInfo:
    name: str
    category: str
    implementation: str
    uses_nir: bool
    reference: str
    slow: bool = False


METHODS: dict[str, MethodInfo] = {m.name: m for m in [
    MethodInfo("SLIC", "Clustering por vizinhança (SLICO)", "scikit-image", False,
               "Achanta et al., TPAMI 2012"),
    MethodInfo("SNIC", "Clustering dinâmico", "pysnic", True,
               "Achanta & Süsstrunk, CVPR 2017"),
    MethodInfo("GRID", "Grade regular (baseline)", "NumPy", False, "--"),
    MethodInfo("Felzenszwalb", "Grafo / MST", "scikit-image", False,
               "Felzenszwalb & Huttenlocher, IJCV 2004"),
    MethodInfo("Watershed", "Morfológico / gradiente", "scikit-image", True,
               "Vincent & Soille, TPAMI 1991"),
    MethodInfo("Quickshift", "Estimativa de densidade", "scikit-image", False,
               "Vedaldi & Soatto, ECCV 2008", slow=True),
    MethodInfo("SEEDS", "Evolução de bordas", "OpenCV ximgproc", False,
               "Van den Bergh et al., IJCV 2015"),
    MethodInfo("DISF", "Path-based (spanning forest)", "C — IMScience", False,
               "Belém et al., IEEE SPL 2020"),
    MethodInfo("ISF", "Path-based (spanning forest)", "C — IMScience", False,
               "Vargas-Muñoz et al., TIP 2019"),
    MethodInfo("RSS", "Path-based (rooted spanning)", "C++ — IMScience", False,
               "Chai, IJCV 2020"),
]}

_TIER3_BINARIES = {
    "DISF": ("methods", "DISF", "bin", "DISF_demo"),
    "ISF": ("methods", "ISF", "bin", "superpixels"),
    "RSS": ("methods", "RSS", "RSS_demo"),
}


def method_status(name: str) -> tuple[bool, str]:
    """(disponível, motivo) — motivo explica o que falta quando indisponível."""
    if name in _TIER3_BINARIES:
        binary = tier3_imscience.get_benchmark_root().joinpath(*_TIER3_BINARIES[name])
        if binary.exists():
            return True, ""
        return False, ("binário não compilado — rode `python3 setup_benchmark.py` "
                       "(veja o README)")
    if name == "SNIC" and importlib.util.find_spec("pysnic") is None:
        return False, "pacote pysnic não instalado (`pip install pysnic`)"
    if name == "SEEDS":
        try:
            import cv2
            cv2.ximgproc.createSuperpixelSEEDS  # noqa: B018
        except (ImportError, AttributeError):
            return False, "requer opencv-contrib-python-headless"
    return True, ""


def available_methods() -> list[str]:
    return [m for m in METHODS if method_status(m)[0]]


# ─────────────────────────────────────────────────────────────────
# Amostras (tile do dataset, upload ou exemplo sintético)
# ─────────────────────────────────────────────────────────────────

@dataclass
class Sample:
    img_id: str
    rgb: np.ndarray                    # H×W×3 uint8
    nir: np.ndarray | None             # H×W uint8
    valid: np.ndarray                  # H×W bool
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    has_gt: bool = True

    def image(self, use_nir: bool) -> np.ndarray:
        if use_nir and self.nir is not None:
            return np.dstack([self.rgb, self.nir])
        return self.rgb

    @property
    def present_classes(self) -> list[str]:
        return [c for c in CLASSES if self.labels.get(c) is not None
                and self.labels[c].any()]


def _first_existing(directory: Path, img_id: str, exts) -> Path | None:
    for ext in exts:
        p = directory / f"{img_id}{ext}"
        if p.exists():
            return p
    return None


def is_dataset_root(root: str | Path, split: str = "val") -> bool:
    r = Path(root).expanduser() / split
    return (r / "images" / "rgb").is_dir() and (r / "masks").is_dir()


def list_tile_ids(root: str | Path, split: str = "val") -> list[str]:
    rgb_dir = Path(root).expanduser() / split / "images" / "rgb"
    return sorted(p.stem for p in rgb_dir.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def load_tile(root: str | Path, split: str, img_id: str) -> Sample:
    base = Path(root).expanduser() / split
    rgb_p = _first_existing(base / "images" / "rgb", img_id, (".jpg", ".jpeg", ".png"))
    if rgb_p is None:
        raise FileNotFoundError(f"Tile {img_id} não encontrado em {base}")
    rgb = np.array(Image.open(rgb_p).convert("RGB"))

    nir = None
    nir_p = _first_existing(base / "images" / "nir", img_id, (".jpg", ".jpeg", ".png"))
    if nir_p is not None:
        nir = np.array(Image.open(nir_p).convert("L"))

    mask_p = _first_existing(base / "masks", img_id, (".png", ".jpg"))
    valid = (np.array(Image.open(mask_p).convert("L")) > 0) if mask_p else \
        np.ones(rgb.shape[:2], bool)

    labels = {}
    has_gt = (base / "labels").is_dir()
    for cls in CLASSES:
        p = _first_existing(base / "labels" / cls, img_id, (".png", ".jpg"))
        labels[cls] = ((np.array(Image.open(p).convert("L")) > 0) & valid) if p \
            else np.zeros(rgb.shape[:2], bool)
    return Sample(img_id, rgb, nir, valid, labels, has_gt)


def tile_has_class(root: str | Path, split: str, img_id: str, cls: str) -> bool:
    p = _first_existing(Path(root).expanduser() / split / "labels" / cls, img_id, (".png", ".jpg"))
    return p is not None and bool((np.array(Image.open(p).convert("L")) > 0).any())


def find_tile_with_class(root: str | Path, split: str, cls: str,
                         rng: np.random.Generator, max_tries: int = 400) -> str | None:
    """Sorteia tiles até achar um com a classe pedida (lê poucos arquivos)."""
    ids = list_tile_ids(root, split)
    for i in rng.permutation(len(ids))[:max_tries]:
        if tile_has_class(root, split, ids[i], cls):
            return ids[i]
    return None


def sample_from_upload(rgb_file, nir_file=None, gt_file=None,
                       gt_class: str = "water") -> Sample:
    rgb = np.array(Image.open(rgb_file).convert("RGB"))
    H, W = rgb.shape[:2]
    nir = None
    if nir_file is not None:
        nir_img = Image.open(nir_file).convert("L")
        if nir_img.size != (W, H):
            nir_img = nir_img.resize((W, H), Image.BILINEAR)
        nir = np.array(nir_img)
    labels = {c: np.zeros((H, W), bool) for c in CLASSES}
    has_gt = gt_file is not None
    if has_gt:
        gt_img = Image.open(gt_file).convert("L")
        if gt_img.size != (W, H):
            gt_img = gt_img.resize((W, H), Image.NEAREST)
        labels[gt_class] = np.array(gt_img) > 0
    return Sample("upload", rgb, nir, np.ones((H, W), bool), labels, has_gt)


def synthetic_sample(size: int = 512, seed: int = 7) -> Sample:
    """
    Tile sintético que imita uma lavoura vista de cima: linhas de plantio,
    um trecho com falha de plantio, uma mancha de água e um aglomerado de
    ervas daninhas. Serve para demonstrar a interface sem o dataset
    (que tem licença própria e não é redistribuído aqui).
    """
    rng = np.random.default_rng(seed)
    H = W = size
    yy, xx = np.mgrid[0:H, 0:W]

    soil = np.array([118, 96, 72], float)
    crop = np.array([70, 132, 58], float)
    period = 14
    rows = (np.sin(2 * np.pi * (xx + 0.15 * yy) / period) > 0.1)

    skip = np.zeros((H, W), bool)                       # falha de plantio
    skip[60:200, :] = True
    skip &= ((xx + 0.15 * yy) // period).astype(int) % 7 == 3
    rows_eff = rows & ~skip

    img = np.where(rows_eff[..., None], crop, soil)
    nir = np.where(rows_eff, 190.0, 95.0)

    water = ((yy - 380) / 70) ** 2 + ((xx - 140) / 110) ** 2 < 1.0
    img[water] = [52, 78, 104]
    nir[water] = 18.0

    weed = np.zeros((H, W), bool)
    for _ in range(9):
        cy, cx = rng.integers(300, 470), rng.integers(320, 470)
        weed |= ((yy - cy) ** 2 + (xx - cx) ** 2) < rng.integers(80, 420)
    weed &= ~water
    img[weed] = [96, 150, 44]
    nir[weed] = 150.0

    img += rng.normal(0, 9, img.shape)
    nir += rng.normal(0, 9, nir.shape)
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    nir_u8 = np.clip(nir, 0, 255).astype(np.uint8)

    labels = {c: np.zeros((H, W), bool) for c in CLASSES}
    labels["planter_skip"] = skip & ~water
    labels["water"] = water
    labels["weed_cluster"] = weed
    return Sample("exemplo-sintetico", rgb, nir_u8, np.ones((H, W), bool), labels, True)


# ─────────────────────────────────────────────────────────────────
# Segmentação + métricas
# ─────────────────────────────────────────────────────────────────

def segment(name: str, image: np.ndarray, k: int) -> tuple[np.ndarray, float]:
    method = get_method(name, n_superpixels=int(k))
    t0 = time.perf_counter()
    labels = method.segment(image)
    return labels, time.perf_counter() - t0


def evaluate(sample: Sample, image: np.ndarray, segments: np.ndarray,
             tau: float) -> dict:
    """Métricas de superpixel + mIoU, no mesmo protocolo do experimento."""
    sp = evaluate_superpixels(image, segments, sample.labels, sample.valid)
    out = {
        "n_sp": sp["n_superpixels_actual"],
        "BR": sp["br_mean"], "UE": sp["ue_mean"],
        "SIRS": sp["sirs"], "CO": sp["co"], "Reg": sp["reg"],
        "mIoU": np.nan, "iou": {}, "pred": None,
    }
    if sample.has_gt:
        sp_labels = assign_labels(segments, sample.labels, sample.valid, tau=tau)
        gt = build_gt_tensor(sample.labels, sample.valid)
        pred = reconstruct_prediction(segments, sp_labels, CLASS_TO_IDX,
                                      N_CLASSES, sample.valid)
        ious = iou_per_class(pred, gt, sample.valid)
        out["mIoU"] = float(np.nanmean(ious))
        out["iou"] = {c: float(ious[CLASS_TO_IDX[c]]) for c in CLASSES
                      if not np.isnan(ious[CLASS_TO_IDX[c]])}
        out["pred"] = pred
    return out


# ─────────────────────────────────────────────────────────────────
# Resultados do experimento
# ─────────────────────────────────────────────────────────────────

METRIC_DIRECTION = {  # True = maior é melhor
    "BR": True, "UE": False, "SIRS": True, "CO": True, "Reg": False, "mIoU": True,
}


def load_bundled_ranking() -> pd.DataFrame:
    return pd.read_csv(DEMO_DATA / "ranking_final.csv")


def find_results_dir(candidates: list[str | Path]) -> Path | None:
    for c in candidates:
        if not c:
            continue
        p = Path(c).expanduser()
        if (p / "results_superpixel.csv").exists() and (p / "results_miou.csv").exists():
            return p
    return None


def load_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sp_cols = ["method", "n_superpixels_target", "img_id", "br_mean", "ue_mean",
               "sirs", "co", "reg", "time_s"]
    sp = pd.read_csv(results_dir / "results_superpixel.csv", usecols=sp_cols)
    head = pd.read_csv(results_dir / "results_miou.csv", nrows=0).columns
    miou_cols = ["method", "n_superpixels_target", "img_id", "miou"] + \
        [c for c in head if c.startswith("iou_")]
    mi = pd.read_csv(results_dir / "results_miou.csv", usecols=miou_cols)
    # Execuções retomadas podem ter gravado linhas repetidas
    sp = sp.drop_duplicates(["method", "n_superpixels_target", "img_id"], keep="last")
    mi = mi.drop_duplicates(["method", "n_superpixels_target", "img_id"], keep="last")
    return sp, mi


def ranking_from_results(sp: pd.DataFrame, mi: pd.DataFrame,
                         k: int | None = None) -> pd.DataFrame:
    """Mesmo protocolo de evaluation/ranking.py (mean rank, Borlido et al. 2024)."""
    if k is not None:
        sp = sp[sp["n_superpixels_target"] == k]
        mi = mi[mi["n_superpixels_target"] == k]
    agg = sp.groupby("method").agg(
        BR=("br_mean", "mean"), UE=("ue_mean", "mean"), SIRS=("sirs", "mean"),
        CO=("co", "mean"), Reg=("reg", "mean"), tempo_s=("time_s", "mean"),
        imagens=("img_id", "nunique"),
    )
    agg["mIoU"] = mi.groupby("method")["miou"].mean()
    return score_table(agg.reset_index().rename(columns={"method": "Método"}))


def score_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    sp_ranks = []
    for m in ["BR", "UE", "SIRS", "CO", "Reg"]:
        r = df[m].rank(ascending=not METRIC_DIRECTION[m], method="min")
        sp_ranks.append(r)
    df["Score SP"] = pd.concat(sp_ranks, axis=1).mean(axis=1).round(2)
    df["Score final"] = ((df["Score SP"] +
                          df["mIoU"].rank(ascending=False, method="min")) / 2).round(2)
    df = df.sort_values(["Score final", "mIoU"], ascending=[True, False])
    df.insert(0, "Posição", range(1, len(df) + 1))
    return df.reset_index(drop=True)


def miou_by_k(mi: pd.DataFrame) -> pd.DataFrame:
    return mi.pivot_table(index="method", columns="n_superpixels_target",
                          values="miou", aggfunc="mean")


def iou_by_class(mi: pd.DataFrame) -> pd.DataFrame:
    """IoU médio por classe, só nos tiles em que a classe aparece (GT ou predição)."""
    cols = [f"iou_{c}" for c in CLASSES if f"iou_{c}" in mi.columns]
    t = mi.groupby("method")[cols].mean()
    t.columns = [CLASS_LABELS[c.removeprefix("iou_")] for c in cols]
    return t


def compactness(segments: np.ndarray) -> float:
    """Compacidade média (4πA/P²) — mesma métrica do experimento."""
    from evaluation.metrics import compactness as _co
    return float(_co(segments))
