"""
data/dataset.py
Loader do Agriculture-Vision 2021.

Estrutura real do dataset:
  {split}/
    images/
      rgb/{img_id}.jpg      -> uint8 H×W×3
      nir/{img_id}.jpg      -> uint8 H×W  (ou H×W×3, pega canal 0)
    labels/
      {class_name}/{img_id}.png  -> uint8 H×W, 255 = anomalia presente
    boundaries/{img_id}.png -> uint8 H×W, 255 = borda do campo
    masks/{img_id}.png      -> uint8 H×W, 255 = pixel válido

9 classes reais (Agriculture-Vision 2021):
  double_plant, drydown, endrow, nutrient_deficiency, planter_skip,
  storm_damage, water, waterway, weed_cluster
"""

from pathlib import Path

import numpy as np
from PIL import Image


# 9 classes reais do Agriculture-Vision 2021
CLASSES = [
    "double_plant",
    "drydown",
    "endrow",
    "nutrient_deficiency",
    "planter_skip",
    "storm_damage",
    "water",
    "waterway",
    "weed_cluster",
]

CLASS_TO_IDX = {cls: i + 1 for i, cls in enumerate(CLASSES)}
N_CLASSES = len(CLASSES) + 1  # 10 (inclui background no índice 0)


class AgricultureVisionDataset:
    """
    Itera sobre pares (imagem 4-canal RGBN, máscaras multi-label) do split.

    Uso:
        ds = AgricultureVisionDataset(
            "/mnt/c/datasets/agriculture-vision/Agriculture-Vision-2021",
            split="val"
        )
        for sample in ds:
            img4   = sample["image"]    # np.uint8 H×W×4 (RGBN) ou H×W×3 (RGB)
            labels = sample["labels"]   # dict {class_name: np.bool_ H×W}
            valid  = sample["valid"]    # np.bool_ H×W
            img_id = sample["img_id"]
    """

    def __init__(self, root: str, split: str = "val",
                 channels: list = None, max_images: int = None):
        self.root     = Path(root).expanduser()
        self.split    = split
        self.channels = channels if channels is not None else [0, 1, 2, 3]
        self.split_dir = self.root / split

        self._validate_structure()
        self.img_ids = self._list_ids()
        if max_images is not None:
            self.img_ids = self.img_ids[:max_images]

    def _validate_structure(self):
        required = [
            self.split_dir / "images" / "rgb",
            self.split_dir / "images" / "nir",
            self.split_dir / "masks",
        ]
        for path in required:
            if not path.exists():
                raise FileNotFoundError(
                    f"Pasta não encontrada: {path}\n"
                    f"Verifique dataset_root no config.yaml"
                )

    def _list_ids(self):
        rgb_dir = self.split_dir / "images" / "rgb"
        # Suporta .jpg (padrão do dataset) e .png
        ids = sorted(
            p.stem for p in rgb_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not ids:
            raise RuntimeError(f"Nenhuma imagem encontrada em {rgb_dir}")
        return ids

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        # --- Imagem RGB (H×W×3, uint8) ---
        rgb = self._load_image(
            self.split_dir / "images" / "rgb", img_id, force_rgb=True
        )

        # --- Imagem NIR (H×W, uint8) ---
        nir_img = self._load_image(
            self.split_dir / "images" / "nir", img_id, force_rgb=False
        )
        if nir_img.ndim == 3:
            nir = nir_img[..., 0]  # pegar só o primeiro canal se for RGB
        else:
            nir = nir_img

        # --- Empilha 4 canais: RGBN ---
        img4 = np.dstack([rgb, nir[..., np.newaxis]])  # H×W×4

        # --- Seleciona canais configurados ---
        img = img4[..., self.channels]  # H×W×C

        # --- Máscara de pixels válidos ---
        valid = self._load_mask(self.split_dir / "masks", img_id)

        # --- Labels multi-label ---
        labels = {}
        labels_dir = self.split_dir / "labels"
        if labels_dir.exists():
            for cls in CLASSES:
                cls_dir = labels_dir / cls
                if cls_dir.exists():
                    lbl = self._load_mask(cls_dir, img_id)
                    labels[cls] = lbl & valid
                else:
                    labels[cls] = np.zeros(rgb.shape[:2], dtype=bool)
        else:
            labels = {cls: np.zeros(rgb.shape[:2], dtype=bool) for cls in CLASSES}

        # --- Máscara de borda (opcional) ---
        boundary_dir = self.split_dir / "boundaries"
        boundary = None
        if boundary_dir.exists():
            try:
                boundary = self._load_mask(boundary_dir, img_id)
            except FileNotFoundError:
                boundary = None

        return {
            "img_id":   img_id,
            "image":    img,       # H×W×C, uint8
            "image_rgb": rgb,      # H×W×3, uint8 (para visualização)
            "valid":    valid,     # H×W, bool
            "labels":   labels,    # dict {class_name: H×W bool}
            "boundary": boundary,  # H×W bool ou None
        }

    def _load_image(self, directory: Path, img_id: str,
                    force_rgb: bool = True) -> np.ndarray:
        """Tenta .jpg, .jpeg e .png em ordem."""
        for ext in (".jpg", ".jpeg", ".png"):
            p = directory / f"{img_id}{ext}"
            if p.exists():
                img = Image.open(p)
                if force_rgb:
                    img = img.convert("RGB")
                return np.array(img)
        raise FileNotFoundError(
            f"Imagem não encontrada: {directory}/{img_id}.(jpg|jpeg|png)"
        )

    def _load_mask(self, directory: Path, img_id: str) -> np.ndarray:
        """Carrega máscara binária (.png prioritário, depois .jpg)."""
        for ext in (".png", ".jpg", ".jpeg"):
            p = directory / f"{img_id}{ext}"
            if p.exists():
                return np.array(Image.open(p).convert("L")) > 0
        raise FileNotFoundError(
            f"Máscara não encontrada: {directory}/{img_id}.(png|jpg)"
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def class_statistics(self):
        """Contagem de imagens e pixels por classe."""
        stats = {cls: {"images": 0, "pixels": 0} for cls in CLASSES}
        total_valid = 0
        for sample in self:
            total_valid += int(sample["valid"].sum())
            for cls, mask in sample["labels"].items():
                if mask.any():
                    stats[cls]["images"] += 1
                    stats[cls]["pixels"] += int(mask.sum())
        return stats, total_valid


def build_gt_tensor(labels: dict, valid: np.ndarray) -> np.ndarray:
    """
    Converte o dict de labels em tensor H×W×N_CLASSES.
    Canal 0 = background (pixel válido sem anomalia).
    Canais 1..9 = 9 classes de anomalia.
    """
    H, W = valid.shape
    gt = np.zeros((H, W, N_CLASSES), dtype=np.uint8)
    gt[..., 0] = valid.astype(np.uint8)
    for cls, mask in labels.items():
        gt[..., CLASS_TO_IDX[cls]] = mask.astype(np.uint8)
    return gt
