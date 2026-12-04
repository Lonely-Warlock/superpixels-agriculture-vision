"""
methods/tier3_imscience.py

Wrappers para DISF, ISF e RSS do superpixel-benchmark (IMScience/PUC Minas).

Problemas de I/O identificados (via diagnose_run.py) e suas soluções:

  DISF (bin/DISF_demo):
    - O binário recebe --label mas o arquivo .pgm só é criado se o DIRETÓRIO
      de saída existir. Em /tmp isso funciona; em paths WSL tipo /mnt/c pode
      falhar silenciosamente se o cwd relativo não resolva.
    - Solução: usar path absoluto para o binário (Path(__file__) como âncora)
      e passar --label com path absoluto para /tmp.

  ISF (bin/superpixels):
    - O binário chama internamente `convert` (ImageMagick) para converter
      PNG->PPM antes de processar. Se convert não estiver instalado: falha.
    - Solução: salvar imagem diretamente como .PPM com Pillow — evita
      completamente a dependência do ImageMagick.
    - Se falhar mesmo assim: sudo apt install imagemagick

  RSS (RSS_demo):
    - Mesma questão do DISF: path absoluto resolve.

Âncora de path:
    _BENCHMARK_ROOT é resolvido como absoluto relativo a este arquivo
    (methods/tier3_imscience.py -> tcc2_superpixel/extern/superpixel-benchmark)
    para não depender do cwd do processo que chama o código.
"""

import subprocess
import tempfile
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .base import SuperpixelMethod, register

# Âncora absoluta: este arquivo está em tcc2_superpixel/methods/
_THIS_DIR     = Path(__file__).resolve().parent   # .../tcc2_superpixel/methods
_PROJECT_ROOT = _THIS_DIR.parent                  # .../tcc2_superpixel
_BENCHMARK_ROOT = _PROJECT_ROOT / "extern" / "superpixel-benchmark"

# Diretório de trabalho para arquivos temporários passados aos binários.
# NÃO usar /tmp (tmpfs) no WSL — os binários IMScience falham com
# "stat: No such file or directory" em tmpfs.
# Usar diretório real no filesystem ext4 do home do usuário Linux.
_WORK_DIR = Path.home() / ".tcc2_tmp"
_WORK_DIR.mkdir(exist_ok=True)


def set_benchmark_root(path: str):
    """Permite sobrescrever o caminho do benchmark (deve ser absoluto)."""
    global _BENCHMARK_ROOT
    _BENCHMARK_ROOT = Path(path).resolve()


def get_benchmark_root() -> Path:
    return _BENCHMARK_ROOT


# ─────────────────────────────────────────────────────────────────
# Utilitários internos
# ─────────────────────────────────────────────────────────────────

def _save_temp_ppm(image: np.ndarray) -> Path:
    """
    Salva imagem uint8 como PPM em _WORK_DIR (~/.tcc2_tmp/).
    PPM é lido nativamente pelos binários ISF/DISF/RSS.
    Usa apenas os 3 primeiros canais (RGB).
    IMPORTANTE: usar _WORK_DIR (ext4 real), não /tmp (tmpfs),
    porque os binários IMScience falham com stat() em tmpfs no WSL.
    """
    path = _WORK_DIR / f"input_{os.getpid()}.ppm"
    img_rgb = image[..., :3] if (image.ndim == 3 and image.shape[-1] >= 3) else image
    Image.fromarray(img_rgb.astype(np.uint8)).save(path)
    return path


def _save_temp_png(image: np.ndarray) -> Path:
    """
    Salva imagem uint8 como PNG em _WORK_DIR (~/.tcc2_tmp/).
    Mesmo critério: ext4 real, não tmpfs.
    """
    path = _WORK_DIR / f"input_{os.getpid()}.png"
    img_rgb = image[..., :3] if (image.ndim == 3 and image.shape[-1] >= 3) else image
    Image.fromarray(img_rgb.astype(np.uint8)).save(path)
    return path


def _read_pgm_labels(path: Path) -> np.ndarray:
    """Lê PGM de labels (P2/P5) como array int32."""
    img = Image.open(path)
    return np.array(img).astype(np.int32)


def _relabel(labels: np.ndarray) -> np.ndarray:
    """Renumera IDs para 0..K-1 contíguos."""
    flat = labels.ravel()
    unique = np.unique(flat)
    mapping = {old: new for new, old in enumerate(unique)}
    return np.vectorize(mapping.get)(flat).reshape(labels.shape).astype(np.int32)


def _run(cmd: list, cwd: Path = None, timeout: int = 180) -> subprocess.CompletedProcess:
    """Roda comando com paths como strings absolutas."""
    str_cmd = [str(c) for c in cmd]
    result = subprocess.run(
        str_cmd,
        capture_output=True, text=True, timeout=timeout,
        cwd=str(cwd) if cwd else None,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Binário falhou (returncode={result.returncode}):\n"
            f"CMD: {' '.join(str_cmd)}\n"
            f"STDOUT: {result.stdout.strip()}\n"
            f"STDERR: {result.stderr.strip()}"
        )
    return result


def _find_output(stem: str, search_dir: Path, suffixes=(".pgm",)) -> Path:
    """
    Procura o arquivo de saída gerado pelo binário.
    Alguns binários ignoram --label e criam o arquivo com nome derivado
    da imagem de entrada no cwd ou ao lado dela.
    """
    for suffix in suffixes:
        # Caminho exato passado como --label
        p = search_dir / (stem + suffix)
        if p.exists():
            return p
        # Variação sem extensão duplicada
        p2 = search_dir / stem
        if p2.exists():
            return p2
    # Busca qualquer .pgm recém-criado no diretório
    candidates = sorted(search_dir.glob("*.pgm"), key=lambda f: f.stat().st_mtime, reverse=True)
    if candidates:
        return candidates[0]
    raise FileNotFoundError(
        f"Arquivo de saída não encontrado em {search_dir} para stem='{stem}'"
    )


# ─────────────────────────────────────────────────────────────────
# DISF — Dynamic and Iterative Spanning Forest
# ─────────────────────────────────────────────────────────────────
@register
class DISF(SuperpixelMethod):
    """
    Dynamic and Iterative Spanning Forest.
    Binário: {benchmark}/methods/DISF/bin/DISF_demo

    CLI: DISF_demo --img <path> --n0 <N0> --nf <Nf> --label <out.pgm>

    Referência: Belém et al., IEEE Signal Processing Letters 2020.
    """

    name = "DISF"

    def __init__(self, n_superpixels: int, n_0: int = 8000, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.n_0 = max(n_0, n_superpixels)

    def segment(self, image: np.ndarray) -> np.ndarray:
        binary = (_BENCHMARK_ROOT / "methods" / "DISF" / "bin" / "DISF_demo").resolve()
        if not binary.exists():
            raise FileNotFoundError(
                f"Binário DISF não encontrado em:\n  {binary}\n"
                f"Compile com: cd {binary.parent.parent} && make"
            )

        pid      = os.getpid()
        in_path  = _WORK_DIR / f"disf_{pid}.png"
        out_dir  = _WORK_DIR / f"disf_{pid}_out"
        out_dir.mkdir(exist_ok=True)

        img_rgb = image[..., :3] if (image.ndim == 3 and image.shape[-1] >= 3) else image
        Image.fromarray(img_rgb.astype(np.uint8)).save(in_path)

        try:
            _run([binary,
                  "--img",   str(in_path),
                  "--n0",    str(self.n_0),
                  "--nf",    str(self.n_superpixels),
                  "--label", str(out_dir)])
            # O binário gera {out_dir}/{stem_img}.pgm onde stem inclui ponto residual.
            # Ex: entrada "disf_123.png" → saída "disf_123..pgm"
            # Solução robusta: pegar qualquer .pgm gerado no diretório.
            pgm_files = list(out_dir.glob("*.pgm"))
            if not pgm_files:
                raise FileNotFoundError(f"DISF não gerou .pgm em {out_dir}")
            labels = _read_pgm_labels(pgm_files[0])
        finally:
            in_path.unlink(missing_ok=True)
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            try:
                out_dir.rmdir()
            except OSError:
                pass

        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# ISF — Iterative Spanning Forest
# ─────────────────────────────────────────────────────────────────
@register
class ISF(SuperpixelMethod):
    """
    Iterative Spanning Forest Framework (superpixels 2D).
    Binário: {benchmark}/methods/ISF/bin/superpixels

    CLI: superpixels --img <path.ppm> --k <K> [--alpha --sampling --cost] --label <out.pgm>

    IMPORTANTE: o binário usa ImageMagick 'convert' internamente quando
    recebe PNG. Passamos .PPM diretamente via Pillow para evitar essa dependência.
    Se mesmo assim falhar: sudo apt install imagemagick

    Referência: Vargas-Muñoz et al., TIP 2019.
    """

    name = "ISF"

    def __init__(self, n_superpixels: int, alpha: float = 0.5,
                 sampling: int = 1, cost: int = 0, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.alpha    = alpha
        self.sampling = sampling
        self.cost     = cost

    def segment(self, image: np.ndarray) -> np.ndarray:
        binary = (_BENCHMARK_ROOT / "methods" / "ISF" / "bin" / "superpixels").resolve()
        if not binary.exists():
            raise FileNotFoundError(
                f"Binário ISF não encontrado em:\n  {binary}\n"
                f"Compile com: cd {binary.parent.parent} && make"
            )

        pid     = os.getpid()
        in_path = _WORK_DIR / f"isf_{pid}.ppm"
        out_dir = _WORK_DIR / f"isf_{pid}_out"
        out_dir.mkdir(exist_ok=True)

        img_rgb = image[..., :3] if (image.ndim == 3 and image.shape[-1] >= 3) else image
        Image.fromarray(img_rgb.astype(np.uint8)).save(in_path)

        try:
            _run([binary,
                  "--img",      str(in_path),
                  "--k",        str(self.n_superpixels),
                  "--alpha",    str(self.alpha),
                  "--sampling", str(self.sampling),
                  "--cost",     str(self.cost),
                  "--label",    str(out_dir)])
            pgm_files = list(out_dir.glob("*.pgm"))
            if not pgm_files:
                raise FileNotFoundError(f"ISF não gerou .pgm em {out_dir}")
            labels = _read_pgm_labels(pgm_files[0])
        finally:
            in_path.unlink(missing_ok=True)
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            try:
                out_dir.rmdir()
            except OSError:
                pass

        return _relabel(labels)


# ─────────────────────────────────────────────────────────────────
# RSS — Rooted Spanning Superpixels
# ─────────────────────────────────────────────────────────────────
@register
class RSS(SuperpixelMethod):
    """
    Rooted Spanning Superpixels.
    Binário: {benchmark}/methods/RSS/RSS_demo

    CLI: RSS_demo --img <path> --k <K> [--function --lambda --sigma ...] --label <out.pgm>

    Referência: Chai, IJCV 2020.
    """

    name = "RSS"

    def __init__(self, n_superpixels: int, function: int = 0,
                 lambda_: float = 3.0, sigma: float = 1.0,
                 perturb_seeds: int = 0, parallel: int = 0, **kwargs):
        super().__init__(n_superpixels, **kwargs)
        self.function      = function
        self.lambda_       = lambda_
        self.sigma         = sigma
        self.perturb_seeds = perturb_seeds
        self.parallel      = parallel

    def segment(self, image: np.ndarray) -> np.ndarray:
        binary = (_BENCHMARK_ROOT / "methods" / "RSS" / "RSS_demo").resolve()
        if not binary.exists():
            raise FileNotFoundError(
                f"Binário RSS não encontrado em:\n  {binary}\n"
                f"Compile com: cd {binary.parent} && make"
            )

        pid     = os.getpid()
        in_path = _WORK_DIR / f"rss_{pid}.ppm"
        out_dir = _WORK_DIR / f"rss_{pid}_out"
        out_dir.mkdir(exist_ok=True)

        img_rgb = image[..., :3] if (image.ndim == 3 and image.shape[-1] >= 3) else image
        Image.fromarray(img_rgb.astype(np.uint8)).save(in_path)

        try:
            _run([binary,
                  "--img",           str(in_path),
                  "--k",             str(self.n_superpixels),
                  "--function",      str(self.function),
                  "--lambda",        str(self.lambda_),
                  "--sigma",         str(self.sigma),
                  "--perturb-seeds", str(self.perturb_seeds),
                  "--parallel",      str(self.parallel),
                  "--label",         str(out_dir)])
            pgm_files = list(out_dir.glob("*.pgm"))
            if not pgm_files:
                raise FileNotFoundError(f"RSS não gerou .pgm em {out_dir}")
            labels = _read_pgm_labels(pgm_files[0])
        finally:
            in_path.unlink(missing_ok=True)
            for f in out_dir.glob("*"):
                f.unlink(missing_ok=True)
            try:
                out_dir.rmdir()
            except OSError:
                pass

        return _relabel(labels)
