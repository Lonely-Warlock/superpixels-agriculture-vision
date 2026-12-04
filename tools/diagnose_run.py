#!/usr/bin/env python3
"""
diagnose_run.py
Testa DISF, ISF e RSS manualmente com imagens PNG/PPM reais,
mostrando stdout/stderr completo e o que foi criado no filesystem.

Uso:
    python3 diagnose_run.py
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "extern" / "superpixel-benchmark" / "methods"

BINARIES = {
    "DISF": ROOT / "DISF" / "bin" / "DISF_demo",
    "ISF":  ROOT / "ISF"  / "bin" / "superpixels",
    "RSS":  ROOT / "RSS"  / "RSS_demo",
}


def make_png(path: Path, size: int = 64):
    arr = np.random.default_rng(42).integers(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    print(f"    PNG salvo: {path}  ({path.stat().st_size} bytes)")


def make_ppm(path: Path, size: int = 64):
    arr = np.random.default_rng(42).integers(0, 255, (size, size, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    print(f"    PPM salvo: {path}  ({path.stat().st_size} bytes)")


def run_cmd(cmd: list, cwd: Path = None) -> tuple[int, str, str]:
    result = subprocess.run(
        [str(c) for c in cmd],
        capture_output=True, text=True, timeout=30,
        cwd=str(cwd) if cwd else None
    )
    return result.returncode, result.stdout, result.stderr


def report(name, returncode, stdout, stderr, before_files, after_dir):
    print(f"  returncode: {returncode}")
    if stdout.strip():
        print(f"  STDOUT: {stdout.strip()[:300]}")
    if stderr.strip():
        print(f"  STDERR: {stderr.strip()[:300]}")
    new = set(Path(after_dir).rglob("*")) - before_files
    if new:
        for f in sorted(new):
            sz = f.stat().st_size if f.is_file() else "dir"
            print(f"  CRIOU: {f}  ({sz} bytes)")
    else:
        print(f"  NADA criado em {after_dir}")


def section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ─────────────────────────────────────────────────────────────────
# DISF
# ─────────────────────────────────────────────────────────────────
def test_disf(tmp: Path):
    section("DISF")
    binary = BINARIES["DISF"]
    if not binary.exists():
        print(f"  SKIP: {binary} nao existe"); return

    img = tmp / "img.png"
    out = tmp / "out.pgm"
    make_png(img)

    print("\n  -- tentativa 1: --label path absoluto, cwd=tmp --")
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img, "--n0", "500", "--nf", "50", "--label", out], cwd=tmp)
    report("DISF-1", rc, so, se, before, tmp)

    print("\n  -- tentativa 2: sem --label --")
    img2 = tmp / "img2.png"; make_png(img2)
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img2, "--n0", "500", "--nf", "50"], cwd=tmp)
    report("DISF-2", rc, so, se, before, tmp)

    # Tentativa 3: cwd = pasta do binário (casos onde escrevem ao lado do exe)
    print("\n  -- tentativa 3: cwd = pasta do binário --")
    bin_dir = binary.parent
    before = set(bin_dir.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img.resolve(), "--n0", "500", "--nf", "50",
                          "--label", (bin_dir / "out3.pgm").resolve()], cwd=bin_dir)
    report("DISF-3", rc, so, se, before, bin_dir)
    (bin_dir / "out3.pgm").unlink(missing_ok=True)


# ─────────────────────────────────────────────────────────────────
# ISF
# ─────────────────────────────────────────────────────────────────
def test_isf(tmp: Path):
    section("ISF")
    binary = BINARIES["ISF"]
    if not binary.exists():
        print(f"  SKIP: {binary} nao existe"); return

    convert = shutil.which("convert")
    print(f"  ImageMagick 'convert': {'OK -> ' + convert if convert else 'NAO ENCONTRADO (sudo apt install imagemagick)'}")

    # ISF usa 'convert' internamente para PNG -> PPM. Testar PPM diretamente.
    img_png = tmp / "img.png"; make_png(img_png)
    img_ppm = tmp / "img.ppm"; make_ppm(img_ppm)
    out     = tmp / "isf_out.pgm"

    print("\n  -- ISF com .png (espera convert instalado) --")
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img_png, "--k", "50", "--label", out], cwd=tmp)
    report("ISF-png", rc, so, se, before, tmp)

    print("\n  -- ISF com .ppm (evita convert) --")
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img_ppm, "--k", "50", "--label", out], cwd=tmp)
    report("ISF-ppm", rc, so, se, before, tmp)


# ─────────────────────────────────────────────────────────────────
# RSS
# ─────────────────────────────────────────────────────────────────
def test_rss(tmp: Path):
    section("RSS")
    binary = BINARIES["RSS"]
    if not binary.exists():
        print(f"  SKIP: {binary} nao existe"); return

    img = tmp / "img.png"
    out = tmp / "rss_out.pgm"
    make_png(img)

    print("\n  -- tentativa 1: --label path absoluto --")
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img, "--k", "50", "--label", out], cwd=tmp)
    report("RSS-1", rc, so, se, before, tmp)

    print("\n  -- tentativa 2: sem --label --")
    img2 = tmp / "img2.png"; make_png(img2)
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img2, "--k", "50"], cwd=tmp)
    report("RSS-2", rc, so, se, before, tmp)

    # Tentativa 3: .ppm
    img_ppm = tmp / "img.ppm"; make_ppm(img_ppm)
    out2    = tmp / "rss_out2.pgm"
    print("\n  -- RSS com .ppm --")
    before = set(tmp.rglob("*"))
    rc, so, se = run_cmd([binary, "--img", img_ppm, "--k", "50", "--label", out2], cwd=tmp)
    report("RSS-ppm", rc, so, se, before, tmp)


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="tcc2_diag_") as tmp:
        tmp = Path(tmp)
        print(f"Dir temp: {tmp}")
        test_disf(tmp)
        test_isf(tmp)
        test_rss(tmp)
    print("\nFim do diagnostico.")
