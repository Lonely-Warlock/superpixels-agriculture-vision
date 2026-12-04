#!/usr/bin/env python3
"""
diagnose_binaries.py
Varre extern/superpixel-benchmark/methods/ e lista todos os arquivos
executáveis encontrados (após bash make.sh), para descobrirmos os
nomes/caminhos reais dos binários de cada método.

Uso:
    python3 diagnose_binaries.py
    python3 diagnose_binaries.py --methods ERS ETPS GMMSP DISF ISF RSS
"""

import argparse
import os
import stat
import sys
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parent.parent / "extern" / "superpixel-benchmark" / "methods"

TARGET_METHODS = ["ERS", "ETPS", "GMMSP", "DISF", "ISF", "RSS"]


def is_executable(path: Path) -> bool:
    if not path.is_file():
        return False
    if path.suffix in {".py", ".sh", ".md", ".txt", ".cmake", ".o", ".a",
                       ".c", ".cpp", ".h", ".hpp", ".cfg", ".json", ".yml",
                       ".yaml", ".png", ".pgm", ".ppm", ".jpg"}:
        return False
    st = path.stat()
    return bool(st.st_mode & stat.S_IXUSR)


def scan_method(method: str):
    method_dir = BENCHMARK_ROOT / method
    print(f"\n{'='*60}")
    print(f"  {method}  →  {method_dir}")
    print(f"{'='*60}")

    if not method_dir.exists():
        print("  [pasta não existe]")
        return

    found = []
    for root, dirs, files in os.walk(method_dir):
        # Pular pastas pesadas/irrelevantes
        dirs[:] = [d for d in dirs if d not in {".git", "__pycache__", "obj", "CMakeFiles"}]
        for f in files:
            p = Path(root) / f
            if is_executable(p):
                rel = p.relative_to(method_dir)
                found.append(rel)

    if found:
        for rel in sorted(found):
            print(f"  [EXEC] {rel}")
    else:
        print("  Nenhum executável encontrado.")

    # Também listar Makefile/CMakeLists para entender estrutura
    for f in ["Makefile", "CMakeLists.txt", "run.sh", "demo.sh"]:
        if (method_dir / f).exists():
            print(f"  [build file] {f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--methods", nargs="+", default=TARGET_METHODS)
    args = p.parse_args()

    if not BENCHMARK_ROOT.exists():
        print(f"ERRO: {BENCHMARK_ROOT} não existe. Rode setup_benchmark.py primeiro.")
        sys.exit(1)

    for m in args.methods:
        scan_method(m)

    print("\n" + "="*60)
    print("Copie a saída acima e me envie para eu ajustar os wrappers.")
    print("="*60)
