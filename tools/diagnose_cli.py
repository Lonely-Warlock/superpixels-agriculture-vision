#!/usr/bin/env python3
"""
diagnose_cli.py
Para os binários C++ realmente disponíveis (DISF, ISF, RSS), tenta
descobrir a interface de linha de comando rodando sem argumentos
ou com --help, e mostra as primeiras linhas do main/demo source
para confirmarmos a ordem dos argumentos.

Uso:
    python3 diagnose_cli.py
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "extern" / "superpixel-benchmark" / "methods"

BINARIES = {
    "DISF": ROOT / "DISF" / "bin" / "DISF_demo",
    "ISF_superpixels": ROOT / "ISF" / "bin" / "superpixels",
    "ISF_supervoxels": ROOT / "ISF" / "bin" / "supervoxels",
    "RSS": ROOT / "RSS" / "RSS_demo",
}

# Possíveis arquivos-fonte com a definição de argumentos (main/demo)
SOURCE_HINTS = {
    "DISF": ["DISF_demo.c", "src/DISF_demo.c", "demo/DISF_demo.c"],
    "ISF": ["main.cpp", "src/main.cpp", "iftSuperpixels.c", "demo/iftSuperpixels.c"],
    "RSS": ["RSS_demo.cpp", "main.cpp", "src/main.cpp", "RSS_demo.c"],
}


def try_run(binary: Path, args: list[str]) -> str:
    try:
        result = subprocess.run(
            [str(binary)] + args,
            capture_output=True, text=True, timeout=10
        )
        out = (result.stdout + result.stderr).strip()
        return out if out else "(sem saída)"
    except subprocess.TimeoutExpired:
        return "(timeout — provavelmente esperando input/rodando)"
    except Exception as e:
        return f"(erro: {e})"


def find_source(method_dir: Path, hints: list[str]) -> Path | None:
    for h in hints:
        p = method_dir / h
        if p.exists():
            return p
    # busca recursiva por arquivos com 'demo' ou 'main' no nome
    for pattern in ["*demo*.c*", "*main*.c*", "*Demo*.c*"]:
        matches = list(method_dir.rglob(pattern))
        if matches:
            return matches[0]
    return None


def main():
    for name, binpath in BINARIES.items():
        print(f"\n{'='*60}")
        print(f"  {name}  →  {binpath}")
        print(f"{'='*60}")

        if not binpath.exists():
            print("  [binário não existe]")
            continue

        print("\n  --- Rodando sem argumentos ---")
        print(" ", try_run(binpath, []).replace("\n", "\n  "))

        print("\n  --- Rodando com --help ---")
        print(" ", try_run(binpath, ["--help"]).replace("\n", "\n  "))

    # Mostrar fontes para confirmar argumentos
    print("\n\n" + "#"*60)
    print("# FONTES (main/demo) — primeiras 80 linhas")
    print("#"*60)

    for method, hints in SOURCE_HINTS.items():
        method_dir = ROOT / method
        src = find_source(method_dir, hints)
        print(f"\n{'='*60}")
        print(f"  {method}  →  {src}")
        print(f"{'='*60}")
        if src is None:
            print("  [fonte não encontrada]")
            continue
        lines = src.read_text(errors="replace").splitlines()
        for line in lines[:80]:
            print(" ", line)


if __name__ == "__main__":
    main()
