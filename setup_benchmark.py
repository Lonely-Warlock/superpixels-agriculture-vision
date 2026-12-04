#!/usr/bin/env python3
"""
setup_benchmark.py
Clona o repositório IMScience/superpixel-benchmark,
compila todos os métodos e verifica dependências Python.

Uso:
    python setup_benchmark.py
    python setup_benchmark.py --skip_compile   # só clona, não compila
    python setup_benchmark.py --check_only     # só verifica dependências
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Garante saída UTF-8 no Windows (cp1252 não suporta os símbolos usados abaixo).
# Necessário em terminais como Git Bash / MINGW64 / cmd.exe.
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


BENCHMARK_URL = "https://github.com/IMScience-PPGINF-PucMinas/superpixel-benchmark.git"
BENCHMARK_DIR = Path("extern/superpixel-benchmark")

# Binários esperados após compilação.
# ERS, ETPS e GMMSP NÃO geram binário C++ neste benchmark (apenas
# MATLAB/MEX) — ver methods/tier2_binary.py. Ficam de fora desta checagem.
EXPECTED_BINARIES = {
    "DISF": BENCHMARK_DIR / "methods" / "DISF" / "bin" / "DISF_demo",
    "ISF":  BENCHMARK_DIR / "methods" / "ISF" / "bin" / "superpixels",
    "RSS":  BENCHMARK_DIR / "methods" / "RSS" / "RSS_demo",
}

PYTHON_DEPS = [
    "numpy", "skimage", "sklearn", "PIL",
    "tqdm", "yaml", "pandas", "matplotlib", "scipy",
]


def check_python_deps():
    print("\n── Verificando dependências Python ──")
    missing = []
    for dep in PYTHON_DEPS:
        try:
            __import__(dep if dep != "skimage" else "skimage.segmentation")
            print(f"  ✓ {dep}")
        except ImportError:
            print(f"  ✗ {dep}  ← FALTANDO")
            missing.append(dep)

    if missing:
        print(f"\n  Instale com: pip install -r requirements.txt")
    else:
        print("\n  Todas as dependências OK.")
    return len(missing) == 0


def check_system_deps():
    """Verifica se OpenCV e CMake estão disponíveis (necessário para compilação)."""
    import shutil

    print("\n── Verificando dependências do sistema ──")
    ok = True

    for tool in ["cmake", "make", "g++"]:
        if shutil.which(tool):
            print(f"  ✓ {tool}")
        else:
            print(f"  ✗ {tool}  ← FALTANDO")
            ok = False

    # OpenCV (via pkg-config) — só tenta se pkg-config existir
    pkg_config = shutil.which("pkg-config")
    if pkg_config:
        result = subprocess.run(
            [pkg_config, "--modversion", "opencv4"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"  ✓ OpenCV 4.x ({result.stdout.strip()})")
        else:
            print("  ✗ OpenCV 4.x  ← FALTANDO")
            print("    Ubuntu: sudo apt install libopencv-dev")
            ok = False
    else:
        print("  ✗ pkg-config  ← FALTANDO (não é possível verificar OpenCV)")
        ok = False

    if not ok:
        if sys.platform == "win32":
            print("\n  ⚠  Estas ferramentas não existem nativamente no Windows.")
            print("     O benchmark IMScience é C/C++ para Linux e precisa do WSL:")
            print("       1. wsl --install  (PowerShell como administrador, reiniciar)")
            print("       2. Abrir Ubuntu (WSL) e rodar:")
            print("          sudo apt update && sudo apt install -y \\")
            print("              cmake build-essential libopencv-dev libboost-all-dev pkg-config")
            print("       3. Rodar este projeto DE DENTRO do WSL, não do Git Bash/Windows.")
            print("          O dataset em C:\\... fica acessível em /mnt/c/... no WSL.")
        elif sys.platform == "darwin":
            print("\n  ⚠  No macOS, instale as ferramentas com o Homebrew:")
            print("       xcode-select --install")
            print("       brew install cmake opencv boost pkg-config")
            print("     Sem isso a interface continua funcionando com os 7 métodos")
            print("     que não dependem de compilação.")
        else:
            print("\n  ⚠  Compile manualmente:")
            print("     sudo apt install cmake build-essential libopencv-dev libboost-all-dev pkg-config")
    return ok


def clone_benchmark():
    print("\n── Clonando superpixel-benchmark ──")
    if BENCHMARK_DIR.exists():
        print(f"  Diretório já existe: {BENCHMARK_DIR}")
        print("  Atualizando via git pull...")
        subprocess.run(["git", "-C", str(BENCHMARK_DIR), "pull"], check=True)
    else:
        BENCHMARK_DIR.parent.mkdir(parents=True, exist_ok=True)
        print(f"  Clonando {BENCHMARK_URL} → {BENCHMARK_DIR}")
        subprocess.run(
            ["git", "clone", "--depth=1", BENCHMARK_URL, str(BENCHMARK_DIR)],
            check=True
        )
    print("  ✓ Repositório pronto.")


def compile_benchmark():
    print("\n── Compilando binários ──")
    print("  Executando: bash make.sh")
    print("  (Isso pode demorar alguns minutos...)\n")

    result = subprocess.run(
        ["bash", "make.sh"],
        cwd=str(BENCHMARK_DIR),
        capture_output=False,  # mostrar output em tempo real
    )

    if result.returncode != 0:
        print("\n  ✗ Compilação falhou. Verifique os erros acima.")
        print("  Dica: compile método por método em methods/<METODO>/ com 'make'")
        return False

    print("\n  ✓ Compilação concluída.")
    return True


def verify_binaries():
    print("\n── Verificando binários compilados ──")
    all_ok = True
    for name, path in EXPECTED_BINARIES.items():
        if path.exists():
            print(f"  ✓ {name:8s} → {path}")
        else:
            print(f"  ✗ {name:8s} → {path}  ← NÃO ENCONTRADO")
            all_ok = False

    if not all_ok:
        print("\n  Para compilar método individual:")
        print("  cd extern/superpixel-benchmark/methods/<METODO> && make")

    # Tier 1 — skimage (não precisa de binário)
    print("\n  Tier 1 (skimage) — sem binários necessários:")
    try:
        from skimage.segmentation import slic, felzenszwalb
        print("  ✓ SLIC, SNIC, GRID, Felzenszwalb (skimage)")
    except ImportError:
        print("  ✗ scikit-image não instalado")
        all_ok = False

    return all_ok


def print_summary(py_ok, bin_ok):
    print("\n" + "="*50)
    print("SUMÁRIO DE SETUP")
    print("="*50)
    print(f"  Python deps: {'✓ OK' if py_ok else '✗ INCOMPLETO'}")
    print(f"  Binários:    {'✓ OK' if bin_ok else '⚠  PARCIAL'}")
    print()

    if py_ok and bin_ok:
        print("  ✅ Setup completo! Para rodar o experimento:")
        print("     python run_experiment.py --config config.yaml --max_images 10 --dry_run")
        print("     python run_experiment.py --config config.yaml --max_images 10")
    else:
        print("  ⚠  Setup incompleto. Veja mensagens acima.")

    print()
    print("  Métodos disponíveis sem compilação (Tier 1):")
    print("     SLIC, SNIC, GRID, Felzenszwalb")
    print()
    print("  Para rodar só Tier 1 rapidamente:")
    print("     python run_experiment.py --config config.yaml --methods SLIC SNIC GRID Felzenszwalb")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--skip_compile", action="store_true")
    p.add_argument("--check_only", action="store_true")
    args = p.parse_args()

    if args.check_only:
        py_ok = check_python_deps()
        bin_ok = verify_binaries()
        print_summary(py_ok, bin_ok)
        sys.exit(0)

    py_ok = check_python_deps()
    sys_ok = check_system_deps()

    if not sys_ok and sys.platform == "win32":
        print("\n" + "="*50)
        print("AVISO: ambiente Windows sem ferramentas de compilação C/C++.")
        print("="*50)
        print("Os métodos Tier 3 (DISF, ISF, RSS) exigem compilação em Linux")
        print("e NÃO podem ser usados direto do Windows.")
        print()
        print("Opções:")
        print("  A) Instalar WSL e rodar este projeto de dentro do WSL")
        print("     (veja instruções acima)")
        print("  B) Por agora, usar apenas os métodos Tier 1 (skimage,")
        print("     sem compilação): SLIC, SNIC, GRID, Felzenszwalb")
        print()
        print("Para seguir com Tier 1 apenas, rode:")
        print('  python run_experiment.py --config config.yaml \\')
        print('      --methods SLIC SNIC GRID Felzenszwalb')
        print()
        bin_ok = verify_binaries()
        print_summary(py_ok, bin_ok)
        sys.exit(0)

    if not args.skip_compile and sys_ok:
        clone_benchmark()
        compile_ok = compile_benchmark()
    else:
        clone_benchmark()
        compile_ok = False

    bin_ok = verify_binaries()
    print_summary(py_ok, bin_ok)
