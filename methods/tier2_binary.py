"""
methods/tier2_binary.py

STATUS ATUALIZADO (após diagnóstico no benchmark IMScience):

No repositório superpixel-benchmark, os métodos ERS, ETPS e GMMSP estão
disponíveis APENAS como código MATLAB/MEX (.m / .mex), sem binário C++
executável via make.sh:

  - ERS:   methods/ERS/ERS.m + ERS/mex_ers.mex  (requer MATLAB/Octave)
  - ETPS:  apenas Makefile/CMakeLists, sem fonte C++ que gere executável
  - GMMSP: methods/GMMSP/GMMSP.m + src/*.m      (requer MATLAB/Octave)

Portanto, esses 3 métodos NÃO estão disponíveis nesta configuração sem
instalar Octave e adaptar os wrappers MEX (fora do escopo atual).

Alternativas adotadas no projeto:
  - ERS (baseado em grafo, otimização de entropia): sem substituto direto.
    Pode ser citado na revisão de literatura, mas não rodado empiricamente
    nesta versão. Caso necessário no futuro, ver:
      https://github.com/mingyuliutw/EntropyRateSuperpixel (MATLAB original)
      Requer Octave: sudo apt install octave octave-image
  - ETPS (boundary-evolution): coberto conceitualmente por GRID (Tier 1) +
    DISF (Tier 3, boundary-adaptive).
  - GMMSP (distribuição Gaussiana): SEM substituto direto nos Tiers atuais.

Os 7 métodos efetivamente disponíveis no projeto são:
  Tier 1 (skimage):        SLIC, SNIC, GRID, Felzenszwalb
  Tier 3 (C++ IMScience):   DISF, ISF, RSS

Esses 7 já cobrem as principais categorias da taxonomia de Barcelos et al.
2024: clustering por vizinhança (SLIC/SNIC), grid baseline (GRID),
grafo/MST (Felzenszwalb), e path-based/spanning-forest (DISF/ISF/RSS).

Este módulo permanece como placeholder para set_benchmark_root(), usado
também por tier3_imscience.py, e para eventual adição futura de ERS via
Octave.
"""

from pathlib import Path

# Âncora absoluta — mesmo padrão de tier3_imscience.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BENCHMARK_ROOT = _PROJECT_ROOT / "extern" / "superpixel-benchmark"


def set_benchmark_root(path: str):
    """
    Sobrescreve o caminho do benchmark.
    Propaga para tier3_imscience também (ambos usam _BENCHMARK_ROOT).
    """
    global _BENCHMARK_ROOT
    _BENCHMARK_ROOT = Path(path).resolve()
    from . import tier3_imscience
    tier3_imscience._BENCHMARK_ROOT = _BENCHMARK_ROOT


def get_benchmark_root() -> Path:
    return _BENCHMARK_ROOT


# ─────────────────────────────────────────────────────────────────
# Placeholder informativo: se alguém tentar instanciar ERS/ETPS/GMMSP
# via get_method(), receberá um erro explicativo em vez de
# "método não registrado".
# ─────────────────────────────────────────────────────────────────

UNAVAILABLE_METHODS = {
    "ERS": (
        "ERS está disponível apenas como MATLAB/MEX no superpixel-benchmark "
        "(methods/ERS/ERS.m + mex_ers.mex). Requer Octave + octave-image "
        "para rodar fora do MATLAB. Não implementado nesta versão."
    ),
    "ETPS": (
        "ETPS não possui binário C++ compilável no superpixel-benchmark "
        "(apenas Makefile/CMakeLists sem fonte). Não implementado nesta versão."
    ),
    "GMMSP": (
        "GMMSP está disponível apenas como MATLAB (.m) no superpixel-benchmark "
        "(methods/GMMSP/GMMSP.m + src/*.m). Requer Octave + octave-image. "
        "Não implementado nesta versão."
    ),
}


def check_unavailable(name: str):
    """Levanta erro explicativo se o método pedido for um dos indisponíveis."""
    if name in UNAVAILABLE_METHODS:
        raise NotImplementedError(
            f"Método '{name}' não está disponível nesta configuração.\n"
            f"{UNAVAILABLE_METHODS[name]}\n\n"
            f"Métodos disponíveis: SLIC, SNIC, GRID, Felzenszwalb, DISF, ISF, RSS"
        )
