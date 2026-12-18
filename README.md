# Superpixels no Agriculture-Vision 2021

Avaliação de 10 métodos de segmentação em superpixels para detecção de anomalias
agrícolas em imagens aéreas de drone com 4 canais (RGB + NIR).

Trabalho de Conclusão de Curso II — Victor Monteiro Martinelli Grataroli,
orientação do Prof. Silvio Jamil F. Guimarães.
Laboratory of Image and Multimedia Data Science (IMScience), PUC Minas.

![Interface de demonstração](docs/demo.png)

O repositório tem duas partes:

- **Interface de demonstração** (`app.py`): segmenta um tile com os métodos escolhidos,
  calcula as métricas do experimento e mostra onde cada método acerta a anomalia.
  Também exibe o ranking final e, com os CSVs do experimento, o mIoU por escala e o IoU por classe.
- **Achados** (página da interface): os seis resultados centrais do TCC, um por aba —
  a grade vence porque o mIoU mede vazamento, o vazamento visto num tile, o efeito da
  classe, o SLIC da v4 que virava grade (e a correção com o SLICO), o NIR e a inversão com gabarito exato. Funciona sem o
  dataset; com ele, a aba de vazamento usa o tile real de *endrow* do artigo.
- **Classificador** (página da interface): o experimento da versão corrigida — cada
  superpixel é classificado por um modelo treinado e os métodos são comparados pelo
  desempenho desse modelo, ao lado do teto (rotulagem pelo gabarito). Com o dataset,
  classifica ao vivo um tile real com os modelos de `demo/models/`.
- **Experimento** (`run_experiment.py`): roda os 10 métodos sobre um split inteiro do
  Agriculture-Vision e grava os resultados em CSV, com retomada automática se for interrompido.

## Versão corrigida (dez/2026)

- **SLIC corrigido.** Na versão entregue à banca (v4) o SLIC recebia RGBN com m = 10; como o
  scikit-image reescala a entrada para [0, 1] e só converte para Lab com 3 canais, ele
  devolvia a grade de inicialização. Com m = 10 em unidades Lab (v5), ele colapsava nas linhas
  de plantio finas (17 superpixels para k = 500 num tile; 31% dos tiles da subamostra com
  menos de 250), como o SLIC do OpenCV. A versão final usa o **SLICO** (variante sem
  parâmetro de Achanta et al.) sobre o Lab (`methods/tier1_skimage.py`; `SLIC_v4` e `SLIC_v5`
  reproduzem as versões antigas). O SNIC usa `pysnic`.
- **SLIC, SNIC e Quickshift refeitos nas 18.334 imagens** do val, k ∈ {200, 500, 1000}
  (`experiments/reeval.py`, `experiments/ranking_completo.py`): o ranking do experimento
  principal (`demo/data/ranking_final.csv`) passa a ter os 10 métodos no conjunto completo,
  com SNIC 1.º, SLIC 2.º e GRID 3.º. O ranking da versão da banca fica em
  `demo/data/ranking_banca_v4.csv`. As análises complementares (`results/controlled/`) usam
  o SLICO; `SLIC_v4` e `SLIC_LabNIR` aparecem como linhas extras nos CSVs.
- **Classificação de superpixels** (`experiments/clf_features.py`, `clf_full.py`,
  `clf_export.py`): 5.000 tiles de treino e as 18.334 imagens do val, talhões distintos, um
  HistGradientBoosting por anomalia sobre 40 atributos. O classificador retém só 21–24% do
  teto (mIoU-a 0,181–0,192). A ordem do teto não se mantém (Spearman 0,19): o GRID fica em
  último e o SEEDS lidera, com sete métodos empatados, entre eles o SLIC (`demo/data/classificador/`).

![Página Classificador](docs/classificador.png)

![Classificador: mIoU das anomalias e posição no teto × classificador](docs/figuras/classificador_ranking.png)

## Principais resultados

Experimento principal: 18.334 imagens de validação × 10 métodos × k ∈ {200, 500, 1000}
(550.020 segmentações), protocolo de Borlido et al. (2024) adaptado ao caso multirrótulo.

- **No teto, SNIC, SLIC (SLICO) e a grade lideram** (mIoU 0,918, 0,914 e 0,912); métodos
  baseados em caminho, como o DISF, têm o melhor *boundary recall* (0,553), mas ficam no meio
  do ranking — o oposto do observado em desmatamento.
- O mIoU com rotulagem por maioria ordena os métodos **exatamente como o UE** (Spearman
  ρ = 1,00): com anotações poligonais grosseiras, regiões compactas vazam menos.
- Em classes estreitas e visíveis na imagem (*planter skip*, *waterway*) o **DISF lidera**
  (IoU 0,75 contra 0,49 da grade em *planter skip*).
- O **NIR**, como canal adicional, não melhorou nenhum método nos dados reais.
- Com quatro canais, o SLIC do scikit-image degenera para uma grade; com m fixo, colapsa
  nas linhas de plantio. O SLICO resolve os dois (ver `experiments/slic_study.py`).

| | |
|---|---|
| ![BR × mIoU e custo × mIoU](docs/figuras/real_tradeoffs.png) | ![IoU por classe](docs/figuras/real_classes.png) |
| ![Compacidade do SLIC](docs/figuras/slic_m_real.png) | ![Efeito do NIR](docs/figuras/nir_delta.png) |

Detalhes no artigo do TCC (formato SBC). Ranking completo em `demo/data/ranking_final.csv`
e resultados por tile das análises complementares em `results/controlled/`.

![Página Achados](docs/achados.png)

## Rodar a interface no Mac

Requer Python 3.10 ou mais recente (python.org ou `brew install python`).

```bash
git clone <url-deste-repositório>
cd <pasta-do-repositório>
./run_mac.sh
```

O script cria um ambiente virtual em `.venv`, instala as dependências na primeira vez e
abre a interface no navegador (http://localhost:8501). Nas próximas vezes basta rodar
`./run_mac.sh` de novo.

No Windows, clique duas vezes em `run_windows.bat` (requer Python 3.10+ do python.org,
com a opção "Add python.exe to PATH" marcada).

Para instalar manualmente (macOS, Linux ou Windows):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

A interface segue o tema claro ou escuro do sistema; para trocar, use o menu ⋮ no canto
superior direito (System, Light ou Dark).

A interface funciona sem o dataset: a opção **Exemplo sintético** gera um tile com
linhas de plantio, falha de plantio, água e ervas daninhas, com gabarito.

### Usar tiles reais do Agriculture-Vision

O Agriculture-Vision 2021 (Chiu et al., CVPR 2020) **não é distribuído** com este
repositório: os [termos de uso](https://agriculture-vision.intelinair.com/Agriculture-Vision+Dataset+Terms+of+Use.pdf)
proíbem redistribuir o dataset, inclusive em repositórios de código, e restringem o uso a
pesquisa não comercial. Baixe-o pela fonte oficial. Os CSVs em `results/` contêm só
métricas e identificadores de tiles, sem imagens. Com o dataset baixado, escolha **Tile do
Agriculture-Vision** na barra lateral e informe a pasta que contém `train/` e `val/`,
ou defina antes de abrir a interface:

```bash
export AGRIVISION_ROOT=~/datasets/Agriculture-Vision-2021
./run_mac.sh
```

Estrutura esperada:

```
Agriculture-Vision-2021/
└── val/
    ├── images/rgb/<id>.jpg
    ├── images/nir/<id>.jpg
    ├── labels/<classe>/<id>.png    (9 classes)
    ├── masks/<id>.png
    └── boundaries/<id>.png
```

### Ver os resultados completos do experimento

Sem configuração nenhuma, a página **Resultados** mostra o ranking final publicado
(`demo/data/ranking_final.csv`). Para ver também o mIoU por escala e o IoU por classe,
aponte a barra lateral (ou `AGRIVISION_RESULTS`) para a pasta com `results_superpixel.csv`
e `results_miou.csv` gerados pelo experimento — normalmente `results/rgbn/`.

![Página de resultados](docs/resultados.png)

## Métodos

| Método | Categoria (Barcelos et al., 2024) | Implementação | Usa NIR |
|---|---|---|---|
| SLIC (SLICO) | Clustering por vizinhança | scikit-image | não (Lab) |
| SNIC | Clustering dinâmico | pysnic | sim |
| GRID | Grade regular (baseline) | NumPy | não |
| Felzenszwalb | Grafo / MST | scikit-image | não |
| Watershed | Morfológico / gradiente | scikit-image | sim |
| Quickshift | Estimativa de densidade | scikit-image | não |
| SEEDS | Evolução de bordas | OpenCV (ximgproc) | não |
| DISF | Path-based (spanning forest) | binário C — IMScience | não |
| ISF | Path-based (spanning forest) | binário C — IMScience | não |
| RSS | Path-based (rooted spanning) | binário C++ — IMScience | não |

Os 7 primeiros funcionam direto após o `pip install`. **DISF, ISF e RSS** dependem dos
binários do [superpixel-benchmark](https://github.com/IMScience-PPGINF-PucMinas/superpixel-benchmark)
do laboratório; sem eles, a interface os lista como indisponíveis e segue funcionando.

Para compilá-los:

```bash
# macOS: instale antes as ferramentas
xcode-select --install
brew install cmake opencv boost pkg-config

python3 setup_benchmark.py      # clona em extern/ e compila
python3 tests/test_methods.py --tier3
```

O benchmark foi testado em Linux (Ubuntu no WSL2). A compilação no macOS ainda não foi
verificada; se algum método falhar, os scripts em `tools/` ajudam a diagnosticar.

ERS, ETPS e GMMSP, melhores no estudo de desmatamento de Borlido et al., existem no
benchmark apenas em MATLAB/MEX e ficaram de fora.

## Rodar o experimento

```bash
# ajuste dataset_root em config.yaml
python3 run_experiment.py --config config.yaml                 # tudo
python3 run_experiment.py --config config.yaml --methods SLIC GRID --max_images 50
python3 -m evaluation.ranking --results_dir results/rgbn       # ranking no terminal
```

O experimento grava uma linha por (método, k, imagem) e, se for interrompido, pula o que
já foi feito na próxima execução. O Quickshift roda numa subamostra fixa de 2.000 imagens
(`slow_methods_sample_size` em `config.yaml`) por custo computacional.

## Experimentos complementares

A pasta `experiments/` reúne as análises adicionadas na versão final do artigo:

```bash
# subamostra real (pasta com val/ contendo alguns tiles do Agriculture-Vision)
python3 -m experiments.controlled --only real real_nir --real_root <pasta>
# tiles sintéticos com gabarito exato: escala, ablação do NIR e ruído
python3 -m experiments.controlled --tiles 40 --noise_tiles 15 --only escala nir ruido
# sensibilidade do SLIC à compacidade, com e sem NIR
python3 -m experiments.slic_study --synthetic 40 --real_root <pasta>
# análises sobre o ranking publicado e figuras do artigo (requer matplotlib)
python3 -m experiments.analysis_real
python3 -m experiments.figures --out docs/figuras
```

Os scripts gravam em `results/controlled/` e retomam de onde pararam se forem
interrompidos. O gerador de tiles sintéticos está em `experiments/synthetic.py`.

## Protocolo e métricas

Segue Borlido et al. (IEEE GRSL, 2024): para cada método e escala k, mede a qualidade
dos superpixels contra as máscaras de anomalia, rotula cada superpixel com as classes que
cobrem pelo menos τ = 0,5 dos seus pixels válidos e calcula o IoU por classe e o mIoU.

| Métrica | O que mede | Melhor |
|---|---|---|
| BR — Boundary Recall | bordas do gabarito recuperadas pelos superpixels | ↑ |
| UE — Undersegmentation Error | vazamento de pixels entre regiões | ↓ |
| SIRS | homogeneidade de cor dentro dos superpixels | ↑ |
| CO — Compacidade | semelhança da forma com um círculo | ↑ |
| Reg — Regularidade | desvio padrão das áreas | ↓ |
| mIoU | sobreposição da máscara reconstruída com o gabarito | ↑ |

O ranking usa a média das posições em BR, UE, SIRS, CO e Reg (Score SP) combinada com a
posição no mIoU (Score final).

## Limitações conhecidas

- **Versão da banca (v4)**: o SLIC equivalia a uma grade e o SNIC caía no SLIC, por isso têm
  números idênticos em `demo/data/ranking_banca_v4.csv`. A versão atual refez os dois (e o
  Quickshift) nas 18.334 imagens.
- **O mIoU do ranking é um teto**: os superpixels recebem rótulos do próprio gabarito. O
  desempenho de um classificador treinado está em `demo/data/classificador/`.
- **Watershed com CO > 1** indica artefato na estimativa de perímetro de regiões pequenas
  (média não ponderada do `regionprops`). `evaluation.metrics.compactness_schick` calcula a
  compacidade ponderada por área, que fica em [0, 1].
- **mIoU com fundo constante**: o canal de fundo vale sempre 1 e infla o mIoU; as análises
  novas reportam também o mIoU só das anomalias (`mIoUa_*`).
- **Felzenszwalb, k = 200**: cerca de 36% das imagens rodaram com 10 tentativas de
  ajuste de escala e o restante com 3.

## Estrutura

```
app.py                 interface (Streamlit)
demo/                  lógica da interface, sobreposições e ranking publicado
methods/               wrappers dos 10 métodos com interface comum
evaluation/            métricas (BR, UE, SIRS, CO, Reg, mIoU) e ranking
data/                  leitor do Agriculture-Vision
run_experiment.py      experimento completo, com retomada
setup_benchmark.py     clona e compila os métodos C/C++ do IMScience
tests/                 teste rápido dos métodos com imagem sintética
tools/                 diagnóstico dos binários compilados
```

## Licença e citação

Código sob licença MIT (`LICENSE`). Para citar, veja `CITATION.cff`.

## Referências

- Chiu et al. *Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis.* CVPR 2020.
- Borlido et al. *How to Identify Good Superpixels for Deforestation Detection on Tropical Rainforests.* IEEE GRSL, 2024.
- Resende et al. *Exploring Superpixel Segmentation Methods in the Context of Citizen Science and Deforestation Detection.* IGARSS 2025.
- Barcelos et al. *A Comprehensive Review and New Taxonomy on Superpixel Segmentation.* ACM Computing Surveys, 2024.
