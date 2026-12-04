"""
app.py — Interface de demonstração do experimento
"Avaliação de Métodos de Superpixel para Detecção de Anomalias Agrícolas
em Imagens Aéreas RGBN" (TCC II, PUC Minas / IMScience).

Executar:
    streamlit run app.py
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import yaml

from data.dataset import CLASSES
from demo import core, viz

st.set_page_config(
    page_title="Superpixels no Agriculture-Vision",
    page_icon="🌾",
    layout="wide",
)

# Paleta (dataviz: sequencial azul, um único matiz, claro -> escuro)
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SERIES_1 = "#2a78d6"
HIGHLIGHT_BG = "rgba(42, 120, 214, 0.18)"

K_OPTIONS = [100, 200, 300, 500, 750, 1000, 1500]


# ─────────────────────────────────────────────────────────────────
# Utilitários
# ─────────────────────────────────────────────────────────────────

def default_dataset_root() -> str:
    env = os.environ.get("AGRIVISION_ROOT")
    if env:
        return env
    cfg = core.PROJECT_ROOT / "config.yaml"
    if cfg.exists():
        try:
            root = yaml.safe_load(cfg.read_text()).get("dataset_root", "")
            if root and Path(root).expanduser().exists():
                return root
        except Exception:
            pass
    return ""


@st.cache_data(show_spinner=False)
def cached_tile(root: str, split: str, img_id: str) -> core.Sample:
    return core.load_tile(root, split, img_id)


@st.cache_data(show_spinner=False)
def cached_tile_ids(root: str, split: str) -> list[str]:
    return core.list_tile_ids(root, split)


@st.cache_data(show_spinner=False)
def cached_synthetic() -> core.Sample:
    return core.synthetic_sample()


@st.cache_data(show_spinner=False, max_entries=64)
def run_method(sample_key: str, method: str, k: int, use_nir: bool, tau: float,
               _sample: core.Sample) -> dict:
    image = _sample.image(use_nir)
    segments, elapsed = core.segment(method, image, k)
    result = core.evaluate(_sample, image, segments, tau)
    result["segments"] = segments
    result["time"] = elapsed
    return result


def fmt(v, nd=3):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def scatter_labels(rank: pd.DataFrame) -> pd.DataFrame:
    """Agrupa pontos coincidentes e alterna rótulo acima/abaixo em vizinhos próximos."""
    pts = (rank.groupby(["CO", "BR"], sort=False)
           .agg(rótulo=("Método", " / ".join), UE=("UE", "first"),
                mIoU=("mIoU", "first"))
           .reset_index())
    xr = (pts["CO"].max() - pts["CO"].min()) or 1.0
    yr = (pts["BR"].max() - pts["BR"].min()) or 1.0
    pts["pos"] = "top center"
    order = pts.sort_values("BR").index.tolist()
    for a_i, a in enumerate(order):
        for b in order[a_i + 1:]:
            close = (abs(pts.at[a, "CO"] - pts.at[b, "CO"]) / xr < 0.12 and
                     abs(pts.at[a, "BR"] - pts.at[b, "BR"]) / yr < 0.12)
            if close:
                pts.at[a, "pos"] = "bottom center"   # o de menor BR vai para baixo
    return pts


def highlight_best(df: pd.DataFrame, cols_dir: dict[str, bool]):
    """Styler que destaca o melhor valor de cada métrica."""
    def style_col(s: pd.Series):
        good = cols_dir[s.name]
        ref = s[s <= 1.0] if s.name == "CO" else s   # CO > 1 é artefato, não "melhor"
        target = ref.max() if good else ref.min()
        return [f"background-color: {HIGHLIGHT_BG}; font-weight: 600"
                if pd.notna(v) and v == target else "" for v in s]
    return df.style.apply(style_col, subset=[c for c in cols_dir if c in df.columns])


# ─────────────────────────────────────────────────────────────────
# Página 1 — Demonstração interativa
# ─────────────────────────────────────────────────────────────────

def page_demo():
    st.title("Superpixels em imagens agrícolas de drone")
    st.caption("Escolha uma imagem e os métodos; a interface segmenta, calcula as "
               "métricas do experimento e mostra onde cada método acerta a anomalia.")

    # ── Fonte da imagem ─────────────────────────────────────────
    with st.sidebar:
        st.header("Imagem")
        source = st.radio(
            "Fonte",
            ["Exemplo sintético", "Tile do Agriculture-Vision", "Enviar imagem"],
            help="O exemplo sintético funciona sem o dataset. O Agriculture-Vision "
                 "tem licença própria e não é distribuído com este repositório.",
        )
        sample, sample_key = None, None

        if source == "Exemplo sintético":
            sample, sample_key = cached_synthetic(), "synthetic"

        elif source == "Tile do Agriculture-Vision":
            root = st.text_input(
                "Pasta do dataset", value=st.session_state.get("root", default_dataset_root()),
                placeholder="/Users/voce/datasets/Agriculture-Vision-2021",
                help="Pasta que contém train/ e val/. Também pode ser definida pela "
                     "variável de ambiente AGRIVISION_ROOT.")
            st.session_state["root"] = root
            split = st.selectbox("Split", ["val", "train"])
            if root and core.is_dataset_root(root, split):
                ids = cached_tile_ids(root, split)
                cls = st.selectbox("Sortear um tile com a classe",
                                   CLASSES, format_func=core.CLASS_LABELS.get)
                if st.button("Sortear", width="stretch"):
                    rng = np.random.default_rng()
                    with st.spinner("Procurando…"):
                        found = core.find_tile_with_class(root, split, cls, rng)
                    if found:
                        st.session_state["tile_id"] = found
                    else:
                        st.warning("Nenhum tile com essa classe nas tentativas feitas.")
                current = st.session_state.get("tile_id")
                idx = ids.index(current) if current in ids else 0
                img_id = st.selectbox(f"Tile ({len(ids):,} no split)".replace(",", "."),
                                      ids, index=idx)
                st.session_state["tile_id"] = img_id
                sample = cached_tile(root, split, img_id)
                sample_key = f"tile|{root}|{split}|{img_id}"
            elif root:
                st.error("Não encontrei images/rgb e masks nesta pasta para o split "
                         "escolhido.")

        else:
            rgb_f = st.file_uploader("Imagem RGB", type=["jpg", "jpeg", "png"])
            nir_f = st.file_uploader("Canal NIR (opcional)", type=["jpg", "jpeg", "png"])
            gt_f = st.file_uploader("Máscara de gabarito (opcional)", type=["png"],
                                    help="PNG em que pixels > 0 marcam a anomalia.")
            gt_cls = st.selectbox("Classe do gabarito", CLASSES,
                                  index=CLASSES.index("water"),
                                  format_func=core.CLASS_LABELS.get,
                                  disabled=gt_f is None)
            if rgb_f is not None:
                h = hashlib.sha1(rgb_f.getvalue()
                                 + (nir_f.getvalue() if nir_f else b"")
                                 + (gt_f.getvalue() if gt_f else b"")
                                 + gt_cls.encode()).hexdigest()
                sample = core.sample_from_upload(rgb_f, nir_f, gt_f, gt_cls)
                sample_key = f"upload|{h}"

        # ── Parâmetros ──────────────────────────────────────────
        st.header("Segmentação")
        avail = core.available_methods()
        default = [m for m in ["SLIC", "GRID", "DISF", "Felzenszwalb"] if m in avail][:3]
        with st.form("seg_form"):
            methods = st.multiselect("Métodos", avail, default=default)
            k = st.select_slider("Número de superpixels (k)", K_OPTIONS, value=500)
            use_nir = st.toggle("Usar o canal NIR", value=True,
                                help="Só SLIC, SNIC e Watershed usam o 4º canal; "
                                     "os demais recebem apenas RGB.")
            tau = st.slider("Limiar de cobertura τ", 0.1, 0.9, 0.5, 0.05,
                            help="Um superpixel recebe a classe se pelo menos τ dos "
                                 "seus pixels válidos pertencem a ela no gabarito.")
            submitted = st.form_submit_button("Segmentar", type="primary",
                                              width="stretch")
        if submitted or "params" not in st.session_state:
            st.session_state["params"] = dict(methods=methods, k=k,
                                              use_nir=use_nir, tau=tau)
        if "Quickshift" in methods:
            st.caption("Quickshift leva alguns segundos por imagem 512×512.")
        missing = [m for m in core.METHODS if m not in avail]
        if missing:
            with st.expander(f"{len(missing)} método(s) indisponível(is)"):
                for m in missing:
                    st.markdown(f"**{m}** — {core.method_status(m)[1]}")

    if sample is None:
        st.info("Selecione ou envie uma imagem na barra lateral.")
        return

    params = st.session_state["params"]
    has_nir = sample.nir is not None

    # ── Imagem e gabarito ───────────────────────────────────────
    present = sample.present_classes
    focus_opts = present or CLASSES
    focus = st.selectbox(
        "Classe em foco",
        focus_opts, format_func=core.CLASS_LABELS.get,
        help="Classes presentes neste tile aparecem primeiro. A predição e o "
             "IoU mostrados abaixo são desta classe.")
    if sample.has_gt and not present:
        st.caption("Este tile não tem nenhuma anomalia anotada.")

    c1, c2, c3 = st.columns(3)
    c1.image(viz.invalid_overlay(sample.rgb, sample.valid), caption="RGB",
             width="stretch")
    if has_nir:
        c2.image(sample.nir, caption="NIR", width="stretch", clamp=True)
    else:
        c2.info("Sem canal NIR.")
    if sample.has_gt:
        c3.image(viz.gt_overlay(sample.rgb, sample.labels[focus]),
                 caption=f"Gabarito: {core.CLASS_LABELS[focus]}", width="stretch")
    else:
        c3.info("Sem gabarito — BR, UE e mIoU não são calculados.")

    if not params["methods"]:
        st.info("Escolha pelo menos um método e clique em **Segmentar**.")
        return

    # ── Execução ────────────────────────────────────────────────
    results, errors = {}, {}
    progress = st.progress(0.0, text="Segmentando…")
    for i, m in enumerate(params["methods"]):
        progress.progress(i / len(params["methods"]), text=f"Segmentando com {m}…")
        try:
            results[m] = run_method(sample_key, m, params["k"],
                                    params["use_nir"] and has_nir, params["tau"],
                                    sample)
        except Exception as e:  # mostra o erro sem derrubar a página
            errors[m] = str(e)
    progress.empty()
    for m, e in errors.items():
        st.error(f"{m}: {e}")
    if not results:
        return

    # ── Tabela comparativa ──────────────────────────────────────
    st.subheader("Comparação")
    rows = []
    for m, r in results.items():
        rows.append({
            "Método": m, "Superpixels": r["n_sp"],
            "BR": r["BR"], "UE": r["UE"], "SIRS": r["SIRS"], "CO": r["CO"],
            "Reg": r["Reg"], "mIoU": r["mIoU"],
            f"IoU {core.CLASS_LABELS[focus]}": r["iou"].get(focus, np.nan),
            "Tempo (s)": r["time"],
        })
    table = pd.DataFrame(rows)
    dirs = dict(core.METRIC_DIRECTION)
    dirs[f"IoU {core.CLASS_LABELS[focus]}"] = True
    st.dataframe(
        highlight_best(table, dirs).format(
            {c: "{:.3f}" for c in table.columns if c not in ("Método", "Superpixels",
                                                              "Reg", "Tempo (s)")}
            | {"Reg": "{:.1f}", "Tempo (s)": "{:.2f}"}, na_rep="–"),
        hide_index=True, width="stretch")
    st.caption("↑ maior é melhor: BR, SIRS, CO, mIoU, IoU · ↓ menor é melhor: UE, Reg. "
               "O melhor valor de cada coluna está destacado. "
               "O mIoU usa os rótulos do próprio gabarito para rotular os superpixels: "
               "mede o quanto a segmentação **consegue representar** as anomalias "
               "(um teto), não o desempenho de um classificador.")

    # ── Visualização por método ─────────────────────────────────
    st.subheader("Segmentações")
    st.markdown(
        "<span style='color:#d4a800'>■</span> bordas dos superpixels &nbsp;·&nbsp; "
        f"<span style='color:{SERIES_1}'>■</span> superpixels rotulados como "
        f"*{core.CLASS_LABELS[focus]}* (cobertura ≥ τ) &nbsp;·&nbsp; "
        "<span style='color:#eb6834'>■</span> contorno do gabarito",
        unsafe_allow_html=True)
    names = list(results)
    for i in range(0, len(names), 2):
        cols = st.columns(2, gap="large")
        for col, m in zip(cols, names[i:i + 2]):
            r = results[m]
            info = core.METHODS[m]
            with col:
                st.markdown(f"**{m}** · {info.category}")
                a, b = st.columns(2)
                a.image(viz.boundaries(sample.rgb, r["segments"]),
                        caption=f"{r['n_sp']} superpixels", width="stretch")
                pred_mask = None
                if r["pred"] is not None:
                    pred_mask = r["pred"][..., core.CLASS_TO_IDX[focus]].astype(bool)
                b.image(viz.class_overlay(sample.rgb,
                                          sample.labels[focus] if sample.has_gt else None,
                                          pred_mask),
                        caption=f"IoU {core.CLASS_LABELS[focus]}: "
                                f"{fmt(r['iou'].get(focus, np.nan))}",
                        width="stretch")
                st.caption(f"BR {fmt(r['BR'])} · UE {fmt(r['UE'])} · "
                           f"CO {fmt(r['CO'])} · mIoU {fmt(r['mIoU'])} · "
                           f"{r['time']:.2f} s")


# ─────────────────────────────────────────────────────────────────
# Página 2 — Resultados do experimento
# ─────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Lendo os CSVs do experimento…")
def cached_results(path: str):
    return core.load_results(Path(path))


def page_results():
    st.title("Resultados do experimento")

    with st.sidebar:
        st.header("Dados")
        default = os.environ.get("AGRIVISION_RESULTS",
                                 str(core.PROJECT_ROOT / "results" / "rgbn"))
        res_path = st.text_input(
            "Pasta com os CSVs", value=default,
            help="Pasta com results_superpixel.csv e results_miou.csv gerados por "
                 "run_experiment.py. Sem ela, a página mostra o ranking publicado.")
    results_dir = core.find_results_dir([res_path])

    if results_dir is None:
        st.info("Mostrando o ranking final publicado: 10 métodos, 18.334 imagens do "
                "split de validação, média de k = 200, 500 e 1000. Aponte a barra "
                "lateral para a pasta `results/rgbn` para ver também as tabelas por "
                "escala e por classe.")
        rank = core.load_bundled_ranking()
        sp = mi = None
    else:
        sp, mi = cached_results(str(results_dir))
        scales = sorted(sp["n_superpixels_target"].unique())
        choice = st.segmented_control(
            "Escala", ["Todas"] + [str(s) for s in scales], default="Todas")
        k = None if choice in (None, "Todas") else int(choice)
        rank = core.ranking_from_results(sp, mi, k)
        notes = core.load_bundled_ranking().set_index("Método")["nota"]
        rank["nota"] = rank["Método"].map(notes)
        st.caption(f"Calculado a partir de `{results_dir}` — "
                   f"{len(sp):,} segmentações.".replace(",", "."))
    rank["nota"] = rank["nota"].fillna("")

    # ── Ranking ─────────────────────────────────────────────────
    st.subheader("Ranking")
    show = ["Posição", "Método", "BR", "UE", "SIRS", "CO", "Reg", "Score SP",
            "mIoU", "Score final", "tempo_s", "imagens", "nota"]
    show = [c for c in show if c in rank.columns]
    dirs = dict(core.METRIC_DIRECTION) | {"Score SP": False, "Score final": False,
                                          "tempo_s": False}
    st.dataframe(
        highlight_best(rank[show], dirs).format(
            {"BR": "{:.3f}", "UE": "{:.3f}", "SIRS": "{:.3f}", "CO": "{:.3f}",
             "mIoU": "{:.3f}", "Reg": "{:.1f}", "Score SP": "{:.1f}",
             "Score final": "{:.1f}", "tempo_s": "{:.3f}",
             "imagens": lambda v: f"{int(v):,}".replace(",", ".")},
            na_rep=""),
        hide_index=True, width="stretch",
        column_config={"tempo_s": "Tempo médio (s)", "imagens": "Imagens",
                       "nota": st.column_config.TextColumn("Observação", width="large")})
    st.caption("Score SP = média das posições em BR, UE, SIRS, CO e Reg. "
               "Score final = média entre Score SP e a posição no mIoU "
               "(protocolo de Borlido et al., 2024). Menor é melhor.")

    # ── Delineamento × compacidade ──────────────────────────────
    st.subheader("Delineamento × compacidade")
    pts = scatter_labels(rank)
    fig = px.scatter(
        pts, x="CO", y="BR", text="rótulo",
        hover_data={"rótulo": True, "BR": ":.3f", "CO": ":.3f", "UE": ":.3f",
                    "mIoU": ":.3f", "pos": False},
        labels={"CO": "Compacidade (CO) →", "BR": "Boundary Recall (BR) →",
                "rótulo": "Método"})
    fig.update_traces(marker=dict(size=11, color=SERIES_1,
                                  line=dict(width=2, color="rgba(255,255,255,0.9)")),
                      textposition=pts["pos"].tolist(), textfont=dict(size=13))
    ypad = (pts["BR"].max() - pts["BR"].min()) * 0.12 + 0.01
    fig.update_yaxes(range=[pts["BR"].min() - ypad, pts["BR"].max() + ypad])
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})
    st.caption("No experimento completo, os métodos path-based (DISF, RSS, ISF) "
               "seguiram melhor as bordas, mas geraram regiões irregulares; GRID e SLIC, "
               "compactos, tiveram o maior mIoU. Pontos sobrepostos são agrupados num "
               "único rótulo.")

    # ── Por escala e por classe (só com os CSVs completos) ──────
    if mi is not None:
        c1, c2 = st.columns([2, 3], gap="large")
        with c1:
            st.subheader("mIoU por escala")
            t = core.miou_by_k(mi).reindex(rank["Método"])
            fig = px.imshow(t, text_auto=".3f", aspect="auto",
                            color_continuous_scale=BLUES,
                            labels=dict(x="k", y="", color="mIoU"))
            fig.update_xaxes(type="category")
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})
        with c2:
            st.subheader("IoU por classe")
            t = core.iou_by_class(mi).reindex(rank["Método"]).dropna(axis=1, how="all")
            fig = px.imshow(t, text_auto=".2f", aspect="auto",
                            color_continuous_scale=BLUES, zmin=0, zmax=1,
                            labels=dict(x="", y="", color="IoU"))
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})
        st.caption("IoU por classe = média apenas nos tiles em que a classe aparece no "
                   "gabarito ou na predição. O fundo domina o mIoU agregado; é aqui que "
                   "as diferenças entre métodos ficam visíveis.")

    with st.expander("Cuidados na interpretação"):
        st.markdown(
            "- **SNIC**: no experimento original o wrapper caiu no SLIC (o scikit-image "
            "não tem SNIC), por isso os números são idênticos. A interface já usa o "
            "SNIC real (pacote `pysnic`); o experimento precisa ser refeito para ele.\n"
            "- **mIoU é um teto**: os superpixels recebem rótulos do próprio gabarito.\n"
            "- **Quickshift** foi avaliado em uma subamostra fixa de 2.000 imagens.\n"
            "- **Watershed com CO > 1** indica artefato na estimativa de perímetro.\n"
            "- Só SLIC, SNIC e Watershed usam o canal NIR.")


# ─────────────────────────────────────────────────────────────────
# Página 3 — Sobre
# ─────────────────────────────────────────────────────────────────

def page_about():
    st.title("Sobre o experimento")
    st.markdown(
        "Avaliação de 10 métodos de superpixel no **Agriculture-Vision 2021** "
        "(Chiu et al., CVPR 2020): tiles aéreos de 512×512 a 10 cm/pixel, com "
        "canais R, G, B e NIR e 9 classes de anomalia agrícola sobreponíveis. "
        "O protocolo segue Borlido et al. (IEEE GRSL, 2024).")

    st.subheader("Métodos")
    rows = []
    for m, info in core.METHODS.items():
        ok, why = core.method_status(m)
        rows.append({"Método": m, "Categoria": info.category,
                     "Implementação": info.implementation,
                     "Usa NIR": "sim" if info.uses_nir else "não",
                     "Referência": info.reference,
                     "Nesta máquina": "disponível" if ok else f"indisponível: {why}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    st.subheader("Protocolo")
    st.markdown(
        "1. Segmenta o tile em *k* superpixels (k ∈ {200, 500, 1000} no experimento).\n"
        "2. Mede a qualidade dos superpixels contra as máscaras de anomalia.\n"
        "3. Rotula cada superpixel com as classes que cobrem pelo menos τ = 0,5 dos "
        "seus pixels válidos.\n"
        "4. Reconstrói a máscara e calcula o IoU por classe e o mIoU (9 classes + fundo).")

    st.subheader("Métricas")
    st.markdown(
        "| Métrica | O que mede | Melhor |\n|---|---|---|\n"
        "| **BR** — Boundary Recall | fração das bordas do gabarito que caem a até "
        "0,25% da diagonal de uma borda de superpixel | ↑ |\n"
        "| **UE** — Undersegmentation Error | vazamento de pixels de fora para dentro "
        "dos superpixels que tocam a anomalia | ↓ |\n"
        "| **SIRS** | homogeneidade de cor dentro de cada superpixel | ↑ |\n"
        "| **CO** — Compacidade | semelhança da forma com um círculo | ↑ |\n"
        "| **Reg** — Regularidade | desvio padrão das áreas dos superpixels | ↓ |\n"
        "| **mIoU** | sobreposição entre máscara reconstruída e gabarito | ↑ |")

    st.subheader("Créditos")
    st.markdown(
        "Victor Monteiro Martinelli Grataroli — orientação do Prof. Silvio Jamil F. "
        "Guimarães. Laboratory of Image and Multimedia Data Science (IMScience), "
        "PUC Minas. Os binários de DISF, ISF e RSS vêm do "
        "[superpixel-benchmark](https://github.com/IMScience-PPGINF-PucMinas/"
        "superpixel-benchmark) do laboratório.")


# ─────────────────────────────────────────────────────────────────

nav = st.navigation([
    st.Page(page_demo, title="Demonstração", icon=":material/grid_on:", default=True),
    st.Page(page_results, title="Resultados", icon=":material/leaderboard:",
            url_path="resultados"),
    st.Page(page_about, title="Sobre", icon=":material/info:", url_path="sobre"),
])
nav.run()
