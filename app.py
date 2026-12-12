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

# Paleta (dataviz). Os dois modos usam os mesmos matizes, com passos próprios para
# cada fundo: no escuro, o sequencial vai do tom próximo ao fundo até o mais claro.
# A escolha vem do tema ativo na execução (st.context.theme). Se o usuário trocar o
# tema pelo menu, os gráficos assumem a nova paleta na próxima interação; os cinzas
# são de tom médio para continuarem legíveis nos dois fundos até lá.
LIGHT = {
    "blues": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"],
    "series1": "#2a78d6", "highlight": "rgba(42, 120, 214, 0.18)",
    "muted": "#a3a7ad", "ref": "#8b8f96", "axis0": "#7d828a", "ring": "rgba(255,255,255,0.85)",
    "methods": {"GRID": "#2a78d6", "SNIC": "#eb6834", "DISF": "#1baf7a", "SEEDS": "#eda100",
                "Felzenszwalb": "#e87ba4", "RSS": "#008300", "SLIC": "#6250d6",
                "ISF": "#e34948", "Watershed": "#8a8984", "Quickshift": "#52514e"},
}
DARK = {
    "blues": ["#13233a", "#104281", "#1c5cab", "#2a78d6", "#5598e7", "#86b6ef", "#cde2fb"],
    "series1": "#3987e5", "highlight": "rgba(57, 135, 229, 0.30)",
    "muted": "#7d828a", "ref": "#8b8f96", "axis0": "#a3a7ad", "ring": "rgba(15,23,32,0.85)",
    "methods": {"GRID": "#3987e5", "SNIC": "#d95926", "DISF": "#199e70", "SEEDS": "#c98500",
                "Felzenszwalb": "#d55181", "RSS": "#0ca30c", "SLIC": "#9085e9",
                "ISF": "#e66767", "Watershed": "#9a9993", "Quickshift": "#6d6c66"},
}


def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def pal() -> dict:
    p = dict(DARK if is_dark() else LIGHT)
    p["methods"] = dict(p["methods"], **{"SLIC / SNIC": p["methods"]["SLIC"]})
    p["inputs"] = {"RGBN": p["methods"]["GRID"], "Lab": p["methods"]["SNIC"],
                   "Lab+NIR": p["methods"]["DISF"]}
    p["data"] = {"Tiles reais": p["methods"]["GRID"],
                 "Tiles sintéticos": p["methods"]["SNIC"]}
    return p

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
        return [f"background-color: {pal()['highlight']}; font-weight: 600"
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
        f"<span style='color:{pal()['series1']}'>■</span> superpixels rotulados como "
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

    corrected = False
    if results_dir is None:
        version = st.segmented_control(
            "Versão", ["Corrigida (500 tiles)", "Artigo v4 (18.334 imagens)"],
            default="Corrigida (500 tiles)", key="res_version")
        corrected = version != "Artigo v4 (18.334 imagens)"
        if corrected:
            st.info("Métricas de superpixel com SLIC e SNIC corrigidos: os 10 métodos em "
                    "500 tiles sorteados do val (245 talhões), k = 500, mesmo protocolo da "
                    "v4. Para os 8 métodos não afetados, a ordem coincide com a das 18.334 "
                    "imagens (Spearman 0,93–0,98). O experimento com classificador (página "
                    "Classificador) usa as 18.334 imagens do val.")
            rank = pd.read_csv(core.DEMO_DATA / "ranking_corrigido_500.csv")
        else:
            st.warning("Ranking da versão entregue à banca: 18.334 imagens, média de "
                       "k = 200, 500 e 1000. As linhas de SLIC e SNIC não representam os "
                       "métodos — o SLIC equivalia a uma grade e o SNIC recorria ao SLIC.")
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
            "mIoU", "mIoU-a", "Score final", "tempo_s", "superpixels", "imagens", "nota"]
    show = [c for c in show if c in rank.columns]
    dirs = dict(core.METRIC_DIRECTION) | {"Score SP": False, "Score final": False, "mIoU-a": True,
                                          "tempo_s": False}
    st.dataframe(
        highlight_best(rank[show], dirs).format(
            {"BR": "{:.3f}", "UE": "{:.3f}", "SIRS": "{:.3f}", "CO": "{:.3f}",
             "mIoU": "{:.3f}", "mIoU-a": "{:.3f}", "Reg": "{:.1f}", "Score SP": "{:.1f}",
             "Score final": "{:.1f}", "tempo_s": "{:.3f}", "superpixels": "{:.0f}",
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
    fig.update_traces(marker=dict(size=11, color=pal()["series1"],
                                  line=dict(width=2, color=pal()["ring"])),
                      textposition=pts["pos"].tolist(), textfont=dict(size=13))
    ypad = (pts["BR"].max() - pts["BR"].min()) * 0.12 + 0.01
    fig.update_yaxes(range=[pts["BR"].min() - ypad, pts["BR"].max() + ypad])
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})
    st.caption("Os métodos path-based (DISF, RSS, ISF) seguem melhor as bordas, mas "
               "geram regiões irregulares; os compactos (GRID, SNIC) têm o maior mIoU do "
               "teto. Com classificador, essa ordem não se mantém e o GRID fica em último (página "
               "Classificador). Pontos sobrepostos são agrupados num único rótulo.")

    # ── Por escala e por classe (só com os CSVs completos) ──────
    if mi is not None:
        c1, c2 = st.columns([2, 3], gap="large")
        with c1:
            st.subheader("mIoU por escala")
            t = core.miou_by_k(mi).reindex(rank["Método"])
            fig = px.imshow(t, text_auto=".3f", aspect="auto",
                            color_continuous_scale=pal()["blues"],
                            labels=dict(x="k", y="", color="mIoU"))
            fig.update_xaxes(type="category")
            fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, theme="streamlit", config={"displayModeBar": False})
        with c2:
            st.subheader("IoU por classe")
            t = core.iou_by_class(mi).reindex(rank["Método"]).dropna(axis=1, how="all")
            fig = px.imshow(t, text_auto=".2f", aspect="auto",
                            color_continuous_scale=pal()["blues"], zmin=0, zmax=1,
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
# Página 3 — Achados
# ─────────────────────────────────────────────────────────────────

PLOT_CFG = {"displayModeBar": False}
SLIC_M = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 10.0]
SLIC_M_LAB = [1.0, 3.0, 10.0, 30.0, 100.0]


@st.cache_data(show_spinner=False)
def cached_findings_synth() -> core.Sample:
    from experiments.synthetic import make_tile
    return make_tile(6)


@st.cache_data(show_spinner=False, max_entries=16)
def slic_at_m(sample_key: str, m: float, _sample: core.Sample):
    """SLIC corrigido (Lab + NIR, m em unidades Lab), variando só m."""
    from methods import get_method
    return get_method("SLIC", 500, {"compactness": m}).segment(_sample.image(True))


@st.cache_data(show_spinner=False, max_entries=32)
def cached_segment(sample_key: str, method: str, k: int = 500, _sample: core.Sample = None):
    return core.segment(method, _sample.image(True), k)[0]


def findings_sample():
    """Tile real de endrow do artigo, se o dataset estiver disponível; senão, sintético."""
    from demo import findings as F
    root = st.session_state.get("root") or default_dataset_root()
    if root and core.is_dataset_root(root, "val"):
        ids = cached_tile_ids(root, "val")
        if F.FEATURED_TILE in ids:
            s = cached_tile(root, "val", F.FEATURED_TILE)
            return s, f"tile|{root}|val|{F.FEATURED_TILE}", F.FEATURED_CLASS, True
    s = cached_findings_synth()
    cls = max(s.present_classes, key=lambda c: s.labels[c].sum())
    return s, "findings_synth", cls, False


def takeaway(text: str):
    st.info(text, icon=":material/lightbulb:")


def page_findings():
    from scipy.stats import spearmanr  # noqa: F401  (dependência do findings)
    from demo import findings as F

    P = pal()
    METHOD_COLORS, INPUT_COLORS, MUTED = P["methods"], P["inputs"], P["muted"]
    st.title("Achados")
    st.caption("Os resultados centrais do TCC, um por aba. Os gráficos vêm do ranking "
               "publicado e das análises em `results/controlled/`; as imagens são "
               "calculadas na hora.")
    have = F.available()
    sample, skey, fcls, is_real = findings_sample()

    tabs = st.tabs(["1 · A grade vence", "2 · Vazamento", "3 · Depende da classe",
                    "4 · SLIC corrigido", "5 · NIR", "6 · Gabarito exato"])

    # ── 1. A grade vence porque o mIoU mede vazamento ──────────
    with tabs[0]:
        st.subheader("A grade regular vence — e o mIoU acompanha o UE, não o BR")
        r, rho_ue, rho_br = F.leakage()
        c1, c2 = st.columns(2, gap="large")
        for col, x, xlab, rho in ((c1, "UE", "UE (vazamento) ← menor é melhor", rho_ue),
                                  (c2, "BR", "BR (aderência às bordas) →", rho_br)):
            with col:
                key_m = {"GRID", "SLIC / SNIC", "DISF", "Felzenszwalb", "RSS"}
                lab = r["Método"].where(r["Método"].isin(key_m), "")
                fig = px.scatter(r, x=x, y="mIoU", text=lab, color="Método",
                                 color_discrete_map=METHOD_COLORS,
                                 hover_name="Método", hover_data={"Método": False},
                                 labels={x: xlab, "mIoU": "mIoU →"})
                pos = {"GRID": "top right", "SLIC / SNIC": "top left", "DISF": "bottom right",
                       "RSS": "bottom left", "Felzenszwalb": "top right"}
                fig.update_traces(marker=dict(size=11, line=dict(width=2, color=P["ring"])),
                                  textfont=dict(size=12))
                if x == "BR":
                    pos["SLIC / SNIC"] = "bottom right"
                for tr in fig.data:
                    tr.textposition = pos.get(tr.name, "top center")
                lo, hi = r[x].min(), r[x].max()
                pad = (hi - lo) * 0.14
                rng = [lo - pad, hi + pad]
                fig.update_xaxes(range=rng[::-1] if x == "UE" else rng)
                fig.update_layout(height=380, showlegend=False,
                                  margin=dict(l=10, r=10, t=30, b=10),
                                  title=dict(text=f"Spearman ρ = {rho:+.2f}".replace(".", ","),
                                             font=dict(size=14)))
                st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
        takeaway("Nas 18.334 imagens, a ordem dos métodos no mIoU é exatamente a ordem no "
                 "UE. Com a rotulagem por maioria, todo pixel que um superpixel leva para "
                 "o lado errado da borda do **gabarito** vira erro. Seguir as bordas da "
                 "**imagem** (BR alto) não ajuda: DISF, RSS e ISF delineiam melhor e ficam "
                 "no meio do ranking. SNIC e SLIC aparecem juntos porque, no experimento "
                 "publicado, o SNIC caiu no SLIC. Passe o mouse sobre os pontos para ver "
                 "os demais métodos.")

    # ── 2. Vazamento, visto num tile ────────────────────────────
    with tabs[1]:
        st.subheader("Delinear bem nem sempre ajuda")
        avail = core.available_methods()
        opts = [m for m in ["GRID", "SLIC", "SNIC", "DISF", "RSS", "ISF", "SEEDS",
                            "Felzenszwalb", "Watershed", "Quickshift"] if m in avail]
        pair_default = [m for m in ["GRID", "DISF"] if m in opts] or opts[:2]
        pair = st.multiselect("Métodos (até 3)", opts, default=pair_default,
                              max_selections=3, key="ach_pair")
        if not is_real:
            st.warning("Sem o dataset configurado, este achado usa um tile **sintético**, "
                       "em que o gabarito coincide com as bordas da imagem — o caso em que "
                       "os métodos aderentes vencem (veja a aba 6). Aponte a pasta do "
                       "Agriculture-Vision na página Demonstração para ver o tile real de "
                       "endrow do artigo.", icon=":material/info:")
        from data.dataset import CLASS_TO_IDX
        h1, h2, h3 = st.columns([1.1, 2, 2], gap="medium")
        h2.caption("Bordas dos superpixels")
        h3.caption("Rotulados com a classe (azul) × gabarito (laranja)")
        for m in pair:
            with st.spinner(f"Segmentando com {m}…"):
                res = run_method(skey, m, 500, True, 0.5, _sample=sample)
            pred = res["pred"][..., CLASS_TO_IDX[fcls]].astype(bool)
            iou = res["iou"].get(fcls, float("nan"))
            c1, c2, c3 = st.columns([1.1, 2, 2], gap="medium",
                                    vertical_alignment="center")
            with c1:
                st.markdown(f"#### {m}")
                st.metric(f"IoU {core.CLASS_LABELS.get(fcls, fcls)}", fmt(iou).replace(".", ","))
                st.markdown(f"BR {fmt(res['BR'])} · UE {fmt(res['UE'])}  \n"
                            f"{res['n_sp']} superpixels".replace(".", ","))
            c2.image(viz.boundaries(sample.rgb, res["segments"]), width="stretch")
            c3.image(viz.class_overlay(sample.rgb, sample.labels[fcls], pred),
                     width="stretch")
        st.caption("k = 500, τ = 0,5, entrada RGBN.")
        takeaway("No tile real de endrow, o gabarito é um polígono em “U” que atravessa as "
                 "linhas de plantio. DISF, RSS e ISF seguem as linhas — BR maior —, mas "
                 "seus superpixels longos e finos vazam para fora do polígono. A grade "
                 "recorta o polígono em células regulares e chega a IoU 0,84, contra 0,70 "
                 "do DISF.")

    # ── 3. Depende da classe ────────────────────────────────────
    with tabs[2]:
        st.subheader("O efeito da classe é maior que o do método")
        if not have["real"]:
            st.info("Requer `results/controlled/real.csv` (incluído no repositório).")
        else:
            t, n = F.iou_by_class_real()
            classes = list(t.columns)
            default_cls = "planter_skip" if "planter_skip" in classes else classes[0]
            cls = st.segmented_control(
                "Classe", classes, default=default_cls, key="ach_cls",
                format_func=lambda c: F.CLASS_LABELS.get(c, c))
            cls = cls or default_cls
            d = t[cls].sort_values().reset_index()
            d.columns = ["Método", "IoU"]
            d["cor"] = d["Método"].map(lambda m: m if m in ("GRID", "DISF", "SNIC")
                                      else "outros")
            fig = px.bar(d, x="IoU", y="Método", orientation="h", color="cor",
                         text=d["IoU"].map(lambda v: f"{v:.2f}".replace(".", ",")),
                         color_discrete_map={"GRID": METHOD_COLORS["GRID"],
                                             "DISF": METHOD_COLORS["DISF"],
                                             "SNIC": METHOD_COLORS["SNIC"],
                                             "outros": MUTED})
            fig.update_traces(textposition="outside", cliponaxis=False)
            fig.update_yaxes(categoryorder="array", categoryarray=d["Método"].tolist())
            fig.update_layout(height=400, showlegend=False,
                              margin=dict(l=10, r=40, t=10, b=10),
                              xaxis=dict(range=[0, 1.05], title="IoU médio (k = 500)"),
                              yaxis_title="")
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
            st.caption(f"Subamostra real estratificada: {int(n[cls])} tiles com "
                       f"{F.CLASS_LABELS.get(cls, cls)}.")
            with st.expander("Todas as classes"):
                order = F.miou_a_real().index
                fig = px.imshow(t.reindex(order).rename(columns=F.CLASS_LABELS),
                                text_auto=".2f", aspect="auto",
                                color_continuous_scale=pal()["blues"], zmin=0.3, zmax=1,
                                labels=dict(x="", y="", color="IoU"))
                fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10))
                st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
        takeaway("Em classes extensas e de contorno poligonal (drydown, nutrient deficiency, "
                 "endrow) a grade está entre as melhores. Em faixas estreitas e visíveis "
                 "na imagem o quadro se inverte: em planter skip o DISF chega a 0,75 e a "
                 "grade fica em 0,49; em waterway o DISF também lidera.")

    # ── 4. SLIC: versão do artigo v4 × corrigida ────────────────
    with tabs[3]:
        st.subheader("O SLIC do artigo v4 era uma grade — e foi corrigido")
        st.caption("Na versão enviada à banca, o SLIC recebia RGBN com m = 10. O scikit-image "
                   "reescala a entrada para [0, 1] e só converte para Lab com 3 canais; nessa "
                   "escala o termo espacial domina e o SLIC devolve a própria grade de "
                   "inicialização. Na correção, o Lab(+NIR) é montado antes e m volta a "
                   "valer em unidades Lab, como no artigo original do SLIC.")
        m = st.select_slider("Compacidade m do SLIC corrigido (unidades Lab; padrão 10)",
                             SLIC_M_LAB, value=10.0, key="ach_m_lab",
                             format_func=lambda v: f"{v:g}".replace(".", ","))
        cols = st.columns(3, gap="medium")
        for col, (name, seg) in zip(cols, (
                ("GRID", cached_segment(skey, "GRID", _sample=sample)),
                ("SLIC do artigo v4 (RGBN, m = 10)", cached_segment(skey, "SLIC_v4", _sample=sample)),
                (f"SLIC corrigido (Lab+NIR, m = {f'{m:g}'.replace('.', ',')})",
                 slic_at_m(skey, m, _sample=sample)))):
            with col:
                st.image(viz.boundaries(sample.rgb, seg), width="stretch")
                st.markdown(f"**{name}**  \n{int(seg.max()) + 1} superpixels · "
                            f"CO {core.compactness(seg):.2f}".replace(".", ","))
        if have["slic"]:
            with st.expander("Sensibilidade a m (estudo complementar)"):
                cv = F.slic_curves("real")
                fig = px.line(cv, x="m", y="mIoUa_t5", color="input", markers=True,
                              log_x=True, color_discrete_map=INPUT_COLORS,
                              labels={"m": "compacidade m (entrada reescalada para [0, 1])",
                                      "mIoUa_t5": "mIoU das anomalias", "input": "Entrada"})
                fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10),
                                  legend=dict(orientation="h", y=1.18, x=0, title_text=""))
                st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
                st.caption("190 tiles reais, k = 500. Nesta escala, m = 0,1 equivale ao "
                           "m = 10 em unidades Lab do SLIC corrigido; m = 10 é o valor que "
                           "virava grade.")
        takeaway("A semelhança com o GRID não era uma propriedade do SLIC, e sim da "
                 "configuração: 484 superpixels quadrados, compacidade 0,86. Corrigido, o "
                 "SLIC segue a imagem (compacidade em torno de 0,45) e passa a se comportar "
                 "como os métodos aderentes a bordas: no teto fica em 9.º, mas com "
                 "classificador sobe para o 4.º lugar.")

    # ── 5. NIR ──────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("O NIR, como canal extra, não melhorou nenhum método")
        if all(have[k] for k in ("slic", "real", "real_nir", "escala", "nir")):
            d = F.nir_effect()
            fig = px.bar(d, x="delta", y="Método", color="Dados", orientation="h",
                         barmode="group", error_x="ic",
                         color_discrete_map=P["data"],
                         labels={"delta": "Δ mIoU das anomalias (pontos), com NIR − sem NIR",
                                 "Método": ""})
            fig.add_vline(x=0, line_color=P["axis0"], line_width=1)
            fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10),
                              legend=dict(orientation="h", y=1.12, x=0))
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
            st.caption("Cada par muda só o 4.º canal: SLIC com Lab contra Lab+NIR (m = 0,1), "
                       "SNIC com Lab contra Lab+NIR e Watershed com gradiente sobre RGB contra "
                       "RGBN. Barras de erro: IC de 95% da diferença pareada.")
        takeaway("Nos 190 tiles reais o NIR deixou o SNIC igual e piorou SLIC e Watershed em "
                 "1 a 2 pontos; o único ganho foi em planter skip no SNIC. Nos tiles "
                 "sintéticos, em que o NIR separa a deficiência nutricional por construção, "
                 "os métodos melhoram. O limite está no dado: o NIR real realça sobretudo a "
                 "textura das linhas de plantio.")

    # ── 6. Gabarito exato ───────────────────────────────────────
    with tabs[5]:
        st.subheader("Com gabarito exato, a ordem se inverte")
        if have["escala"]:
            sc = F.scale_synthetic()
            methods = sorted(sc["method"].unique())
            default = [m for m in ["GRID", "SNIC", "DISF", "SEEDS", "Felzenszwalb"]
                       if m in methods]
            chosen = st.multiselect("Métodos", methods, default=default, key="ach_scale")
            d = sc[sc["method"].isin(chosen)]
            fig = px.line(d, x="k", y="mIoUa_t5", color="method", markers=True,
                          color_discrete_map=METHOD_COLORS,
                          labels={"k": "k (superpixels)", "mIoUa_t5": "mIoU das anomalias",
                                  "method": "Método"})
            fig.update_xaxes(type="category")
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
            st.caption("40 tiles sintéticos, em que o gabarito coincide pixel a pixel com as "
                       "bordas da imagem.")
        takeaway("Se a vantagem da grade vem da forma das anotações, ela deve sumir quando o "
                 "gabarito é exato. Com superpixels grandes (k = 200) os métodos compactos "
                 "ainda vencem; com k = 1000, SNIC, Felzenszwalb, SEEDS e RSS passam à "
                 "frente e a grade cai para as últimas posições. O melhor método depende "
                 "de como o gabarito foi desenhado.")


# ─────────────────────────────────────────────────────────────────
# Página — Classificador
# ─────────────────────────────────────────────────────────────────
CLF_DIR = core.DEMO_DATA / "classificador"


@st.cache_data(show_spinner=False)
def clf_tables():
    r = pd.read_csv(CLF_DIR / "resultados_classificador.csv")
    b = pd.read_csv(CLF_DIR / "bootstrap_talhoes.csv")
    c = pd.read_csv(CLF_DIR / "iou_por_classe.csv")
    v4 = pd.read_csv(CLF_DIR / "resultados_com_slic_v4.csv").set_index("method")
    return r, b, c, v4


def field_valid(root: str, img_id: str, valid: np.ndarray) -> np.ndarray:
    """Máscara de válidos do classificador: máscara ∧ contorno do talhão."""
    from PIL import Image
    p = Path(root).expanduser() / "val" / "boundaries" / f"{img_id}.png"
    if p.exists():
        return valid & (np.array(Image.open(p).convert("L")) > 0)
    return valid


@st.cache_data(show_spinner=False, max_entries=24)
def cached_classify(sample_key: str, method: str, _sample: core.Sample, _valid: np.ndarray):
    from demo import clf_model
    img = _sample.image(True)
    seg = core.segment(method, img, 500)[0]
    labels = np.stack([_sample.labels[c] & _valid for c in CLASSES])
    pred, prob, kept, vc, gtc = clf_model.classify(method, img, seg, _valid, labels)
    return seg, pred, prob, kept, vc, gtc


def _to_mask(seg, kept, values, valid, fill=False):
    lut = np.full(int(seg.max()) + 1, fill, dtype=np.asarray(values).dtype)
    lut[kept] = values
    out = lut[seg]
    return out & valid if out.dtype == bool else np.where(valid, out, 0)


def page_classifier():
    from demo import clf_model
    P = pal()
    st.title("Classificador de superpixels")
    st.caption("Experimento da correção: cada superpixel é classificado por um modelo "
               "treinado, e os métodos de superpixel são comparados pelo desempenho desse "
               "modelo. O rótulo pelo gabarito (cobertura ≥ τ), usado no artigo v4, vira o "
               "teto de cada método (oráculo).")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1 · Segmentar**  \nk = 500 superpixels por tile, entrada RGBN.")
    c2.markdown("**2 · Classificar**  \n40 atributos por superpixel → um modelo por "
                "anomalia (gradient boosting), igual para todos os métodos.")
    c3.markdown("**3 · Comparar**  \nIoU em pixels contra o gabarito, ao lado do oráculo "
                "nos mesmos tiles.")
    r, b, c, v4 = clf_tables()
    tabs = st.tabs(["Resultados", "Ao vivo", "Por classe", "Protocolo"])

    # ── Resultados ─────────────────────────────────────────────
    with tabs[0]:
        best = r.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("1.º com classificador", best["method"],
                  help=f"mIoU-a {best['mIoU_a_clf']:.3f}".replace(".", ","))
        m2.metric("mIoU-a com classificador",
                  f"{r['mIoU_a_clf'].min():.3f} – {r['mIoU_a_clf'].max():.3f}".replace(".", ","))
        m3.metric("mIoU-a do oráculo",
                  f"{r['mIoU_a_oracle'].min():.2f} – {r['mIoU_a_oracle'].max():.2f}".replace(".", ","))
        m4.metric("Fração do teto retida",
                  f"{r['retencao'].min()*100:.0f} – {r['retencao'].max()*100:.0f}%")
        cl, cr = st.columns([3, 2], gap="large")
        with cl:
            d = b.sort_values("mIoU_a")
            d["grupo"] = np.where(d["dif_IC95_sup"] < 0, "pior que o 1.º (95%)",
                                  "empatado com o 1.º")
            fig = px.scatter(d, x="mIoU_a", y="method", color="grupo",
                             error_x=d["IC95_sup"] - d["mIoU_a"],
                             error_x_minus=d["mIoU_a"] - d["IC95_inf"],
                             color_discrete_map={"empatado com o 1.º": P["series1"],
                                                 "pior que o 1.º (95%)": P["methods"]["SNIC"]},
                             labels={"mIoU_a": "mIoU das anomalias com classificador",
                                     "method": "", "grupo": ""})
            fig.update_traces(marker=dict(size=11, line=dict(width=2, color=P["ring"])),
                              error_x=dict(color=P["muted"], thickness=2, width=0))
            fig.update_yaxes(categoryorder="array", categoryarray=d["method"].tolist())
            fig.update_layout(height=380, margin=dict(l=10, r=10, t=30, b=10),
                              legend=dict(orientation="h", y=1.1, x=0))
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
            st.caption("IC de 95% por bootstrap de talhões (1.000 réplicas), 18.334 imagens "
                       "do val, 656 talhões sem sobreposição com o treino.")
        with cr:
            fig = px.line()
            order = r.sort_values("pos_clf")
            for _, x in order.iterrows():
                col = (P["series1"] if x["pos_clf"] < x["pos_oracle"] else
                       P["methods"]["SNIC"] if x["pos_clf"] > x["pos_oracle"] else P["muted"])
                fig.add_scatter(x=["oráculo", "classificador"],
                                y=[x["pos_oracle"], x["pos_clf"]], mode="lines+markers+text",
                                line=dict(color=col, width=2.5), marker=dict(size=8),
                                text=[x["method"], x["method"]],
                                textposition=["middle left", "middle right"],
                                showlegend=False, hovertemplate=x["method"] + "<extra></extra>")
            fig.update_yaxes(autorange="reversed", title="posição", dtick=1)
            fig.update_xaxes(title="", range=[-0.9, 1.9])
            fig.update_layout(height=410, margin=dict(l=10, r=10, t=30, b=10))
            st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
        show = r[["pos_clf", "method", "mIoU_a_clf", "mIoU_a_oracle", "retencao",
                  "pos_oracle", "sp_por_tile"]].rename(columns={
            "pos_clf": "Posição", "method": "Método", "mIoU_a_clf": "mIoU-a classificador",
            "mIoU_a_oracle": "mIoU-a oráculo", "retencao": "Retém do teto",
            "pos_oracle": "Posição no oráculo", "sp_por_tile": "Superpixels/tile"})
        st.dataframe(show.style.format({"mIoU-a classificador": "{:.3f}",
                                        "mIoU-a oráculo": "{:.3f}", "Retém do teto": "{:.0%}",
                                        "Superpixels/tile": "{:.0f}"}, decimal=","),
                     hide_index=True, width="stretch")
        takeaway("O classificador é o gargalo: cada método retém só 21–24% do próprio teto. "
                 "A ordem do teto não se mantém (Spearman 0,18): a grade, 3.ª no teto, fica em "
                 "último, pior que o 1.º com 95% de confiança, junto de Felzenszwalb, Watershed "
                 "e SLIC. SEEDS, Quickshift, DISF, ISF, RSS e SNIC estão empatados.")

    # ── Ao vivo ────────────────────────────────────────────────
    with tabs[1]:
        models = clf_model.available_methods()
        avail = [m for m in core.available_methods() if m in models]
        root = st.session_state.get("root") or default_dataset_root()
        if not (root and core.is_dataset_root(root, "val")):
            st.info("A classificação ao vivo precisa de tiles reais: os modelos foram "
                    "treinados no Agriculture-Vision e não se aplicam ao exemplo sintético. "
                    "Aponte a pasta do dataset na página **Demonstração** (barra lateral).",
                    icon=":material/folder_open:")
        elif not avail:
            st.warning("Nenhum modelo encontrado em `demo/models/`. Gere com "
                       "`python -m experiments.clf_export`.")
        else:
            a, bb, cc = st.columns([2, 2, 1])
            with a:
                cls_pick = st.selectbox("Sortear um tile com a classe", CLASSES,
                                        index=CLASSES.index("water"),
                                        format_func=core.CLASS_LABELS.get, key="clf_cls")
            with bb:
                method = st.selectbox("Método", avail,
                                      index=avail.index("SLIC") if "SLIC" in avail else 0,
                                      key="clf_method")
            with cc:
                st.write("")
                if st.button("Sortear tile", width="stretch"):
                    rng = np.random.default_rng()
                    found = core.find_tile_with_class(root, "val", cls_pick, rng)
                    if found:
                        st.session_state["clf_tile"] = found
            tid = st.session_state.get("clf_tile") or st.session_state.get("tile_id")
            if not tid:
                st.caption("Escolha uma classe e clique em **Sortear tile**.")
            else:
                sample = cached_tile(root, "val", tid)
                valid = field_valid(root, tid, sample.valid)
                with st.spinner(f"Segmentando e classificando com {method}…"):
                    seg, pred, prob, kept, vc, gtc = cached_classify(
                        f"{root}|{tid}|{method}", method, _sample=sample, _valid=valid)
                present = [x for x in CLASSES if sample.labels[x][valid].any()] or [cls_pick]
                focus = st.radio("Classe exibida", present, horizontal=True,
                                 index=present.index(cls_pick) if cls_pick in present else 0,
                                 format_func=core.CLASS_LABELS.get, key="clf_focus")
                ci = CLASSES.index(focus)
                gt = sample.labels[focus] & valid
                orc = _to_mask(seg, kept, gtc[:, ci] / np.maximum(vc, 1) >= 0.5, valid)
                clf = _to_mask(seg, kept, pred[focus], valid)
                pmap = _to_mask(seg, kept, prob[focus].astype(np.float32), valid, 0.0)

                def iou(a_, b_):
                    u = (a_ | b_).sum()
                    return (a_ & b_).sum() / u if u else float("nan")
                cols = st.columns(4, gap="small")
                rgb = viz.invalid_overlay(sample.rgb, valid)
                cols[0].image(viz.gt_overlay(rgb, gt), width="stretch",
                              caption=f"Gabarito · {core.CLASS_LABELS[focus]}")
                cols[1].image(viz.class_overlay(viz.boundaries(rgb, seg), gt, orc),
                              width="stretch",
                              caption=f"Oráculo (cobertura ≥ 0,5) · IoU {iou(orc, gt):.2f}"
                              .replace(".", ","))
                cols[2].image(viz.class_overlay(rgb, gt, clf), width="stretch",
                              caption=f"Classificador · IoU {iou(clf, gt):.2f}".replace(".", ","))
                heat = (np.array(px.colors.sample_colorscale(
                    P["blues"], np.linspace(0, 1, 256), colortype="tuple")) * 255)
                hm = heat[(np.clip(pmap, 0, 1) * 255).astype(int)].astype(np.uint8)
                hm[~valid] = (hm[~valid] * 0.35).astype(np.uint8)
                cols[3].image(hm, width="stretch",
                              caption="Probabilidade do classificador (claro → escuro)")
                st.caption(f"Tile `{tid}` · {method}: {len(kept)} superpixels com pixels "
                           f"válidos · limiar de decisão "
                           f"{float(clf_model.load(method)[focus]['threshold'][0]):.2f}"
                           .replace(".", ",") + " · azul = predição, contorno laranja = "
                           "gabarito.")
                rows = []
                for x in present:
                    j = CLASSES.index(x)
                    g = sample.labels[x] & valid
                    rows.append({"Classe": core.CLASS_LABELS[x],
                                 "IoU oráculo": iou(_to_mask(seg, kept, gtc[:, j] / np.maximum(vc, 1) >= 0.5, valid), g),
                                 "IoU classificador": iou(_to_mask(seg, kept, pred[x], valid), g)})
                st.dataframe(pd.DataFrame(rows).style.format(
                    {"IoU oráculo": "{:.2f}", "IoU classificador": "{:.2f}"}, decimal=","),
                    hide_index=True)

    # ── Por classe ─────────────────────────────────────────────
    with tabs[2]:
        piv = c.pivot(index="method", columns="classe", values="IoU_clf").loc[r["method"]]
        piv = piv[piv.mean().sort_values(ascending=False).index]
        fig = px.imshow(piv.rename(columns=core.CLASS_LABELS), text_auto=".2f",
                        aspect="auto", color_continuous_scale=P["blues"], zmin=0, zmax=0.45,
                        labels=dict(x="", y="", color="IoU"))
        fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, theme="streamlit", config=PLOT_CFG)
        st.caption("IoU com classificador por classe; métodos na ordem do classificador.")
        takeaway("Water e drydown são as classes mais fáceis (IoU 0,45–0,52). Planter skip "
                 "é a que mais separa os métodos (SEEDS 0,19 e Quickshift 0,17, contra 0,13 "
                 "da grade). Storm damage, rara, não foi acertada por nenhum.")

    # ── Protocolo ──────────────────────────────────────────────
    with tabs[3]:
        st.markdown(
            "- **Dados:** 5.000 tiles do *train* (1.208 talhões, semente 42) e as 18.334 "
            "imagens do *val* (656 talhões); nenhum talhão em comum. 20% dos talhões do "
            "treino (979 tiles) ajustam o limiar.\n"
            "- **Rótulo de treino:** classes com cobertura ≥ 0,5 no superpixel (multirrótulo).\n"
            "- **Atributos:** média e desvio de R, G, B, NIR, NDVI e gradiente; diferença para "
            "o tile; média dos vizinhos e diferença para ela; contexto do tile; área, fração "
            "válida, compacidade e número de vizinhos (40 no total).\n"
            "- **Modelo:** HistGradientBoosting por anomalia, mesmos hiperparâmetros para "
            "todos os métodos, peso por pixels com rebalanceamento por classe; limiar que "
            "maximiza o IoU no conjunto de ajuste.\n"
            "- **Métrica:** IoU em pixels por classe somando interseção e união nas 18.334 imagens "
            "(padrão do Agriculture-Vision); mIoU-a = média das 9 anomalias.\n"
            "- **Código:** `experiments/clf_features.py`, `clf_train.py`, `clf_analysis.py`, "
            "`clf_full.py`, `clf_export.py`. Os modelos da aba *Ao vivo* (`demo/models/`) "
            "são os mesmos do experimento: 4.021 tiles de treino e limiar ajustado em 979.")


# ─────────────────────────────────────────────────────────────────
# Página 4 — Sobre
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
    st.Page(page_findings, title="Achados", icon=":material/lightbulb:",
            url_path="achados"),
    st.Page(page_classifier, title="Classificador", icon=":material/model_training:",
            url_path="classificador"),
    st.Page(page_about, title="Sobre", icon=":material/info:", url_path="sobre"),
])
nav.run()
