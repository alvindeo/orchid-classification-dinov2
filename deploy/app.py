"""
app.py — Orchid52 Classifier
"""

import io
import sys
import os

import streamlit as st
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import load_model_from_hub, run_inference

st.set_page_config(
    page_title="Orchid52 Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

CLASS_NAMES = [
    "Anoectochilus burmanicus Rolfe",
    "Bulbophyllum auricomum Lindl",
    "Bulbophyllum dayanum Rchb",
    "Bulbophyllum lasiochilum Par. & Rchb",
    "Bulbophyllum limbatum",
    "Bulbophyllum longissimum (Ridl.) Ridl",
    "Bulbophyllum medusae (Lindl.) Rchb",
    "Bulbophyllum patens King ex Hk.f",
    "Bulbophyllum rufuslabrum",
    "Bulbophyllum siamensis Rchb",
    "Calanthe rubens",
    "Chiloschista parishii Seidenf",
    "Chiloschista viridiflora Seidenf",
    "Cymbidium aloifolium (L.) Sw",
    "Dendrobium chrysotoxum Lindl",
    "Dendrobium farmeri Paxt",
    "Dendrobium fimbriatum Hook",
    "Dendrobium lindleyi Steud",
    "Dendrobium pulchellum Roxb",
    "Dendrobium pulchellum",
    "Dendrobium secundum Bl-Lindl",
    "Dendrobium senile Par. & Rchb.f",
    "Dendrobium signatum Rchb. f",
    "Dendrobium thyrsiflorum Rchb. f",
    "Dendrobium tortile Lindl",
    "Dendrobium tortile",
    "Hygrochilus parishii var. marriottiana",
    "Paphiopedilum bellatulum",
    "Paphiopedilum callosum",
    "Paphiopedilum charlesworthii",
    "Paphiopedilum concolor",
    "Paphiopedilum exul",
    "Paphiopedilum godefroyae",
    "Paphiopedilum gratrixianum",
    "Paphiopedilum henryanum",
    "Paphiopedilum intanon-villosum",
    "Paphiopedilum niveum (Rchb.f.) Stein",
    "Paphiopedilum parishii",
    "Paphiopedilum spicerianum",
    "Paphiopedilum sukhakulii",
    "Pelatantheria bicuspidata Tang & Wang",
    "Pelatantheria insectiflora (Rchb.f.) Ridl",
    "Phaius tankervilleae (Banks) Blume",
    "Phalaenopsis cornucervi (Breda) Bl. & Rchb.f",
    "Rhynchostylis gigantea (Lindl.) Ridl",
    "Trichoglottis orchideae (Koern) Garay",
    "Bulbophyllum auratum Lindl",
    "Bulbophyllum morphologorum Krzl",
    "Dendrobium cumulatum Lindl",
    "Maxillaria tenuifolia",
    "Paphiopedilum vejvarutianum",
    "Oncidium goldiana",
]

CONFIDENCE_THRESHOLD = 0.50


def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;0,700;1,400;1,500&display=swap');

    :root {
        --green-700: #15803d;
        --green-600: #16a34a;
        --green-500: #22c55e;
        --green-200: #bbf7d0;
        --green-100: #dcfce7;
        --green-50 : #f0fdf4;
        --slate-900: #0f172a;
        --slate-800: #1e293b;
        --slate-700: #334155;
        --slate-600: #475569;
        --slate-500: #64748b;
        --slate-400: #94a3b8;
        --slate-300: #cbd5e1;
        --slate-200: #e2e8f0;
        --slate-100: #f1f5f9;
        --slate-50 : #f8fafc;
        --white    : #ffffff;
        --red-600  : #dc2626;
        --red-100  : #fee2e2;
        --red-50   : #fef2f2;
        --radius   : 12px;
        --radius-sm: 8px;
        --shadow   : 0 1px 3px rgba(0,0,0,0.06),0 2px 8px rgba(0,0,0,0.04);
        --shadow-md: 0 4px 16px rgba(0,0,0,0.07),0 1px 4px rgba(0,0,0,0.04);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif !important;
    }

    /* Dot pattern background */
    .stApp {
        background-color: #f8fafc !important;
        background-image: radial-gradient(#e2e8f0 1px, transparent 1px) !important;
        background-size: 20px 20px !important;
    }

    #MainMenu, footer, header { visibility: hidden; }

    @keyframes fadeUp {
        from { opacity:0; transform:translateY(10px); }
        to   { opacity:1; transform:translateY(0); }
    }
    @keyframes spin {
        to { transform: rotate(360deg); }
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--white) !important;
        border-right: 1px solid var(--slate-100) !important;
    }
    [data-testid="stSidebar"] * { color: var(--slate-700) !important; }

    .sb-logo {
        display: flex; align-items: center; gap: 10px;
        padding-bottom: 20px;
        border-bottom: 1px solid var(--slate-100);
        margin-bottom: 24px;
    }
    .sb-logo-icon {
        width: 36px; height: 36px; border-radius: 8px;
        background: var(--green-50); border: 1px solid var(--green-100);
        display: flex; align-items: center; justify-content: center;
        font-size: 1rem; flex-shrink: 0;
    }
    .sb-logo-name {
        font-size: 0.9rem; font-weight: 600;
        color: var(--slate-900) !important;
    }
    .sb-logo-sub { font-size: 0.7rem; color: var(--slate-400) !important; }

    .sb-sec { margin-bottom: 22px; }
    .sb-sec-title {
        font-size: 0.65rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.1em;
        color: var(--slate-400) !important; margin-bottom: 8px;
    }
    .sb-row {
        display: flex; justify-content: space-between; align-items: center;
        padding: 6px 0; border-bottom: 1px solid var(--slate-50);
        font-size: 0.78rem;
    }
    .sb-row:last-child { border-bottom: none; }
    .sb-k { color: var(--slate-500) !important; }
    .sb-v { font-weight: 500; color: var(--slate-800) !important; }
    .sb-v.g { color: var(--green-600) !important; }

    .sb-step {
        display: flex; gap: 8px; margin-bottom: 8px;
        font-size: 0.77rem; color: var(--slate-600) !important;
        line-height: 1.5; align-items: flex-start;
    }
    .sb-step-n {
        min-width: 16px; height: 16px; border-radius: 50%;
        background: var(--green-100); color: var(--green-700) !important;
        font-size: 0.6rem; font-weight: 700;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0; margin-top: 1px;
    }
    .sb-link {
        display: flex; align-items: center; justify-content: space-between;
        font-size: 0.78rem; color: var(--slate-600) !important;
        text-decoration: none !important;
        padding: 7px 0; border-bottom: 1px solid var(--slate-50);
        transition: color 0.15s;
    }
    .sb-link:last-child { border-bottom: none; }
    .sb-link:hover { color: var(--green-600) !important; }

    /* ── Main card ── */
    .main-card {
        background: var(--white);
        border: 1px solid var(--slate-200);
        border-radius: var(--radius);
        padding: 40px 44px 36px;
        box-shadow: var(--shadow);
        animation: fadeUp 0.45s ease-out;
        margin-bottom: 20px;
    }

    /* ── Header ── */
    .h-eyebrow {
        font-size: 0.7rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.1em;
        color: var(--green-600) !important;
        display: flex; align-items: center; gap: 8px;
        margin-bottom: 10px;
    }
    .h-eyebrow-line {
        display: inline-block; width: 18px; height: 2px;
        background: var(--green-500); border-radius: 1px;
    }
    .h-title {
        font-size: 1.9rem; font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.03em; line-height: 1.2;
        margin-bottom: 8px;
    }
    .h-desc {
        font-size: 0.88rem; color: var(--slate-500) !important;
        line-height: 1.65; max-width: 520px; margin-bottom: 20px;
    }
    .chips { display: flex; gap: 6px; flex-wrap: wrap; }
    .chip {
        display: inline-flex; align-items: center; gap: 4px;
        padding: 3px 10px; border-radius: 999px;
        font-size: 0.7rem; font-weight: 500;
        background: var(--slate-100); color: var(--slate-600) !important;
        border: 1px solid var(--slate-200);
    }
    .chip.g {
        background: var(--green-50); color: var(--green-700) !important;
        border-color: var(--green-200);
    }
    .chip-dot {
        width: 4px; height: 4px; border-radius: 50%;
        background: currentColor; opacity: 0.5;
    }

    /* ── Divider ── */
    .divider {
        border: none; border-top: 1px solid var(--slate-100);
        margin: 28px 0;
    }

    /* ── Section label ── */
    .sec-label {
        font-size: 0.68rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.09em;
        color: var(--slate-400) !important;
        margin-bottom: 12px; padding-bottom: 8px;
        border-bottom: 1px solid var(--slate-100);
    }

    /* ── Upload area ── */
    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed var(--slate-300) !important;
        border-radius: var(--radius-sm) !important;
        background: var(--slate-50) !important;
        transition: all 0.2s !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--green-500) !important;
        background: var(--green-50) !important;
    }

    /* ── Image frame ── */
    .img-frame {
        border-radius: var(--radius-sm); overflow: hidden;
        border: 1px solid var(--slate-200);
        box-shadow: var(--shadow); margin-top: 14px;
        background: var(--slate-50);
    }

    /* ── Tombol ── */
    .stButton > button[kind="primary"] {
        background: var(--green-600) !important;
        border: none !important;
        border-radius: var(--radius-sm) !important;
        font-weight: 500 !important; font-size: 0.87rem !important;
        letter-spacing: 0.01em !important;
        box-shadow: 0 1px 2px rgba(22,163,74,0.25) !important;
        transition: all 0.2s !important;
    }
    .stButton > button[kind="primary"]:hover {
        background: var(--green-700) !important;
        box-shadow: 0 4px 12px rgba(22,163,74,0.3) !important;
        transform: translateY(-1px) !important;
    }
    .stButton > button:not([kind="primary"]) {
        border-radius: var(--radius-sm) !important;
        font-size: 0.84rem !important;
    }

    /* ── Result box — Native Streamlit override ── */
    .result-header-box {
        background: var(--green-50);
        border: 1px solid var(--green-200);
        border-left: 4px solid var(--green-500);
        border-radius: var(--radius-sm);
        padding: 20px 24px;
        margin-bottom: 16px;
        animation: fadeUp 0.4s ease-out;
    }
    .result-status {
        font-size: 0.65rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.1em;
        color: var(--green-600) !important; margin-bottom: 6px;
    }
    .result-name {
        font-size: 1.3rem; font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.02em; line-height: 1.3;
        font-style: italic;
    }
    .result-genus {
        font-size: 0.78rem; color: var(--slate-500) !important;
        margin-top: 4px; font-style: normal;
    }

    .conf-box {
        background: var(--white); border: 1px solid var(--slate-200);
        border-radius: var(--radius-sm); padding: 16px 20px;
        margin-bottom: 16px;
    }
    .conf-top {
        display: flex; justify-content: space-between; align-items: baseline;
        margin-bottom: 10px;
    }
    .conf-title {
        font-size: 0.7rem; font-weight: 600;
        text-transform: uppercase; letter-spacing: 0.08em;
        color: var(--slate-500) !important;
    }
    .conf-num {
        font-size: 1.6rem; font-weight: 600;
        color: var(--slate-900) !important; letter-spacing: -0.03em;
    }
    .conf-track {
        height: 6px; background: var(--slate-100);
        border-radius: 999px; overflow: hidden;
    }
    .conf-bar {
        height: 100%; border-radius: 999px;
        background: linear-gradient(90deg, var(--green-600), var(--green-500));
    }
    .conf-bar.med {
        background: linear-gradient(90deg, #d97706, #f59e0b);
    }

    .info-pills {
        display: flex; gap: 8px; flex-wrap: wrap;
        margin-bottom: 4px;
    }
    .info-pill {
        display: inline-flex; align-items: center; gap: 4px;
        padding: 4px 10px; border-radius: 999px;
        font-size: 0.7rem; font-weight: 500;
        background: var(--white); color: var(--slate-600) !important;
        border: 1px solid var(--slate-200);
    }

    /* ── Not recognized ── */
    .not-rec-box {
        background: var(--red-50); border: 1px solid #fecaca;
        border-left: 4px solid #f87171;
        border-radius: var(--radius-sm); padding: 20px 24px;
        margin-bottom: 16px; animation: fadeUp 0.4s ease-out;
    }
    .not-rec-status {
        font-size: 0.65rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.1em;
        color: var(--red-600) !important; margin-bottom: 6px;
    }
    .not-rec-title {
        font-size: 1.1rem; font-weight: 600;
        color: var(--slate-900) !important; margin-bottom: 8px;
    }
    .not-rec-msg {
        font-size: 0.82rem; color: var(--slate-600) !important;
        line-height: 1.65;
    }
    .not-rec-hint {
        margin-top: 14px; padding: 10px 14px;
        background: var(--white); border-radius: var(--radius-sm);
        border: 1px solid var(--slate-200);
        font-size: 0.76rem; color: var(--slate-500) !important;
        line-height: 1.6;
    }

    /* ── Placeholder ── */
    .ph-box {
        border: 1.5px dashed var(--slate-200);
        border-radius: var(--radius-sm); min-height: 240px;
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        gap: 8px; background: var(--white);
        color: var(--slate-400) !important;
    }
    .ph-icon { font-size: 1.8rem; opacity: 0.3; }
    .ph-text { font-size: 0.8rem; text-align: center; line-height: 1.6; }

    /* ── Loading ── */
    .loading-box {
        display: flex; flex-direction: column;
        align-items: center; justify-content: center;
        padding: 48px; gap: 14px;
    }
    .spinner {
        width: 28px; height: 28px;
        border: 3px solid var(--slate-200);
        border-top-color: var(--green-600);
        border-radius: 50%; animation: spin 0.75s linear infinite;
    }
    .loading-t {
        font-size: 0.82rem; color: var(--slate-500) !important;
    }

    /* ── Footer ── */
    .app-footer {
        text-align: center; padding: 16px 0 4px;
        font-size: 0.72rem; color: var(--slate-400) !important;
        line-height: 1.8;
    }

    /* ── Error ── */
    .err-box {
        border: 1px solid #fcd34d; border-radius: var(--radius-sm);
        padding: 18px 22px; background: #fffbeb;
        font-size: 0.83rem; color: #92400e !important; line-height: 1.6;
    }

    /* Streamlit metric override */
    [data-testid="stMetric"] {
        background: var(--slate-50) !important;
        border: 1px solid var(--slate-100) !important;
        border-radius: var(--radius-sm) !important;
        padding: 14px 18px !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem !important;
        font-weight: 600 !important;
        color: var(--slate-900) !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important;
        color: var(--slate-500) !important;
        text-transform: uppercase !important;
        letter-spacing: 0.06em !important;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = load_model_from_hub(device)
        return model, device
    except Exception as e:
        return None, str(e)


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sb-logo">
            <div class="sb-logo-icon">🌿</div>
            <div>
                <div class="sb-logo-name">Orchid52</div>
                <div class="sb-logo-sub">Classification System</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Model info
        st.markdown('<div class="sb-sec"><div class="sb-sec-title">Arsitektur Model</div>',
                    unsafe_allow_html=True)
        for k, v, g in [
            ("Backbone",  "DINOv2 ViT-B/14", False),
            ("Input",     "518 × 518 px",     False),
            ("Embedding", "768 dim",           False),
            ("Kelas",     "52 spesies",        False),
            ("Dropout",   "0.2",               False),
        ]:
            st.markdown(f"""
            <div class="sb-row">
                <span class="sb-k">{k}</span>
                <span class="sb-v {'g' if g else ''}">{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Evaluasi
        st.markdown('<div class="sb-sec"><div class="sb-sec-title">Evaluasi</div>',
                    unsafe_allow_html=True)
        for k, v, g in [
            ("Test Accuracy",   "98.24%",    True),
            ("Min. Confidence", "≥ 50%",     False),
            ("Dataset",         "Orchid-52", False),
            ("Origin",          "Thailand",  False),
        ]:
            st.markdown(f"""
            <div class="sb-row">
                <span class="sb-k">{k}</span>
                <span class="sb-v {'g' if g else ''}">{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Panduan
        st.markdown('<div class="sb-sec"><div class="sb-sec-title">Panduan</div>',
                    unsafe_allow_html=True)
        for i, s in enumerate([
            "Upload foto anggrek (JPG/PNG/WEBP)",
            "Klik tombol Analisis Gambar",
            "Baca hasil identifikasi spesies",
            "Gunakan foto yang jelas & terang",
        ], 1):
            st.markdown(f"""
            <div class="sb-step">
                <div class="sb-step-n">{i}</div>
                <span>{s}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Tautan
        st.markdown('<div class="sb-sec"><div class="sb-sec-title">Tautan</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <a class="sb-link"
           href="https://github.com/alvindeo/orchid-classification-dinov2"
           target="_blank">GitHub Repository <span style="opacity:.4">↗</span></a>
        <a class="sb-link"
           href="https://huggingface.co/AlvinDeo/orchid52-dinov2"
           target="_blank">Hugging Face Model <span style="opacity:.4">↗</span></a>
        <a class="sb-link"
           href="https://ieee-dataport.org/open-access/orchid-flower-dataset"
           target="_blank">Orchid-52 Dataset <span style="opacity:.4">↗</span></a>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_header():
    st.markdown("""
    <div class="h-eyebrow">
        <span class="h-eyebrow-line"></span>
        Deep Learning · Computer Vision · Botany
    </div>
    <div class="h-title">Orchid Species Classifier</div>
    <div class="h-desc">
        Identifikasi spesies anggrek asli Thailand dari foto menggunakan
        Vision Transformer DINOv2 ViT-B/14. Mendukung 52 spesies
        dari dataset Orchid-52 (Sarachai et al., 2019).
    </div>
    <div class="chips">
        <span class="chip g"><span class="chip-dot"></span>98.24% Accuracy</span>
        <span class="chip">DINOv2 ViT-B/14</span>
        <span class="chip">52 Spesies</span>
        <span class="chip">518 × 518 px</span>
        <span class="chip">Orchid-52</span>
    </div>
    """, unsafe_allow_html=True)


def render_result_success(name: str, conf: float):
    """Render hasil prediksi menggunakan komponen native Streamlit."""
    pct   = conf * 100
    genus = name.split()[0] if name else ""

    # Header box — identitas spesies
    st.markdown(f"""
    <div class="result-header-box">
        <div class="result-status">✓ &nbsp;Spesies Teridentifikasi</div>
        <div class="result-name">{name}</div>
        <div class="result-genus">Genus: {genus} &nbsp;·&nbsp; Famili: Orchidaceae &nbsp;·&nbsp; Thailand</div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence — render sebagai HTML statis (bukan di dalam st.empty)
    conf_cls = "med" if pct < 80 else ""
    st.markdown(f"""
    <div class="conf-box">
        <div class="conf-top">
            <span class="conf-title">Confidence Score</span>
            <span class="conf-num">{pct:.1f}%</span>
        </div>
        <div class="conf-track">
            <div class="conf-bar {conf_cls}" style="width:{pct:.1f}%"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Info pills
    st.markdown("""
    <div class="info-pills">
        <span class="info-pill">🌿 Orchidaceae</span>
        <span class="info-pill">📍 Thailand</span>
        <span class="info-pill">📊 Orchid-52 Dataset</span>
        <span class="info-pill">🤖 DINOv2 ViT-B/14</span>
    </div>
    """, unsafe_allow_html=True)


def render_result_fail():
    """Render pesan tidak teridentifikasi."""
    st.markdown("""
    <div class="not-rec-box">
        <div class="not-rec-status">⚠ &nbsp;Tidak Teridentifikasi</div>
        <div class="not-rec-title">Spesies Tidak Ditemukan</div>
        <div class="not-rec-msg">
            Gambar yang diunggah tidak dapat dicocokkan dengan salah satu
            dari 52 spesies anggrek dalam dataset Orchid-52.
            Tingkat kepercayaan model di bawah ambang batas 50%.
        </div>
        <div class="not-rec-hint">
            <strong>Saran:</strong> Pastikan foto menampilkan anggrek dengan jelas,
            pencahayaan cukup, dan spesies termasuk dalam 52 spesies Thailand
            yang didukung dataset ini.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1, 1])
    with col2:
        if st.button("🔄 Coba Gambar Lain", use_container_width=True):
            st.rerun()


def render_footer():
    st.markdown("""
    <div class="app-footer">
        Orchid52 Classification System &nbsp;·&nbsp; DINOv2 ViT-B/14 &nbsp;·&nbsp; AlvinDeo &nbsp;·&nbsp; 2024<br>
        Dataset: Orchid-52 (Sarachai et al., IDEAL 2019) &nbsp;·&nbsp; Untuk keperluan penelitian akademik<br>
        Konfirmasi taksonomi oleh ahli botani tetap diperlukan untuk penggunaan ilmiah.
    </div>
    """, unsafe_allow_html=True)


def main():
    inject_css()
    render_sidebar()

    # ── Main card wrapper ──
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    render_header()
    st.markdown('<hr class="divider">', unsafe_allow_html=True)

    # ── Load model ──
    model, device_or_err = get_model()
    if model is None:
        st.markdown(f"""
        <div class="err-box">
            <strong>⚠️ Gagal memuat model</strong><br>
            Pastikan koneksi internet aktif dan repositori Hugging Face tersedia.<br>
            <code style="font-size:0.75rem;color:#92400e;">{device_or_err}</code>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("🔄 Muat Ulang", type="primary"):
            st.cache_resource.clear()
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        render_footer()
        return

    device = device_or_err

    # ── Layout 2 kolom ──
    col_left, col_right = st.columns([1, 1], gap="large")

    # ============================================================
    # KIRI — Upload & preview gambar
    # ============================================================
    with col_left:
        st.markdown('<div class="sec-label">Upload Gambar</div>',
                    unsafe_allow_html=True)

        uploaded = st.file_uploader(
            label="Upload foto anggrek",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            help="Format: JPG, PNG, WEBP, BMP · Maks 200MB",
        )

        if uploaded:
            try:
                raw   = uploaded.read()
                img   = Image.open(io.BytesIO(raw)).convert("RGB")
                # Preview gambar
                st.markdown('<div class="img-frame">', unsafe_allow_html=True)
                st.image(img, use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                run_btn = st.button(
                    "Analisis Gambar",
                    type="primary",
                    use_container_width=True,
                )
            except Exception:
                st.error("❌ File tidak valid atau corrupt. Silakan upload ulang.")
                st.markdown('</div>', unsafe_allow_html=True)
                return
        else:
            img     = None
            run_btn = False
            st.markdown("""
            <div class="ph-box">
                <span class="ph-icon">🌿</span>
                <span class="ph-text">
                    Belum ada gambar<br>
                    <span style="font-size:0.73rem;color:#cbd5e1;">
                        Upload foto anggrek untuk memulai
                    </span>
                </span>
            </div>
            """, unsafe_allow_html=True)

    # ============================================================
    # KANAN — Hasil identifikasi
    # ============================================================
    with col_right:
        st.markdown('<div class="sec-label">Hasil Identifikasi</div>',
                    unsafe_allow_html=True)

        if not uploaded:
            # Belum ada gambar — tampilkan placeholder
            st.markdown("""
            <div class="ph-box">
                <span class="ph-icon" style="opacity:0.2;">📊</span>
                <span class="ph-text">
                    Hasil prediksi akan muncul di sini<br>
                    <span style="font-size:0.73rem;color:#cbd5e1;">
                        Upload gambar terlebih dahulu
                    </span>
                </span>
            </div>
            """, unsafe_allow_html=True)

        elif uploaded and not run_btn:
            # Gambar sudah ada tapi belum dianalisis
            st.markdown("""
            <div class="ph-box">
                <span class="ph-icon" style="opacity:0.25;">🔍</span>
                <span class="ph-text">
                    Gambar siap dianalisis<br>
                    <span style="font-size:0.73rem;color:#cbd5e1;">
                        Klik tombol Analisis Gambar
                    </span>
                </span>
            </div>
            """, unsafe_allow_html=True)

        else:
            # ── Jalankan inferensi ──
            with st.spinner("Menganalisis gambar dengan DINOv2..."):
                try:
                    result = run_inference(
                        model       = model,
                        image       = img,
                        device      = device,
                        class_names = CLASS_NAMES,
                        top_k       = 1,
                        threshold   = CONFIDENCE_THRESHOLD,
                    )
                except Exception as e:
                    st.error(f"❌ Gagal menjalankan inferensi: {e}")
                    st.markdown('</div>', unsafe_allow_html=True)
                    render_footer()
                    return

            # ── Tampilkan hasil ──
            if result["recognized"]:
                render_result_success(result["top1_name"], result["top1_conf"])
            else:
                render_result_fail()

    st.markdown('</div>', unsafe_allow_html=True)  # tutup main-card
    render_footer()


if __name__ == "__main__":
    main()