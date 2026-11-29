"""
app.py — Orchid52 Classifier
Streamlit app untuk klasifikasi 52 spesies anggrek via DINOv2 ViT-B/14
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
    @import url('https://fonts.googleapis.com/css2?family=Inter:ital,wght@0,300;0,400;0,500;0,600;1,400&display=swap');

    :root {
        --green-700 : #15803d;
        --green-600 : #16a34a;
        --green-500 : #22c55e;
        --green-200 : #bbf7d0;
        --green-100 : #dcfce7;
        --green-50  : #f0fdf4;
        --slate-900 : #0f172a;
        --slate-800 : #1e293b;
        --slate-700 : #334155;
        --slate-600 : #475569;
        --slate-500 : #64748b;
        --slate-400 : #94a3b8;
        --slate-300 : #cbd5e1;
        --slate-200 : #e2e8f0;
        --slate-100 : #f1f5f9;
        --slate-50  : #f8fafc;
        --white     : #ffffff;
        --red-600   : #dc2626;
        --red-100   : #fee2e2;
        --red-50    : #fef2f2;
        --radius-sm : 8px;
        --radius    : 12px;
        --radius-lg : 16px;
        --shadow-sm : 0 1px 3px rgba(0,0,0,0.06), 0 1px 2px rgba(0,0,0,0.04);
        --shadow    : 0 4px 6px -1px rgba(0,0,0,0.07), 0 2px 4px -1px rgba(0,0,0,0.04);
        --shadow-md : 0 10px 15px -3px rgba(0,0,0,0.07), 0 4px 6px -2px rgba(0,0,0,0.04);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    }

    /* Background dengan subtle dot pattern */
    .stApp {
        background-color: #fafafa !important;
        background-image: radial-gradient(#e2e8f0 1px, transparent 1px) !important;
        background-size: 24px 24px !important;
    }

    #MainMenu, footer, header { visibility: hidden; }

    /* ── Animasi ── */
    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes fadeIn {
        from { opacity: 0; }
        to   { opacity: 1; }
    }

    @keyframes spinnerRotate {
        to { transform: rotate(360deg); }
    }

    @keyframes countUp {
        from { opacity: 0; transform: scale(0.85); }
        to   { opacity: 1; transform: scale(1); }
    }

    /* ── Main content wrapper ── */
    .main-wrap {
        background: var(--white);
        border-radius: var(--radius-lg);
        border: 1px solid var(--slate-200);
        padding: 40px 48px;
        margin-bottom: 24px;
        box-shadow: var(--shadow-sm);
        animation: fadeUp 0.5s ease-out;
    }

    /* ── Header ── */
    .app-header {
        margin-bottom: 40px;
    }

    .header-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--green-600) !important;
        margin-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    .header-eyebrow::before {
        content: '';
        display: inline-block;
        width: 20px;
        height: 2px;
        background: var(--green-500);
        border-radius: 1px;
    }

    .app-title {
        font-size: 2rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.03em;
        line-height: 1.2;
        margin-bottom: 10px;
    }

    .app-desc {
        font-size: 0.92rem;
        color: var(--slate-500) !important;
        font-weight: 400;
        line-height: 1.6;
        max-width: 540px;
    }

    .meta-chips {
        display: flex;
        gap: 8px;
        margin-top: 20px;
        flex-wrap: wrap;
    }

    .chip {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        background: var(--slate-100);
        color: var(--slate-600) !important;
        border: 1px solid var(--slate-200);
        letter-spacing: 0.01em;
    }

    .chip.green {
        background: var(--green-50);
        color: var(--green-700) !important;
        border-color: var(--green-200);
    }

    .chip-dot {
        width: 5px;
        height: 5px;
        border-radius: 50%;
        background: currentColor;
        opacity: 0.6;
    }

    /* ── Upload section ── */
    .section-heading {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--slate-500) !important;
        margin-bottom: 12px;
        padding-bottom: 8px;
        border-bottom: 1px solid var(--slate-100);
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed var(--slate-300) !important;
        border-radius: var(--radius) !important;
        background: var(--slate-50) !important;
        transition: all 0.2s ease !important;
        min-height: 120px !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--green-500) !important;
        background: var(--green-50) !important;
    }

    /* ── Image preview ── */
    .img-frame {
        border-radius: var(--radius);
        overflow: hidden;
        border: 1px solid var(--slate-200);
        box-shadow: var(--shadow-sm);
        background: var(--slate-50);
        margin-top: 16px;
        animation: fadeIn 0.4s ease-out;
        position: relative;
    }

    .img-frame::after {
        content: '';
        position: absolute;
        inset: 0;
        border-radius: var(--radius);
        box-shadow: inset 0 0 0 1px rgba(0,0,0,0.06);
        pointer-events: none;
    }

    /* ── Tombol analisis ── */
    .stButton > button[kind="primary"] {
        background: var(--green-600) !important;
        border: none !important;
        border-radius: var(--radius-sm) !important;
        font-weight: 500 !important;
        font-size: 0.88rem !important;
        padding: 10px 20px !important;
        letter-spacing: 0.01em !important;
        transition: all 0.2s ease !important;
        box-shadow: 0 1px 2px rgba(22,163,74,0.3) !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: var(--green-700) !important;
        box-shadow: 0 4px 12px rgba(22,163,74,0.35) !important;
        transform: translateY(-1px) !important;
    }

    /* ── Loading ── */
    .loading-wrap {
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        padding: 48px 20px;
        gap: 16px;
        animation: fadeIn 0.3s ease-out;
    }

    .spinner {
        width: 32px;
        height: 32px;
        border: 3px solid var(--slate-200);
        border-top-color: var(--green-600);
        border-radius: 50%;
        animation: spinnerRotate 0.8s linear infinite;
    }

    .loading-text {
        font-size: 0.85rem;
        color: var(--slate-500) !important;
        font-weight: 400;
        letter-spacing: 0.01em;
    }

    /* ── Result card ── */
    .result-wrap {
        animation: fadeUp 0.5s ease-out;
    }

    .result-card {
        background: var(--white);
        border: 1px solid var(--slate-200);
        border-radius: var(--radius-lg);
        overflow: hidden;
        box-shadow: var(--shadow);
    }

    /* Accent bar di atas card */
    .result-card-accent {
        height: 3px;
        background: linear-gradient(90deg, var(--green-500), var(--green-300));
        border-radius: 3px 3px 0 0;
    }

    .result-card-body {
        padding: 32px;
    }

    .result-eyebrow {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--green-600) !important;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 6px;
    }

    .result-eyebrow-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--green-500);
        display: inline-block;
    }

    .result-species-name {
        font-size: 1.5rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.02em;
        line-height: 1.3;
        margin-bottom: 4px;
        font-style: italic;
    }

    .result-family {
        font-size: 0.8rem;
        color: var(--slate-500) !important;
        margin-bottom: 28px;
        font-style: normal;
    }

    /* Confidence meter */
    .conf-section {
        background: var(--slate-50);
        border: 1px solid var(--slate-100);
        border-radius: var(--radius-sm);
        padding: 20px 24px;
        margin-bottom: 20px;
    }

    .conf-label-row {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        margin-bottom: 10px;
    }

    .conf-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--slate-500) !important;
    }

    .conf-value {
        font-size: 1.75rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.03em;
        line-height: 1;
        animation: countUp 0.5s ease-out;
    }

    .conf-track {
        height: 8px;
        background: var(--slate-200);
        border-radius: 999px;
        overflow: hidden;
    }

    .conf-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, var(--green-500), var(--green-400));
        transition: width 0.8s ease-out;
    }

    .conf-fill.high   { background: linear-gradient(90deg, var(--green-600), var(--green-500)); }
    .conf-fill.medium { background: linear-gradient(90deg, #f59e0b, #fbbf24); }
    .conf-fill.low    { background: linear-gradient(90deg, #ef4444, #f87171); }

    /* Info row bawah card */
    .result-meta-row {
        display: flex;
        gap: 12px;
        flex-wrap: wrap;
    }

    .result-meta-pill {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        padding: 5px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 500;
        background: var(--green-50);
        color: var(--green-700) !important;
        border: 1px solid var(--green-100);
    }

    /* ── Not recognized ── */
    .not-rec-card {
        background: var(--white);
        border: 1px solid #fecaca;
        border-radius: var(--radius-lg);
        overflow: hidden;
        box-shadow: var(--shadow-sm);
        animation: fadeUp 0.5s ease-out;
    }

    .not-rec-accent {
        height: 3px;
        background: linear-gradient(90deg, #f87171, #fca5a5);
    }

    .not-rec-body {
        padding: 32px;
        display: flex;
        gap: 20px;
        align-items: flex-start;
    }

    .not-rec-icon-wrap {
        width: 44px;
        height: 44px;
        border-radius: 50%;
        background: var(--red-100);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.1rem;
        flex-shrink: 0;
    }

    .not-rec-title {
        font-size: 1rem;
        font-weight: 600;
        color: var(--red-600) !important;
        margin-bottom: 6px;
        letter-spacing: -0.01em;
    }

    .not-rec-msg {
        font-size: 0.83rem;
        color: var(--slate-600) !important;
        line-height: 1.65;
    }

    .not-rec-hint {
        margin-top: 16px;
        padding: 12px 16px;
        background: var(--slate-50);
        border-radius: var(--radius-sm);
        font-size: 0.78rem;
        color: var(--slate-500) !important;
        border: 1px solid var(--slate-100);
        line-height: 1.6;
    }

    /* ── Placeholder state ── */
    .placeholder-box {
        border: 1.5px dashed var(--slate-200);
        border-radius: var(--radius-lg);
        height: 100%;
        min-height: 280px;
        display: flex;
        flex-direction: column;
        align-items: center;
        justify-content: center;
        gap: 10px;
        color: var(--slate-400) !important;
        background: var(--white);
    }

    .placeholder-icon {
        font-size: 2rem;
        opacity: 0.4;
    }

    .placeholder-text {
        font-size: 0.82rem;
        color: var(--slate-400) !important;
        text-align: center;
        line-height: 1.6;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--white) !important;
        border-right: 1px solid var(--slate-100) !important;
    }

    [data-testid="stSidebar"] > div {
        padding: 24px 20px !important;
    }

    .sb-logo-wrap {
        display: flex;
        align-items: center;
        gap: 10px;
        padding-bottom: 20px;
        border-bottom: 1px solid var(--slate-100);
        margin-bottom: 24px;
    }

    .sb-logo-icon {
        width: 36px;
        height: 36px;
        border-radius: 8px;
        background: var(--green-50);
        border: 1px solid var(--green-100);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1rem;
        flex-shrink: 0;
    }

    .sb-logo-name {
        font-size: 0.9rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.01em;
    }

    .sb-logo-sub {
        font-size: 0.7rem;
        color: var(--slate-400) !important;
    }

    .sb-section {
        margin-bottom: 24px;
    }

    .sb-section-title {
        font-size: 0.65rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--slate-400) !important;
        margin-bottom: 10px;
    }

    .sb-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 6px 0;
        border-bottom: 1px solid var(--slate-50);
        font-size: 0.78rem;
    }

    .sb-row:last-child { border-bottom: none; }
    .sb-key { color: var(--slate-500) !important; }
    .sb-val { font-weight: 500; color: var(--slate-800) !important; }
    .sb-val.green { color: var(--green-600) !important; }

    .sb-step {
        display: flex;
        gap: 10px;
        margin-bottom: 8px;
        font-size: 0.78rem;
        color: var(--slate-600) !important;
        line-height: 1.5;
        align-items: flex-start;
    }

    .sb-step-num {
        min-width: 16px;
        height: 16px;
        border-radius: 50%;
        background: var(--green-100);
        color: var(--green-700) !important;
        font-size: 0.6rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 2px;
    }

    .sb-link {
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-size: 0.78rem;
        color: var(--slate-600) !important;
        text-decoration: none !important;
        padding: 7px 0;
        border-bottom: 1px solid var(--slate-50);
        transition: color 0.15s;
    }

    .sb-link:last-child { border-bottom: none; }
    .sb-link:hover { color: var(--green-600) !important; }

    .sb-link-arrow {
        font-size: 0.65rem;
        color: var(--slate-300) !important;
    }

    /* ── Footer ── */
    .app-footer {
        text-align: center;
        padding: 20px 0 8px;
        font-size: 0.72rem;
        color: var(--slate-400) !important;
        line-height: 1.8;
        border-top: 1px solid var(--slate-100);
        margin-top: 32px;
    }

    /* ── Error ── */
    .err-card {
        border: 1px solid #fcd34d;
        border-radius: var(--radius);
        padding: 20px 24px;
        background: #fffbeb;
        font-size: 0.84rem;
        color: #92400e !important;
        animation: fadeUp 0.4s ease-out;
        line-height: 1.6;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = load_model_from_hub(device)
        return model, device
    except Exception as e:
        return None, str(e)


def render_header():
    st.markdown("""
    <div class="app-header">
        <div class="header-eyebrow">Deep Learning · Computer Vision</div>
        <div class="app-title">Orchid Species Classifier</div>
        <div class="app-desc">
            Identifikasi spesies anggrek asli Thailand dari foto
            menggunakan model Vision Transformer DINOv2 ViT-B/14.
            Mendukung 52 spesies dari dataset Orchid-52.
        </div>
        <div class="meta-chips">
            <span class="chip green">
                <span class="chip-dot"></span>
                98.24% Test Accuracy
            </span>
            <span class="chip">DINOv2 ViT-B/14</span>
            <span class="chip">52 Spesies</span>
            <span class="chip">518 × 518 px</span>
            <span class="chip">Orchid-52 Dataset</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sb-logo-wrap">
            <div class="sb-logo-icon">🌿</div>
            <div>
                <div class="sb-logo-name">Orchid52</div>
                <div class="sb-logo-sub">Classification System</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Arsitektur Model</div>',
                    unsafe_allow_html=True)
        for k, v in [
            ("Backbone",   "DINOv2 ViT-B/14"),
            ("Input",      "518 × 518 px"),
            ("Embedding",  "768 dim"),
            ("Kelas",      "52 spesies"),
            ("Dropout",    "0.2"),
        ]:
            st.markdown(f"""
            <div class="sb-row">
                <span class="sb-key">{k}</span>
                <span class="sb-val">{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Evaluasi</div>',
                    unsafe_allow_html=True)
        for k, v, cls in [
            ("Test Accuracy",    "98.24%", "green"),
            ("Min. Confidence",  "≥ 50%",  ""),
            ("Dataset",          "Orchid-52", ""),
            ("Origin",           "Thailand", ""),
        ]:
            st.markdown(f"""
            <div class="sb-row">
                <span class="sb-key">{k}</span>
                <span class="sb-val {cls}">{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Panduan</div>',
                    unsafe_allow_html=True)
        for i, s in enumerate([
            "Upload foto anggrek (JPG/PNG/WEBP)",
            "Klik tombol Analisis Gambar",
            "Baca hasil identifikasi spesies",
            "Gunakan foto yang jelas & terang",
        ], 1):
            st.markdown(f"""
            <div class="sb-step">
                <div class="sb-step-num">{i}</div>
                <span>{s}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Tautan</div>',
                    unsafe_allow_html=True)
        st.markdown("""
        <a class="sb-link"
           href="https://github.com/alvindeo/orchid-classification-dinov2"
           target="_blank">
            GitHub Repository
            <span class="sb-link-arrow">↗</span>
        </a>
        <a class="sb-link"
           href="https://huggingface.co/AlvinDeo/orchid52-dinov2"
           target="_blank">
            Hugging Face Model
            <span class="sb-link-arrow">↗</span>
        </a>
        <a class="sb-link"
           href="https://ieee-dataport.org/open-access/orchid-flower-dataset"
           target="_blank">
            Orchid-52 Dataset
            <span class="sb-link-arrow">↗</span>
        </a>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_loading():
    st.markdown("""
    <div class="loading-wrap">
        <div class="spinner"></div>
        <span class="loading-text">Menganalisis gambar dengan DINOv2...</span>
    </div>
    """, unsafe_allow_html=True)


def render_result(name: str, conf: float):
    pct      = conf * 100
    conf_cls = "high" if pct >= 80 else ("medium" if pct >= 60 else "low")

    # Ambil genus dari nama spesies (kata pertama)
    genus = name.split()[0] if name else ""

    st.markdown(f"""
    <div class="result-wrap">
        <div class="result-card">
            <div class="result-card-accent"></div>
            <div class="result-card-body">

                <div class="result-eyebrow">
                    <span class="result-eyebrow-dot"></span>
                    Spesies Teridentifikasi
                </div>

                <div class="result-species-name">{name}</div>
                <div class="result-family">Genus: {genus} · Orchidaceae</div>

                <div class="conf-section">
                    <div class="conf-label-row">
                        <span class="conf-label">Confidence Score</span>
                        <span class="conf-value">{pct:.1f}%</span>
                    </div>
                    <div class="conf-track">
                        <div class="conf-fill {conf_cls}" style="width:{pct:.1f}%;"></div>
                    </div>
                </div>

                <div class="result-meta-row">
                    <span class="result-meta-pill">✓ Teridentifikasi</span>
                    <span class="result-meta-pill">🌿 Orchidaceae</span>
                    <span class="result-meta-pill">📍 Thailand</span>
                </div>

            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_not_recognized():
    st.markdown("""
    <div class="not-rec-card">
        <div class="not-rec-accent"></div>
        <div class="not-rec-body">
            <div class="not-rec-icon-wrap">⚠️</div>
            <div style="flex:1;">
                <div class="not-rec-title">Spesies Tidak Teridentifikasi</div>
                <div class="not-rec-msg">
                    Gambar yang diunggah tidak dapat dicocokkan dengan salah satu
                    dari 52 spesies anggrek dalam dataset Orchid-52.
                    Tingkat kepercayaan model di bawah ambang batas 50%.
                </div>
                <div class="not-rec-hint">
                    <strong>Saran:</strong> Pastikan gambar berupa foto anggrek yang
                    jelas dengan pencahayaan yang baik. Model ini hanya mendukung
                    52 spesies anggrek asli Thailand dari dataset Orchid-52.
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([2, 1, 2])
    with col2:
        if st.button("Coba Lagi", use_container_width=True):
            st.rerun()


def render_footer():
    st.markdown("""
    <div class="app-footer">
        Orchid52 Classification System · DINOv2 ViT-B/14 · AlvinDeo · 2024<br>
        Dataset: Orchid-52 (Sarachai et al., IDEAL 2019) ·
        Dibuat untuk keperluan penelitian akademik.<br>
        Konfirmasi taksonomi oleh ahli botani tetap diperlukan untuk penggunaan ilmiah.
    </div>
    """, unsafe_allow_html=True)


def render_model_error(msg: str):
    st.markdown(f"""
    <div class="err-card">
        <strong>⚠️ Gagal memuat model</strong><br>
        Pastikan koneksi internet aktif dan repositori Hugging Face tersedia.<br>
        <code style="font-size:0.76rem; color:#92400e;">{msg}</code>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Muat Ulang", type="primary"):
        st.cache_resource.clear()
        st.rerun()


def main():
    inject_css()
    render_sidebar()

    # -- Wrapper putih di atas dot background --
    st.markdown('<div class="main-wrap">', unsafe_allow_html=True)
    render_header()

    model, device_or_err = load_model()
    if model is None:
        render_model_error(str(device_or_err))
        st.markdown('</div>', unsafe_allow_html=True)
        render_footer()
        return

    device = device_or_err

    # -- Divider tipis --
    st.markdown('<hr style="border:none;border-top:1px solid #f1f5f9;margin:0 0 32px;">', 
                unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<div class="section-heading">Upload Gambar</div>',
                    unsafe_allow_html=True)

        uploaded = st.file_uploader(
            label="Upload foto anggrek",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            help="Format: JPG, PNG, WEBP, BMP · Maks 200MB",
        )

        if uploaded:
            try:
                img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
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
                st.error("File tidak valid atau corrupt. Silakan upload ulang.")
                st.markdown('</div>', unsafe_allow_html=True)
                return
        else:
            st.markdown("""
            <div class="placeholder-box">
                <span class="placeholder-icon">🌿</span>
                <span class="placeholder-text">
                    Belum ada gambar<br>
                    <span style="font-size:0.75rem;">
                        Upload foto anggrek untuk memulai
                    </span>
                </span>
            </div>
            """, unsafe_allow_html=True)
            run_btn = False

    with col_right:
        st.markdown('<div class="section-heading">Hasil Identifikasi</div>',
                    unsafe_allow_html=True)

        if uploaded and run_btn:
            placeholder = st.empty()
            with placeholder:
                render_loading()

            try:
                result = run_inference(
                    model=model,
                    image=img,
                    device=device,
                    class_names=CLASS_NAMES,
                    top_k=1,
                    threshold=CONFIDENCE_THRESHOLD,
                )
            except Exception as e:
                placeholder.empty()
                st.error(f"Gagal menjalankan inferensi: {e}")
                st.markdown('</div>', unsafe_allow_html=True)
                render_footer()
                return

            placeholder.empty()

            if result["recognized"]:
                render_result(result["top1_name"], result["top1_conf"])
            else:
                render_not_recognized()

        elif not uploaded:
            st.markdown("""
            <div class="placeholder-box">
                <span class="placeholder-icon" style="opacity:0.25;">📊</span>
                <span class="placeholder-text">
                    Hasil prediksi akan muncul di sini<br>
                    <span style="font-size:0.75rem;">
                        Upload gambar terlebih dahulu
                    </span>
                </span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)
    render_footer()


if __name__ == "__main__":
    main()