"""
app.py — Aplikasi Inferensi Orchid52 Classification
=======================================================================
Proyek  : Orchid52 Classification dengan DINOv2 ViT-B/14
Deskripsi: Antarmuka web Streamlit untuk menginferensi 52 spesies anggrek
HF Repo : AlvinDeo/orchid52-dinov2
GitHub  : https://github.com/alvindeo/orchid-classification-dinov2

Cara jalankan:
  python -m streamlit run deploy/app.py
=======================================================================
"""

import io
import sys
import os

import streamlit as st
import torch
from PIL import Image

# -- Tambahkan direktori deploy ke sys.path agar model.py dapat diimpor --
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model import load_model_from_hub, run_inference


# =======================================================================
# SECTION A — KONFIGURASI HALAMAN & CLASS NAMES
# =======================================================================

# -- Konfigurasi halaman Streamlit (HARUS dipanggil pertama) --
st.set_page_config(
    page_title      ="Orchid52 Classifier",
    page_icon       ="🌸",
    layout          ="wide",
    initial_sidebar_state="expanded",
    menu_items      ={
        "Get Help"    : "https://github.com/alvindeo/orchid-classification-dinov2",
        "Report a bug": "https://github.com/alvindeo/orchid-classification-dinov2/issues",
        "About"       : "Orchid52 Classifier — DINOv2 ViT-B/14 · 98.24% Test Accuracy",
    },
)

# ---------------------------------------------------------------------------
# CLASS_NAMES — Daftar 52 kelas anggrek (sorted alfabetis)
# ---------------------------------------------------------------------------
# Di-generate otomatis dari: sorted(os.listdir("dataset/train/"))
# Folder dataset: c:\udinusC\orchid-flower\dataset\train\
# Total kelas   : 52 (n0000 – n0051)
#
# Jika nama folder berubah, perbarui list ini agar urutannya
# PERSIS sama dengan sorted(os.listdir("path/train/")) saat training.
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "n0000", "n0001", "n0002", "n0003", "n0004",
    "n0005", "n0006", "n0007", "n0008", "n0009",
    "n0010", "n0011", "n0012", "n0013", "n0014",
    "n0015", "n0016", "n0017", "n0018", "n0019",
    "n0020", "n0021", "n0022", "n0023", "n0024",
    "n0025", "n0026", "n0027", "n0028", "n0029",
    "n0030", "n0031", "n0032", "n0033", "n0034",
    "n0035", "n0036", "n0037", "n0038", "n0039",
    "n0040", "n0041", "n0042", "n0043", "n0044",
    "n0045", "n0046", "n0047", "n0048", "n0049",
    "n0050", "n0051",
]  # len = 52, sudah sorted — cocok dengan output sorted(os.listdir("dataset/train/"))

# -- Konstanta aplikasi --
CONFIDENCE_THRESHOLD = 0.50   # Ambang batas confidence minimum
TOP_K                = 5      # Jumlah prediksi teratas yang ditampilkan


# =======================================================================
# SECTION B — BLOK CSS GLOBAL (Semua animasi & styling)
# =======================================================================

def inject_global_css():
    """
    Menyuntikkan semua CSS kustom dan animasi ke dalam halaman.
    Semua keyframes animasi yang diwajibkan ada di sini.
    """
    st.markdown("""
    <style>
    /* ------------------------------------------------------------------ */
    /* IMPORT FONT                                                          */
    /* ------------------------------------------------------------------ */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ------------------------------------------------------------------ */
    /* CSS CUSTOM PROPERTIES (Design Tokens)                               */
    /* ------------------------------------------------------------------ */
    :root {
        --orchid-primary : #7C3AED;
        --orchid-soft    : #9333EA;
        --orchid-mist    : #F3E8FF;
        --orchid-deep    : #5B21B6;
        --emerald        : #10B981;
        --emerald-light  : #D1FAE5;
        --danger         : #EF4444;
        --danger-light   : #FEE2E2;
        --canvas         : #F8FAFC;
        --charcoal       : #0F172A;
        --slate-600      : #475569;
        --slate-300      : #CBD5E1;
        --white          : #FFFFFF;
        --radius-lg      : 16px;
        --radius-xl      : 24px;
        --shadow-md      : 0 4px 24px rgba(124,58,237,0.10);
        --shadow-lg      : 0 8px 40px rgba(124,58,237,0.18);
        --transition-fast: 0.25s ease-out;
    }

    /* ------------------------------------------------------------------ */
    /* KEYFRAMES — SEMUA ANIMASI WAJIB                                     */
    /* ------------------------------------------------------------------ */

    /* 1. fadeIn — Hero header & card masuk */
    @keyframes fadeIn {
        from { opacity: 0; }
        to   { opacity: 1; }
    }

    /* 2. slideUp — Result card entry */
    @keyframes slideUp {
        from {
            opacity  : 0;
            transform: translateY(30px);
        }
        to {
            opacity  : 1;
            transform: translateY(0);
        }
    }

    /* 3. barGrow — Progress bar Top-5 grow dari kiri */
    @keyframes barGrow {
        from { transform: scaleX(0); }
        to   { transform: scaleX(1); }
    }

    /* 4. pulse — Upload zone border glow loop */
    @keyframes pulse {
        0%   { transform: scale(1);    box-shadow: 0 0 0 0   rgba(124,58,237,0.20); }
        50%  { transform: scale(1.02); box-shadow: 0 0 0 8px rgba(124,58,237,0.00); }
        100% { transform: scale(1);    box-shadow: 0 0 0 0   rgba(124,58,237,0.00); }
    }

    /* 5. shake — Not-recognized card (sekali jalan) */
    @keyframes shake {
        0%   { transform: translateX(0);    }
        10%  { transform: translateX(-8px); }
        20%  { transform: translateX(8px);  }
        30%  { transform: translateX(-6px); }
        40%  { transform: translateX(6px);  }
        50%  { transform: translateX(-4px); }
        60%  { transform: translateX(4px);  }
        70%  { transform: translateX(-2px); }
        80%  { transform: translateX(2px);  }
        90%  { transform: translateX(-1px); }
        100% { transform: translateX(0);    }
    }

    /* 6. shimmer — Loading skeleton gradient geser */
    @keyframes shimmer {
        0%   { background-position: -200% center; }
        100% { background-position:  200% center; }
    }

    /* 7. spinnerRotate — Loading spinner */
    @keyframes spinnerRotate {
        from { transform: rotate(0deg);   }
        to   { transform: rotate(360deg); }
    }

    /* 8. glowBorder — Upload zone border glow on hover */
    @keyframes glowBorder {
        0%, 100% { border-color: var(--orchid-primary); box-shadow: 0 0  8px rgba(124,58,237,0.30); }
        50%      { border-color: var(--orchid-soft);    box-shadow: 0 0 20px rgba(147,51,234,0.50); }
    }

    /* ------------------------------------------------------------------ */
    /* GLOBAL BASE STYLES                                                   */
    /* ------------------------------------------------------------------ */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        color      : var(--charcoal) !important;
    }

    .stApp {
        background-color: var(--canvas) !important;
    }

    /* Sembunyikan elemen bawaan Streamlit yang tidak diperlukan */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }

    /* ------------------------------------------------------------------ */
    /* HERO HEADER                                                          */
    /* ------------------------------------------------------------------ */
    .hero-container {
        background    : linear-gradient(135deg, #EDE9FE 0%, #F3E8FF 50%, #FAFAEF 100%);
        border-radius : var(--radius-xl);
        padding       : 48px 40px 40px;
        text-align    : center;
        margin-bottom : 32px;
        border        : 1px solid rgba(124,58,237,0.12);
        animation     : fadeIn 0.7s ease-out both;
        box-shadow    : var(--shadow-md);
        position      : relative;
        overflow      : hidden;
    }

    .hero-container::before {
        content       : '';
        position      : absolute;
        top           : -60px; left: -60px;
        width         : 200px; height: 200px;
        background    : radial-gradient(circle, rgba(124,58,237,0.08) 0%, transparent 70%);
        border-radius : 50%;
    }

    .hero-container::after {
        content       : '';
        position      : absolute;
        bottom        : -40px; right: -40px;
        width         : 160px; height: 160px;
        background    : radial-gradient(circle, rgba(16,185,129,0.06) 0%, transparent 70%);
        border-radius : 50%;
    }

    .hero-title {
        font-size  : clamp(2rem, 5vw, 3.2rem);
        font-weight: 800;
        background : linear-gradient(135deg, var(--orchid-primary) 0%, var(--orchid-soft) 50%, #A855F7 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip         : text;
        margin-bottom: 8px;
        line-height  : 1.2;
        position     : relative; z-index: 1;
    }

    .hero-subtitle {
        font-size    : 1.1rem;
        color        : var(--slate-600) !important;
        font-weight  : 500;
        margin-bottom: 20px;
        position     : relative; z-index: 1;
    }

    .badge-container {
        display        : flex;
        justify-content: center;
        gap            : 10px;
        flex-wrap      : wrap;
        position       : relative; z-index: 1;
    }

    .badge {
        display      : inline-flex;
        align-items  : center;
        gap          : 6px;
        padding      : 6px 14px;
        border-radius: 999px;
        font-size    : 0.78rem;
        font-weight  : 600;
        letter-spacing: 0.01em;
    }

    .badge-violet {
        background: rgba(124,58,237,0.12);
        color     : var(--orchid-primary);
        border    : 1px solid rgba(124,58,237,0.25);
    }

    .badge-emerald {
        background: rgba(16,185,129,0.12);
        color     : var(--emerald);
        border    : 1px solid rgba(16,185,129,0.25);
    }

    .badge-slate {
        background: rgba(71,85,105,0.08);
        color     : var(--slate-600);
        border    : 1px solid rgba(71,85,105,0.15);
    }

    /* ------------------------------------------------------------------ */
    /* UPLOAD ZONE                                                          */
    /* ------------------------------------------------------------------ */
    /* Styling untuk Streamlit file_uploader */
    [data-testid="stFileUploaderDropzone"] {
        border        : 2.5px dashed var(--orchid-primary) !important;
        border-radius : var(--radius-lg) !important;
        background    : linear-gradient(135deg, #FAFAEF 0%, var(--orchid-mist) 100%) !important;
        padding       : 32px !important;
        transition    : all 0.3s ease !important;
        cursor        : pointer !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        animation    : glowBorder 1.5s ease-in-out infinite !important;
        background   : linear-gradient(135deg, #F5F0FF 0%, #EDE9FE 100%) !important;
        transform    : translateY(-2px) !important;
    }

    [data-testid="stFileUploaderDropzoneInstructions"] {
        color      : var(--orchid-primary) !important;
        font-weight: 500 !important;
    }

    /* ------------------------------------------------------------------ */
    /* LOADING STATE                                                        */
    /* ------------------------------------------------------------------ */
    .loading-container {
        display        : flex;
        flex-direction : column;
        align-items    : center;
        justify-content: center;
        padding        : 48px;
        gap            : 20px;
        animation      : fadeIn 0.4s ease-out both;
    }

    .spinner {
        width          : 52px;
        height         : 52px;
        border         : 4px solid var(--orchid-mist);
        border-top     : 4px solid var(--orchid-primary);
        border-radius  : 50%;
        animation      : spinnerRotate 0.8s linear infinite;
    }

    .loading-text {
        font-size  : 1rem;
        font-weight: 600;
        color      : var(--orchid-primary) !important;
    }

    .loading-bar-track {
        width         : 280px;
        height        : 4px;
        background    : var(--orchid-mist);
        border-radius : 999px;
        overflow      : hidden;
    }

    .loading-bar-fill {
        height    : 100%;
        width     : 60%;
        background: linear-gradient(90deg,
            var(--orchid-primary)  0%,
            var(--orchid-soft)    50%,
            var(--orchid-primary) 100%
        );
        background-size: 200% 100%;
        border-radius  : 999px;
        animation      : shimmer 1.5s ease-in-out infinite;
    }

    /* ------------------------------------------------------------------ */
    /* RESULT CARD — TOP-1 (Glassmorphism)                                 */
    /* ------------------------------------------------------------------ */
    .result-card-top1 {
        background    : rgba(255,255,255,0.80);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border        : 1px solid rgba(124,58,237,0.20);
        border-radius : var(--radius-xl);
        padding       : 36px 40px;
        margin-bottom : 24px;
        box-shadow    : var(--shadow-lg);
        animation     : slideUp 0.6s ease-out both;
        text-align    : center;
        position      : relative;
        overflow      : hidden;
    }

    .result-card-top1::before {
        content      : '';
        position     : absolute;
        top: 0; left: 0; right: 0;
        height       : 4px;
        background   : linear-gradient(90deg, var(--orchid-primary), var(--orchid-soft), #A855F7);
    }

    .species-badge {
        display      : inline-block;
        padding      : 10px 28px;
        border-radius: 999px;
        background   : linear-gradient(135deg, var(--orchid-primary), var(--orchid-soft));
        color        : white !important;
        font-size    : clamp(1rem, 3vw, 1.35rem);
        font-weight  : 700;
        margin-bottom: 20px;
        letter-spacing: 0.01em;
        box-shadow   : 0 4px 16px rgba(124,58,237,0.35);
    }

    .confidence-score {
        font-size  : clamp(2.5rem, 7vw, 4rem);
        font-weight: 800;
        background : linear-gradient(135deg, var(--orchid-primary), var(--emerald));
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip         : text;
        line-height : 1;
        margin-bottom: 8px;
    }

    .confidence-label {
        font-size  : 0.85rem;
        font-weight: 500;
        color      : var(--slate-600) !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .check-icon {
        font-size    : 2rem;
        margin-bottom: 16px;
        display      : block;
    }

    /* ------------------------------------------------------------------ */
    /* RESULT CARD — TOP-5 BAR CHART                                       */
    /* ------------------------------------------------------------------ */
    .top5-card {
        background   : var(--white);
        border       : 1px solid rgba(124,58,237,0.12);
        border-radius: var(--radius-lg);
        padding      : 28px 32px;
        box-shadow   : var(--shadow-md);
        animation    : slideUp 0.7s ease-out 0.15s both;
    }

    .top5-title {
        font-size    : 0.95rem;
        font-weight  : 700;
        color        : var(--orchid-primary) !important;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 20px;
    }

    .bar-row {
        display      : flex;
        align-items  : center;
        gap          : 12px;
        margin-bottom: 14px;
        padding      : 10px 14px;
        border-radius: 10px;
        transition   : background var(--transition-fast);
    }

    .bar-row:hover {
        background: var(--orchid-mist);
    }

    .bar-label {
        font-size    : 0.82rem;
        font-weight  : 600;
        color        : var(--charcoal) !important;
        min-width    : 140px;
        max-width    : 140px;
        overflow     : hidden;
        text-overflow: ellipsis;
        white-space  : nowrap;
    }

    .bar-track {
        flex         : 1;
        height       : 10px;
        background   : #EDE9FE;
        border-radius: 999px;
        overflow     : hidden;
    }

    .bar-fill {
        height        : 100%;
        border-radius : 999px;
        background    : linear-gradient(90deg, var(--orchid-primary), var(--orchid-soft));
        transform-origin: left center;
        animation     : barGrow 0.8s ease-out both;
    }

    .bar-fill-rank2 { background: linear-gradient(90deg, #7C3AED, #A855F7); }
    .bar-fill-rank3 { background: linear-gradient(90deg, #8B5CF6, #C084FC); }
    .bar-fill-rank4 { background: linear-gradient(90deg, #A78BFA, #DDD6FE); }
    .bar-fill-rank5 { background: linear-gradient(90deg, #C4B5FD, #EDE9FE); animation-delay: 0.1s; }

    .bar-pct {
        font-size  : 0.82rem;
        font-weight: 700;
        color      : var(--orchid-primary) !important;
        min-width  : 50px;
        text-align : right;
    }

    .rank-badge {
        display        : inline-flex;
        align-items    : center;
        justify-content: center;
        width          : 24px;
        height         : 24px;
        border-radius  : 50%;
        font-size      : 0.72rem;
        font-weight    : 700;
        background     : var(--orchid-mist);
        color          : var(--orchid-primary) !important;
        flex-shrink    : 0;
    }

    /* ------------------------------------------------------------------ */
    /* CARD "TIDAK DIKENALI"                                                */
    /* ------------------------------------------------------------------ */
    .not-recognized-card {
        background   : linear-gradient(135deg, #FEF2F2, #FFF5F5);
        border       : 2px dashed var(--danger);
        border-radius: var(--radius-xl);
        padding      : 44px 40px;
        text-align   : center;
        box-shadow   : 0 4px 24px rgba(239,68,68,0.10);
        animation    : shake 0.6s ease-out both;
    }

    .not-recognized-icon {
        font-size    : 3rem;
        margin-bottom: 16px;
        display      : block;
        animation    : fadeIn 0.5s ease-out 0.5s both;
    }

    .not-recognized-title {
        font-size    : 1.4rem;
        font-weight  : 800;
        color        : var(--danger) !important;
        margin-bottom: 12px;
    }

    .not-recognized-msg {
        font-size    : 0.95rem;
        color        : #7F1D1D !important;
        line-height  : 1.65;
        max-width    : 520px;
        margin       : 0 auto 28px;
    }

    .btn-retry {
        display      : inline-block;
        padding      : 12px 32px;
        background   : var(--danger);
        color        : white !important;
        border-radius: 999px;
        font-weight  : 700;
        font-size    : 0.9rem;
        cursor       : pointer;
        border       : none;
        transition   : all var(--transition-fast);
        text-decoration: none;
    }

    .btn-retry:hover {
        background  : #DC2626;
        transform   : translateY(-2px);
        box-shadow  : 0 4px 16px rgba(239,68,68,0.35);
    }

    /* ------------------------------------------------------------------ */
    /* PREVIEW GAMBAR                                                       */
    /* ------------------------------------------------------------------ */
    .image-preview-container {
        display      : flex;
        justify-content: center;
        margin       : 24px 0;
        animation    : fadeIn 0.5s ease-out both;
    }

    .image-preview-container img {
        border-radius: var(--radius-lg) !important;
        box-shadow   : 0 8px 32px rgba(0,0,0,0.12) !important;
        max-height   : 360px;
        width        : auto;
        border       : 2px solid rgba(124,58,237,0.15);
    }

    /* ------------------------------------------------------------------ */
    /* SIDEBAR                                                              */
    /* ------------------------------------------------------------------ */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E1B4B 0%, #2D1B69 50%, #1E1B4B 100%) !important;
    }

    [data-testid="stSidebar"] * {
        color: #E2E8F0 !important;
    }

    .sidebar-logo {
        text-align : center;
        font-size  : 3rem;
        margin     : 24px 0 8px;
        animation  : fadeIn 0.6s ease-out both;
    }

    .sidebar-title {
        text-align  : center;
        font-size   : 1.1rem;
        font-weight : 700;
        color       : #FFFFFF !important;
        margin-bottom: 4px;
    }

    .sidebar-subtitle {
        text-align  : center;
        font-size   : 0.78rem;
        color       : #A5B4FC !important;
        margin-bottom: 24px;
    }

    .sidebar-divider {
        border    : none;
        border-top: 1px solid rgba(255,255,255,0.10);
        margin    : 16px 0;
    }

    .sidebar-section-title {
        font-size    : 0.70rem;
        font-weight  : 700;
        text-transform: uppercase;
        letter-spacing: 0.10em;
        color        : #818CF8 !important;
        margin-bottom: 10px;
    }

    .metric-pill {
        display      : flex;
        justify-content: space-between;
        align-items  : center;
        background   : rgba(255,255,255,0.07);
        border-radius: 8px;
        padding      : 10px 14px;
        margin-bottom: 8px;
        border       : 1px solid rgba(255,255,255,0.08);
    }

    .metric-pill-label {
        font-size  : 0.78rem;
        color      : #94A3B8 !important;
    }

    .metric-pill-value {
        font-size  : 0.82rem;
        font-weight: 700;
        color      : #A5B4FC !important;
    }

    .metric-pill-value.accent {
        color: #34D399 !important;
    }

    .sidebar-link {
        display      : flex;
        align-items  : center;
        gap          : 10px;
        padding      : 10px 14px;
        border-radius: 8px;
        background   : rgba(255,255,255,0.05);
        margin-bottom: 8px;
        text-decoration: none !important;
        transition   : background 0.2s;
        border       : 1px solid rgba(255,255,255,0.06);
        font-size    : 0.84rem;
        font-weight  : 500;
        color        : #C7D2FE !important;
    }

    .sidebar-link:hover {
        background: rgba(124,58,237,0.25);
        color     : #FFFFFF !important;
    }

    .guide-step {
        display      : flex;
        align-items  : flex-start;
        gap          : 10px;
        margin-bottom: 10px;
        font-size    : 0.82rem;
        color        : #CBD5E1 !important;
        line-height  : 1.5;
    }

    .guide-step-num {
        display        : flex;
        align-items    : center;
        justify-content: center;
        min-width      : 22px;
        height         : 22px;
        background     : var(--orchid-primary);
        border-radius  : 50%;
        font-size      : 0.70rem;
        font-weight    : 700;
        color          : white !important;
        flex-shrink    : 0;
    }

    /* ------------------------------------------------------------------ */
    /* FOOTER                                                               */
    /* ------------------------------------------------------------------ */
    .footer {
        margin-top  : 48px;
        padding     : 28px 0 16px;
        border-top  : 1px solid var(--slate-300);
        text-align  : center;
        animation   : fadeIn 1s ease-out both;
    }

    .footer-links {
        display        : flex;
        justify-content: center;
        gap            : 20px;
        margin-bottom  : 12px;
        flex-wrap      : wrap;
    }

    .footer-link {
        font-size      : 0.82rem;
        font-weight    : 500;
        color          : var(--orchid-primary) !important;
        text-decoration: none;
    }

    .footer-link:hover {
        text-decoration: underline;
    }

    .footer-copy {
        font-size: 0.78rem;
        color    : var(--slate-600) !important;
    }

    .footer-disclaimer {
        font-size  : 0.72rem;
        color      : #94A3B8 !important;
        margin-top : 6px;
        font-style : italic;
    }

    /* ------------------------------------------------------------------ */
    /* UTILITAS                                                             */
    /* ------------------------------------------------------------------ */
    .error-card {
        background   : linear-gradient(135deg, #FEF3C7, #FFFBEB);
        border       : 1px solid #F59E0B;
        border-radius: var(--radius-lg);
        padding      : 20px 24px;
        animation    : fadeIn 0.4s ease-out both;
    }

    /* Responsif: kompres padding di layar kecil */
    @media (max-width: 768px) {
        .hero-container   { padding: 32px 20px; }
        .result-card-top1 { padding: 24px 20px; }
        .top5-card        { padding: 20px 16px; }
        .bar-label        { min-width: 100px; max-width: 100px; }
    }
    </style>
    """, unsafe_allow_html=True)


# =======================================================================
# SECTION C — LOAD MODEL (Cached)
# =======================================================================

@st.cache_resource(show_spinner=False)
def load_model():
    """
    Load model dari Hugging Face Hub sekali dan cache ke session.
    
    Menggunakan @st.cache_resource agar model tidak di-reload
    setiap kali pengguna berinteraksi dengan UI.
    
    Returns:
        tuple: (model, device) atau (None, None) jika gagal
    """
    try:
        # -- Deteksi device otomatis --
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = load_model_from_hub(device)
        return model, device
    except Exception as exc:
        # Kembalikan error agar bisa ditangani di UI
        return None, str(exc)


# =======================================================================
# SECTION D — KOMPONEN UI
# =======================================================================

def render_hero():
    """Merender bagian hero header dengan judul, subtitle, dan badge."""
    st.markdown("""
    <div class="hero-container">
        <div class="hero-title">🌸 Orchid52 Classifier</div>
        <div class="hero-subtitle">Powered by DINOv2 ViT-B/14 &nbsp;·&nbsp; 52 Species</div>
        <div class="badge-container">
            <span class="badge badge-violet">🤖 DINOv2 ViT-B/14</span>
            <span class="badge badge-slate">📐 518 × 518 px</span>
            <span class="badge badge-emerald">✨ 98.24% Test Acc</span>
            <span class="badge badge-violet">🌿 52 Spesies Anggrek</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Merender sidebar dengan info proyek, arsitektur, dan panduan."""
    with st.sidebar:
        # -- Logo & Judul --
        st.markdown('<div class="sidebar-logo">🌸</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-title">Orchid52 Classifier</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-subtitle">DINOv2 ViT-B/14 · Deep Learning</div>', unsafe_allow_html=True)
        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        # -- Arsitektur Model --
        st.markdown('<div class="sidebar-section-title">🏗️ Arsitektur Model</div>', unsafe_allow_html=True)
        metrics = [
            ("Backbone",   "DINOv2 ViT-B/14"),
            ("Resolusi",   "518 × 518 px"),
            ("Embedding",  "768 dim"),
            ("Kelas",      "52 Spesies"),
            ("Dropout",    "0.2"),
        ]
        for label, value in metrics:
            st.markdown(f"""
            <div class="metric-pill">
                <span class="metric-pill-label">{label}</span>
                <span class="metric-pill-value">{value}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        # -- Metrik Performa --
        st.markdown('<div class="sidebar-section-title">📊 Performa Model</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="metric-pill">
            <span class="metric-pill-label">Test Accuracy</span>
            <span class="metric-pill-value accent">98.24%</span>
        </div>
        <div class="metric-pill">
            <span class="metric-pill-label">Threshold</span>
            <span class="metric-pill-value">≥ 50% conf.</span>
        </div>
        <div class="metric-pill">
            <span class="metric-pill-label">Top-K Output</span>
            <span class="metric-pill-value">Top-5</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        # -- Panduan Penggunaan --
        st.markdown('<div class="sidebar-section-title">📖 Panduan Penggunaan</div>', unsafe_allow_html=True)
        steps = [
            "Upload foto anggrek (JPG/PNG/WEBP)",
            "Tunggu proses analisis selesai",
            "Lihat prediksi Top-1 dan Top-5",
            "Jika tidak dikenali, coba foto yang lebih jelas",
        ]
        for i, step in enumerate(steps, 1):
            st.markdown(f"""
            <div class="guide-step">
                <div class="guide-step-num">{i}</div>
                <span>{step}</span>
            </div>""", unsafe_allow_html=True)

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        # -- Link Eksternal --
        st.markdown('<div class="sidebar-section-title">🔗 Tautan</div>', unsafe_allow_html=True)
        st.markdown("""
        <a href="https://github.com/alvindeo/orchid-classification-dinov2"
           target="_blank" class="sidebar-link">
            🐱 GitHub Repository
        </a>
        <a href="https://huggingface.co/AlvinDeo/orchid52-dinov2"
           target="_blank" class="sidebar-link">
            🤗 Hugging Face Model
        </a>
        """, unsafe_allow_html=True)

        st.markdown('<hr class="sidebar-divider">', unsafe_allow_html=True)

        # -- Info Versi --
        st.markdown("""
        <div style="font-size:0.72rem; color:#64748B; text-align:center; line-height:1.6;">
            <strong style="color:#A5B4FC">v1.0.0</strong>&nbsp;·&nbsp;
            DINOv2 ViT-B/14<br>
            🌱 AlvinDeo &nbsp;·&nbsp; Orchid52 Project
        </div>
        """, unsafe_allow_html=True)


def render_loading():
    """Merender animasi loading saat inferensi berjalan."""
    st.markdown("""
    <div class="loading-container">
        <div class="spinner"></div>
        <div class="loading-text">🔍 Menganalisis gambar...</div>
        <div class="loading-bar-track">
            <div class="loading-bar-fill"></div>
        </div>
        <div style="font-size:0.78rem; color:#94A3B8;">
            Memproses melalui DINOv2 ViT-B/14 · Mohon tunggu
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_top1_card(species_name: str, confidence: float):
    """
    Merender kartu Top-1 bergaya glassmorphism.
    
    Args:
        species_name (str): Nama spesies prediksi utama
        confidence   (float): Confidence score (0–1)
    """
    pct = confidence * 100
    st.markdown(f"""
    <div class="result-card-top1">
        <span class="check-icon">✅</span>
        <div class="species-badge">{species_name}</div>
        <div class="confidence-score">{pct:.1f}%</div>
        <div class="confidence-label">Confidence Score</div>
    </div>
    """, unsafe_allow_html=True)


def render_top5_card(top5: list):
    """
    Merender kartu Top-5 dengan horizontal bar chart beranimasi.
    
    Args:
        top5 (list): List of dict [{name, conf}, ...] 5 prediksi teratas
    """
    # -- Kelas CSS untuk tiap rank (gradasi berbeda) --
    bar_classes = [
        "bar-fill",
        "bar-fill bar-fill-rank2",
        "bar-fill bar-fill-rank3",
        "bar-fill bar-fill-rank4",
        "bar-fill bar-fill-rank5",
    ]

    # -- Bangun baris bar untuk tiap prediksi --
    rows_html = ""
    for i, item in enumerate(top5):
        name  = item["name"]
        conf  = item["conf"]
        pct   = conf * 100
        width = max(2, pct)                   # Minimal 2% agar bar terlihat
        anim_delay = f"{i * 0.08:.2f}s"      # Stagger animasi antar baris
        bar_cls    = bar_classes[i] if i < len(bar_classes) else "bar-fill"

        rows_html += f"""
        <div class="bar-row">
            <div class="rank-badge">#{i+1}</div>
            <div class="bar-label" title="{name}">{name}</div>
            <div class="bar-track">
                <div class="{bar_cls}"
                     style="width:{width}%; animation-delay:{anim_delay};">
                </div>
            </div>
            <div class="bar-pct">{pct:.1f}%</div>
        </div>"""

    st.markdown(f"""
    <div class="top5-card">
        <div class="top5-title">📊 Top-5 Prediksi</div>
        {rows_html}
    </div>
    """, unsafe_allow_html=True)


def render_not_recognized():
    """
    Merender kartu 'Tidak Dikenali' dengan animasi shake.
    Kartu ini ditampilkan jika confidence < CONFIDENCE_THRESHOLD.
    """
    st.markdown("""
    <div class="not-recognized-card">
        <span class="not-recognized-icon">🚫</span>
        <div class="not-recognized-title">Tidak Terdeteksi</div>
        <div class="not-recognized-msg">
            Gambar ini tidak terdeteksi sebagai anggrek dari dataset Orchid-52.
            Pastikan gambar berupa foto anggrek yang jelas dan termasuk
            dalam 52 spesies yang didukung.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # -- Tombol reset menggunakan Streamlit native (lebih reliable) --
    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_b:
        if st.button("🔄 Coba Gambar Lain", use_container_width=True, type="secondary"):
            # Reset seluruh state unggahan
            if "uploaded_file" in st.session_state:
                del st.session_state["uploaded_file"]
            st.rerun()


def render_result(result: dict):
    """
    Dispatcher render berdasarkan hasil inferensi.
    
    Args:
        result (dict): Output dari run_inference():
                       {recognized, top1_name, top1_conf, top5, all_probs}
    """
    if result["recognized"]:
        # -- Tampilkan Top-1 dan Top-5 --
        render_top1_card(result["top1_name"], result["top1_conf"])
        render_top5_card(result["top5"])
    else:
        # -- Tampilkan pesan tidak dikenali --
        render_not_recognized()


def render_image_preview(image: Image.Image):
    """
    Menampilkan preview gambar yang diupload secara terpusat dan rapi.
    
    Args:
        image (Image.Image): Gambar PIL yang akan dipreview
    """
    # Gunakan kolom untuk memusatkan gambar
    col1, col2, col3 = st.columns([1, 3, 1])
    with col2:
        st.image(image, use_container_width=True, caption="📷 Gambar yang diupload")


def render_footer():
    """Merender footer dengan link GitHub, HuggingFace, dan disclaimer."""
    st.markdown("""
    <div class="footer">
        <div class="footer-links">
            <a class="footer-link"
               href="https://github.com/alvindeo/orchid-classification-dinov2"
               target="_blank">🐱 GitHub</a>
            <a class="footer-link"
               href="https://huggingface.co/AlvinDeo/orchid52-dinov2"
               target="_blank">🤗 Hugging Face</a>
            <a class="footer-link"
               href="https://github.com/alvindeo/orchid-classification-dinov2/issues"
               target="_blank">🐞 Laporkan Bug</a>
        </div>
        <div class="footer-copy">
            © 2024 AlvinDeo · Orchid52 Classification Project ·
            Dibangun dengan ❤️ menggunakan DINOv2 & Streamlit
        </div>
        <div class="footer-disclaimer">
            ⚠️ Alat ini hanya untuk tujuan demonstrasi dan penelitian.
            Klasifikasi botani yang akurat memerlukan konfirmasi dari ahli taksonomi.
            Model ini terbatas pada 52 spesies anggrek dari dataset Orchid-52.
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_model_error(error_msg: str):
    """
    Merender pesan error jika model gagal di-load.
    
    Args:
        error_msg (str): Pesan error dari exception
    """
    st.markdown(f"""
    <div class="error-card">
        <strong>⚠️ Gagal Memuat Model</strong><br>
        <span style="font-size:0.85rem; color:#92400E;">
            Terjadi kesalahan saat memuat model dari Hugging Face Hub.
            Pastikan koneksi internet aktif dan repositori tersedia.<br><br>
            <code>{error_msg}</code>
        </span>
    </div>
    """, unsafe_allow_html=True)

    # -- Tombol Retry --
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔄 Coba Muat Ulang", use_container_width=True, type="primary"):
            # Hapus cache agar model di-load ulang
            st.cache_resource.clear()
            st.rerun()


def render_model_loading_indicator():
    """Merender indikator saat model sedang pertama kali di-download."""
    with st.status("⏳ Memuat model dari Hugging Face Hub...", expanded=True) as status:
        st.write("📥 Men-download checkpoint `best_val_accuracy.pt`...")
        st.write("🔧 Membangun arsitektur DINOv2 ViT-B/14...")
        st.write("🔗 Memuat state dict ke device...")
        status.update(label="✅ Model siap digunakan!", state="complete", expanded=False)


# =======================================================================
# SECTION E — FUNGSI PREPROCESS GAMBAR
# =======================================================================

def preprocess_uploaded_file(uploaded_file) -> Image.Image | None:
    """
    Memvalidasi dan mengkonversi file yang diupload menjadi PIL Image.
    
    Args:
        uploaded_file: File dari st.file_uploader
        
    Returns:
        Image.Image (RGB) jika berhasil, None jika gagal
        
    Raises:
        Pesan error ditampilkan langsung via st.error()
    """
    try:
        # Baca bytes dari file yang diupload
        image_bytes = uploaded_file.read()

        # Buka sebagai PIL Image
        image = Image.open(io.BytesIO(image_bytes))

        # Konversi ke RGB (handle RGBA, grayscale, palette, dsb.)
        image = image.convert("RGB")

        return image

    except Exception as exc:
        st.error(
            f"❌ **Gagal membaca gambar.** File mungkin corrupt atau bukan format gambar yang valid.\n\n"
            f"Format yang didukung: JPG, JPEG, PNG, WEBP, BMP, TIFF\n\n"
            f"Detail: `{exc}`"
        )
        return None


# =======================================================================
# SECTION F — MAIN APP
# =======================================================================

def main():
    """
    Fungsi utama aplikasi Orchid52 Classifier.
    
    Alur:
    1. Inject CSS global & animasi
    2. Render sidebar
    3. Render hero header
    4. Load model (cached)
    5. Tampilkan file uploader
    6. Jika ada gambar → preprocess → inferensi → render hasil
    7. Render footer
    """
    # -- (1) Inject CSS & animasi global --
    inject_global_css()

    # -- (2) Render sidebar --
    render_sidebar()

    # -- (3) Hero header --
    render_hero()

    # ----------------------------------------------------------------
    # (4) Load model dengan indikator
    # ----------------------------------------------------------------
    model_placeholder = st.empty()

    # Coba load model (cached setelah pertama kali)
    model, device_or_error = load_model()

    # Jika load berhasil (device adalah torch.device, bukan string error)
    if model is None:
        # -- Tampilkan error load model --
        render_model_error(str(device_or_error))
        render_footer()
        return

    # Simpan device dengan nama jelas
    device = device_or_error

    # -- Indikator device yang digunakan --
    device_name = "🚀 GPU (CUDA)" if device.type == "cuda" else "💻 CPU"
    st.markdown(
        f'<p style="text-align:center; font-size:0.78rem; color:#64748B; margin-bottom:8px;">'
        f'Model aktif · {device_name} · DINOv2 ViT-B/14</p>',
        unsafe_allow_html=True,
    )

    # ----------------------------------------------------------------
    # (5) Area Upload Gambar
    # ----------------------------------------------------------------
    st.markdown(
        '<p style="font-size:0.9rem; font-weight:600; color:#7C3AED; '
        'margin-bottom:8px; text-align:center;">🌺 Upload Foto Anggrek</p>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        label      ="Drop gambar anggrek di sini atau klik untuk memilih",
        type       =["jpg", "jpeg", "png", "webp", "bmp", "tiff"],
        help       ="Format yang didukung: JPG, PNG, WEBP, BMP, TIFF · Maks 200MB",
        label_visibility="collapsed",
    )

    # ----------------------------------------------------------------
    # (6) Proses gambar jika ada yang diupload
    # ----------------------------------------------------------------
    if uploaded_file is not None:
        # -- Validasi & konversi gambar --
        image = preprocess_uploaded_file(uploaded_file)

        if image is not None:
            # -- Tampilkan preview gambar --
            render_image_preview(image)

            st.markdown("<br>", unsafe_allow_html=True)

            # -- Tombol analisis --
            col1, col2, col3 = st.columns([1, 2, 1])
            with col2:
                run_btn = st.button(
                    "🔍 Analisis Gambar",
                    use_container_width=True,
                    type="primary",
                )

            if run_btn:
                # -- Tampilkan loading state --
                with st.empty():
                    render_loading()

                    # -- Jalankan inferensi --
                    try:
                        result = run_inference(
                            model       =model,
                            image       =image,
                            device      =device,
                            class_names =CLASS_NAMES,
                            top_k       =TOP_K,
                            threshold   =CONFIDENCE_THRESHOLD,
                        )
                    except Exception as exc:
                        st.error(
                            f"❌ **Gagal menjalankan inferensi.**\n\n"
                            f"Terjadi kesalahan saat memproses gambar:\n"
                            f"`{exc}`\n\n"
                            f"Coba upload ulang gambar yang berbeda."
                        )
                        render_footer()
                        return

                # -- Render hasil prediksi --
                st.markdown("---")
                st.markdown(
                    '<p style="font-size:0.9rem; font-weight:700; color:#7C3AED; '
                    'margin-bottom:16px; text-align:center;">🎯 Hasil Klasifikasi</p>',
                    unsafe_allow_html=True,
                )
                render_result(result)

    else:
        # -- Instruksi awal jika belum ada gambar --
        st.markdown("""
        <div style="
            text-align:center; padding:32px; color:#94A3B8;
            font-size:0.88rem; line-height:1.7;
            animation: fadeIn 0.6s ease-out both;
        ">
            <div style="font-size:2rem; margin-bottom:12px;">🌺</div>
            Upload foto anggrek untuk memulai klasifikasi.<br>
            Model mendukung <strong style="color:#7C3AED">52 spesies anggrek</strong>
            dengan akurasi <strong style="color:#10B981">98.24%</strong>.
        </div>
        """, unsafe_allow_html=True)

    # ----------------------------------------------------------------
    # (7) Footer
    # ----------------------------------------------------------------
    render_footer()


# =======================================================================
# ENTRY POINT
# =======================================================================

if __name__ == "__main__":
    main()
