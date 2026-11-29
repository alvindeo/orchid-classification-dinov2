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

# ── Konfigurasi halaman ────────────────────────────────────────────────
st.set_page_config(
    page_title="Orchid52 Classifier",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Class names ────────────────────────────────────────────────────────
# Ganti dengan hasil: sorted(os.listdir("path/dataset/train/"))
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
]

CONFIDENCE_THRESHOLD = 0.50
TOP_K = 5


# ── CSS ────────────────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

    :root {
        --green-600 : #16a34a;
        --green-500 : #22c55e;
        --green-100 : #dcfce7;
        --green-50  : #f0fdf4;
        --slate-900 : #0f172a;
        --slate-700 : #334155;
        --slate-500 : #64748b;
        --slate-300 : #cbd5e1;
        --slate-100 : #f1f5f9;
        --slate-50  : #f8fafc;
        --white     : #ffffff;
        --red-500   : #ef4444;
        --red-50    : #fef2f2;
        --radius    : 10px;
        --shadow    : 0 1px 4px rgba(0,0,0,0.07), 0 2px 12px rgba(0,0,0,0.04);
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, sans-serif !important;
    }

    .stApp { background: var(--white) !important; }

    #MainMenu, footer, header { visibility: hidden; }

    /* ── Animasi subtle ── */
    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(8px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes barGrow {
        from { width: 0%; }
        to   { width: var(--bar-width); }
    }

    @keyframes spinnerRotate {
        to { transform: rotate(360deg); }
    }

    /* ── Header ── */
    .app-header {
        padding: 40px 0 32px;
        border-bottom: 1px solid var(--slate-100);
        margin-bottom: 36px;
        animation: fadeIn 0.5s ease-out;
    }

    .app-title {
        font-size: 1.75rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.02em;
        margin-bottom: 4px;
    }

    .app-desc {
        font-size: 0.9rem;
        color: var(--slate-500) !important;
        font-weight: 400;
    }

    .meta-row {
        display: flex;
        gap: 20px;
        margin-top: 16px;
        flex-wrap: wrap;
    }

    .meta-item {
        font-size: 0.78rem;
        color: var(--slate-500) !important;
        display: flex;
        align-items: center;
        gap: 5px;
    }

    .meta-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--green-500);
        display: inline-block;
    }

    /* ── Upload area ── */
    .upload-label {
        font-size: 0.82rem;
        font-weight: 500;
        color: var(--slate-700) !important;
        margin-bottom: 8px;
        display: block;
    }

    [data-testid="stFileUploaderDropzone"] {
        border: 1.5px dashed var(--slate-300) !important;
        border-radius: var(--radius) !important;
        background: var(--slate-50) !important;
        padding: 40px 20px !important;
        transition: border-color 0.2s, background 0.2s !important;
    }

    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--green-500) !important;
        background: var(--green-50) !important;
    }

    /* ── Spinner loading ── */
    .loading-wrap {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 20px 0;
        animation: fadeIn 0.3s ease-out;
    }

    .spinner {
        width: 20px;
        height: 20px;
        border: 2px solid var(--slate-200);
        border-top-color: var(--green-600);
        border-radius: 50%;
        animation: spinnerRotate 0.7s linear infinite;
        flex-shrink: 0;
    }

    .loading-text {
        font-size: 0.88rem;
        color: var(--slate-700) !important;
        font-weight: 500;
    }

    /* ── Divider ── */
    .section-divider {
        border: none;
        border-top: 1px solid var(--slate-100);
        margin: 32px 0;
    }

    .section-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--slate-500) !important;
        margin-bottom: 20px;
    }

    /* ── Top-1 result ── */
    .result-top1 {
        border: 1px solid var(--slate-100);
        border-radius: var(--radius);
        padding: 28px 32px;
        margin-bottom: 20px;
        background: var(--white);
        box-shadow: var(--shadow);
        animation: fadeIn 0.5s ease-out;
        display: flex;
        align-items: center;
        gap: 24px;
    }

    .result-icon {
        width: 48px;
        height: 48px;
        border-radius: 50%;
        background: var(--green-100);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.3rem;
        flex-shrink: 0;
    }

    .result-info {}

    .result-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--slate-500) !important;
        margin-bottom: 4px;
    }

    .result-species {
        font-size: 1.3rem;
        font-weight: 600;
        color: var(--slate-900) !important;
        letter-spacing: -0.01em;
        margin-bottom: 2px;
    }

    .result-confidence {
        font-size: 0.85rem;
        color: var(--green-600) !important;
        font-weight: 500;
    }

    /* ── Top-5 card ── */
    .top5-wrap {
        border: 1px solid var(--slate-100);
        border-radius: var(--radius);
        padding: 24px 28px;
        background: var(--white);
        box-shadow: var(--shadow);
        animation: fadeIn 0.5s ease-out 0.1s both;
    }

    .bar-row {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 8px 0;
        border-bottom: 1px solid var(--slate-50);
    }

    .bar-row:last-child {
        border-bottom: none;
    }

    .bar-rank {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--slate-400) !important;
        min-width: 20px;
        text-align: right;
    }

    .bar-name {
        font-size: 0.82rem;
        color: var(--slate-700) !important;
        min-width: 130px;
        max-width: 130px;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        font-weight: 500;
    }

    .bar-track {
        flex: 1;
        height: 6px;
        background: var(--slate-100);
        border-radius: 999px;
        overflow: hidden;
    }

    .bar-fill {
        height: 100%;
        background: var(--green-500);
        border-radius: 999px;
        transition: width 0.6s ease-out;
    }

    .bar-fill.rank1 { background: var(--green-600); }
    .bar-fill.rank2 { background: var(--green-500); }
    .bar-fill.rank3 { background: #4ade80; }
    .bar-fill.rank4 { background: #86efac; }
    .bar-fill.rank5 { background: #bbf7d0; }

    .bar-pct {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--slate-600) !important;
        min-width: 42px;
        text-align: right;
    }

    /* ── Not recognized ── */
    .not-recognized {
        border: 1px solid #fecaca;
        border-radius: var(--radius);
        padding: 28px 32px;
        background: var(--red-50);
        animation: fadeIn 0.5s ease-out;
        display: flex;
        align-items: flex-start;
        gap: 20px;
    }

    .not-recognized-icon {
        font-size: 1.5rem;
        flex-shrink: 0;
        margin-top: 2px;
    }

    .not-recognized-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #991b1b !important;
        margin-bottom: 6px;
    }

    .not-recognized-msg {
        font-size: 0.83rem;
        color: #7f1d1d !important;
        line-height: 1.6;
    }

    /* ── Image preview ── */
    .img-wrap {
        border: 1px solid var(--slate-100);
        border-radius: var(--radius);
        overflow: hidden;
        animation: fadeIn 0.4s ease-out;
        background: var(--slate-50);
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: var(--slate-50) !important;
        border-right: 1px solid var(--slate-100) !important;
    }

    [data-testid="stSidebar"] * {
        color: var(--slate-700) !important;
    }

    .sb-brand {
        padding: 8px 0 20px;
        border-bottom: 1px solid var(--slate-200);
        margin-bottom: 24px;
    }

    .sb-brand-name {
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--slate-900) !important;
    }

    .sb-brand-sub {
        font-size: 0.75rem;
        color: var(--slate-500) !important;
        margin-top: 2px;
    }

    .sb-section {
        margin-bottom: 28px;
    }

    .sb-section-title {
        font-size: 0.68rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--slate-400) !important;
        margin-bottom: 12px;
    }

    .sb-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 7px 0;
        border-bottom: 1px solid var(--slate-100);
        font-size: 0.8rem;
    }

    .sb-row:last-child { border-bottom: none; }

    .sb-key { color: var(--slate-500) !important; }

    .sb-val {
        font-weight: 500;
        color: var(--slate-800) !important;
    }

    .sb-val.green { color: var(--green-600) !important; }

    .sb-step {
        display: flex;
        gap: 10px;
        margin-bottom: 10px;
        font-size: 0.8rem;
        color: var(--slate-600) !important;
        line-height: 1.5;
    }

    .sb-step-num {
        min-width: 18px;
        height: 18px;
        border-radius: 50%;
        background: var(--green-100);
        color: var(--green-600) !important;
        font-size: 0.65rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        margin-top: 1px;
    }

    .sb-link {
        display: block;
        font-size: 0.8rem;
        color: var(--slate-600) !important;
        text-decoration: none;
        padding: 6px 0;
        border-bottom: 1px solid var(--slate-100);
        transition: color 0.15s;
    }

    .sb-link:hover { color: var(--green-600) !important; }
    .sb-link:last-child { border-bottom: none; }

    /* ── Footer ── */
    .app-footer {
        margin-top: 48px;
        padding-top: 24px;
        border-top: 1px solid var(--slate-100);
        font-size: 0.75rem;
        color: var(--slate-400) !important;
        text-align: center;
        line-height: 1.8;
    }

    /* ── Error ── */
    .err-card {
        border: 1px solid #fcd34d;
        border-radius: var(--radius);
        padding: 20px 24px;
        background: #fffbeb;
        font-size: 0.85rem;
        color: #92400e !important;
        animation: fadeIn 0.4s ease-out;
    }
    </style>
    """, unsafe_allow_html=True)


# ── Load model ─────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model  = load_model_from_hub(device)
        return model, device
    except Exception as e:
        return None, str(e)


# ── Komponen UI ────────────────────────────────────────────────────────
def render_header():
    st.markdown("""
    <div class="app-header">
        <div class="app-title">Orchid Species Classifier</div>
        <div class="app-desc">
            Identifikasi spesies anggrek dari foto menggunakan
            model deep learning DINOv2 ViT-B/14
        </div>
        <div class="meta-row">
            <span class="meta-item">
                <span class="meta-dot"></span>
                DINOv2 ViT-B/14
            </span>
            <span class="meta-item">
                <span class="meta-dot"></span>
                52 Spesies
            </span>
            <span class="meta-item">
                <span class="meta-dot"></span>
                98.24% Test Accuracy
            </span>
            <span class="meta-item">
                <span class="meta-dot"></span>
                Resolusi 518 × 518
            </span>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div class="sb-brand">
            <div class="sb-brand-name">🌿 Orchid52</div>
            <div class="sb-brand-sub">Classification System</div>
        </div>
        """, unsafe_allow_html=True)

        # -- Model info --
        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Model</div>', unsafe_allow_html=True)
        rows = [
            ("Backbone",    "DINOv2 ViT-B/14"),
            ("Input size",  "518 × 518 px"),
            ("Embedding",   "768 dim"),
            ("Classes",     "52 spesies"),
            ("Dropout",     "0.2"),
        ]
        for k, v in rows:
            st.markdown(f"""
            <div class="sb-row">
                <span class="sb-key">{k}</span>
                <span class="sb-val">{v}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # -- Performa --
        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Performa</div>', unsafe_allow_html=True)
        st.markdown("""
        <div class="sb-row">
            <span class="sb-key">Test Accuracy</span>
            <span class="sb-val green">98.24%</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Min. Confidence</span>
            <span class="sb-val">50%</span>
        </div>
        <div class="sb-row">
            <span class="sb-key">Output</span>
            <span class="sb-val">Top-5</span>
        </div>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # -- Panduan --
        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Cara Penggunaan</div>', unsafe_allow_html=True)
        steps = [
            "Upload foto anggrek (JPG/PNG/WEBP)",
            "Klik tombol Analisis",
            "Lihat hasil prediksi Top-1 dan Top-5",
            "Jika tidak dikenali, coba foto yang lebih jelas",
        ]
        for i, s in enumerate(steps, 1):
            st.markdown(f"""
            <div class="sb-step">
                <div class="sb-step-num">{i}</div>
                <span>{s}</span>
            </div>""", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # -- Link --
        st.markdown('<div class="sb-section">', unsafe_allow_html=True)
        st.markdown('<div class="sb-section-title">Tautan</div>', unsafe_allow_html=True)
        st.markdown("""
        <a class="sb-link" href="https://github.com/alvindeo/orchid-classification-dinov2"
           target="_blank">↗ GitHub Repository</a>
        <a class="sb-link" href="https://huggingface.co/AlvinDeo/orchid52-dinov2"
           target="_blank">↗ Hugging Face Model</a>
        """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)


def render_loading():
    st.markdown("""
    <div class="loading-wrap">
        <div class="spinner"></div>
        <span class="loading-text">Menganalisis gambar...</span>
    </div>
    """, unsafe_allow_html=True)


def render_top1(name: str, conf: float):
    pct = conf * 100
    st.markdown(f"""
    <div class="result-top1">
        <div class="result-icon">🌸</div>
        <div class="result-info">
            <div class="result-label">Prediksi Utama</div>
            <div class="result-species">{name}</div>
            <div class="result-confidence">Confidence {pct:.1f}%</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_top5(top5: list):
    rank_classes = ["rank1", "rank2", "rank3", "rank4", "rank5"]
    rows = ""
    for i, item in enumerate(top5):
        pct     = item["conf"] * 100
        width   = max(2, pct)
        rclass  = rank_classes[i] if i < 5 else "rank5"
        rows += f"""
        <div class="bar-row">
            <span class="bar-rank">#{i+1}</span>
            <span class="bar-name" title="{item['name']}">{item['name']}</span>
            <div class="bar-track">
                <div class="bar-fill {rclass}" style="width:{width}%;"></div>
            </div>
            <span class="bar-pct">{pct:.1f}%</span>
        </div>"""

    st.markdown(f"""
    <div class="top5-wrap">
        <div class="section-label">Top-5 Prediksi</div>
        {rows}
    </div>
    """, unsafe_allow_html=True)


def render_not_recognized():
    st.markdown("""
    <div class="not-recognized">
        <div class="not-recognized-icon">⚠️</div>
        <div>
            <div class="not-recognized-title">Spesies Tidak Teridentifikasi</div>
            <div class="not-recognized-msg">
                Gambar yang diunggah tidak dapat diidentifikasi sebagai salah satu
                dari 52 spesies anggrek dalam dataset Orchid-52 (confidence &lt; 50%).<br><br>
                Pastikan gambar berupa foto anggrek yang jelas, pencahayaan cukup,
                dan spesies termasuk dalam dataset yang didukung.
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
        Orchid52 Classification · DINOv2 ViT-B/14 · AlvinDeo · 2024<br>
        Alat ini dibuat untuk keperluan penelitian dan demonstrasi akademik.
        Konfirmasi taksonomi oleh ahli botani tetap diperlukan.
    </div>
    """, unsafe_allow_html=True)


def render_model_error(msg: str):
    st.markdown(f"""
    <div class="err-card">
        <strong>Gagal memuat model</strong><br>
        Pastikan koneksi internet aktif dan repositori Hugging Face tersedia.<br>
        <code style="font-size:0.78rem;">{msg}</code>
    </div>
    """, unsafe_allow_html=True)
    if st.button("Muat Ulang", type="primary"):
        st.cache_resource.clear()
        st.rerun()


# ── Main ───────────────────────────────────────────────────────────────
def main():
    inject_css()
    render_sidebar()
    render_header()

    # -- Load model --
    model, device_or_err = load_model()
    if model is None:
        render_model_error(str(device_or_err))
        render_footer()
        return

    device = device_or_err
    device_label = "GPU" if device.type == "cuda" else "CPU"

    # -- Layout 2 kolom --
    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown('<span class="upload-label">Upload Foto Anggrek</span>',
                    unsafe_allow_html=True)

        uploaded = st.file_uploader(
            label="Upload foto",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            help="Format: JPG, PNG, WEBP · Maks 200MB",
        )

        if uploaded:
            try:
                img = Image.open(io.BytesIO(uploaded.read())).convert("RGB")
                st.markdown('<div class="img-wrap">', unsafe_allow_html=True)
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
                return
        else:
            # Placeholder kosong
            st.markdown("""
            <div style="
                border: 1.5px dashed #cbd5e1;
                border-radius: 10px;
                height: 220px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                color: #94a3b8;
                font-size: 0.85rem;
                gap: 8px;
                background: #f8fafc;
            ">
                <span style="font-size:1.8rem;">🌿</span>
                <span>Belum ada gambar yang diunggah</span>
            </div>
            """, unsafe_allow_html=True)
            run_btn = False

    with col_right:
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
                    top_k=TOP_K,
                    threshold=CONFIDENCE_THRESHOLD,
                )
            except Exception as e:
                placeholder.empty()
                st.error(f"Gagal menjalankan inferensi: {e}")
                render_footer()
                return

            placeholder.empty()

            st.markdown('<div class="section-label">Hasil Klasifikasi</div>',
                        unsafe_allow_html=True)

            if result["recognized"]:
                render_top1(result["top1_name"], result["top1_conf"])
                render_top5(result["top5"])
            else:
                render_not_recognized()

        elif not uploaded:
            st.markdown("""
            <div style="
                height: 220px;
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                color: #cbd5e1;
                font-size: 0.85rem;
                gap: 6px;
            ">
                <span style="font-size:1.5rem;">📊</span>
                <span>Hasil prediksi akan muncul di sini</span>
            </div>
            """, unsafe_allow_html=True)

    render_footer()


if __name__ == "__main__":
    main()