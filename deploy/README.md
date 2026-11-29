# 🌸 Orchid52 Classifier

**Inferensi & Demonstrasi Deployment untuk Klasifikasi 52 Spesies Anggrek**
berbasis **DINOv2 ViT-B/14** — akurasi test **98.24%**.

[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/🤗_HuggingFace-FFD21E?style=flat)](https://huggingface.co/AlvinDeo/orchid52-dinov2)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 📋 Deskripsi Proyek

Orchid52 Classifier adalah aplikasi web inferensi yang memungkinkan pengguna mengunggah foto anggrek dan mendapatkan prediksi spesies secara real-time menggunakan model **DINOv2 ViT-B/14** yang telah dilatih pada 52 spesies anggrek.

### Fitur Utama
- 🤖 **DINOv2 ViT-B/14** — Backbone vision transformer state-of-the-art dari Meta Research
- 🎯 **Top-5 Predictions** — Menampilkan 5 spesies kandidat teratas beserta confidence score
- 🔒 **Confidence Threshold** — Hanya menampilkan prediksi jika confidence ≥ 50%
- ⚡ **Auto Device Detection** — Otomatis menggunakan GPU (CUDA) jika tersedia
- 🎨 **Modern UI** — Desain glassmorphism dengan animasi CSS penuh

---

## 🏗️ Arsitektur Model

```
Input (518×518×3)
       ↓
DINOv2 ViT-B/14 Backbone
  (pretrained, patch_size=14)
       ↓
Dropout (p=0.2)
       ↓
Linear Classifier (768 → 52)
       ↓
Output: {logits, embedding, global_feature}
```

| Komponen | Detail |
|---|---|
| Backbone | DINOv2 ViT-B/14 (`dinov2_vitb14`) |
| Embedding dim | 768 |
| Num classes | 52 |
| Dropout | 0.2 |
| Input size | 518 × 518 px |
| Test Accuracy | **98.24%** |

---

## 🚀 Cara Install & Jalankan Lokal

### Prasyarat
- Python 3.9 atau lebih baru
- pip package manager
- Koneksi internet (untuk download model pertama kali)
- GPU opsional (CPU sudah cukup untuk demo)

### Langkah Instalasi

**1. Clone repository**
```bash
git clone https://github.com/alvindeo/orchid-classification-dinov2.git
cd orchid-classification-dinov2
```

**2. Buat virtual environment (direkomendasikan)**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

**3. Install dependencies**
```bash
pip install -r deploy/requirements.txt
```

**4. ⚠️ Isi CLASS_NAMES (WAJIB sebelum menjalankan)**

Buka file `deploy/app.py`, cari bagian `CLASS_NAMES`, dan ganti dengan nama folder spesies yang sebenarnya:

```python
# Di dalam deploy/app.py:
CLASS_NAMES = sorted(os.listdir("/path/ke/dataset/train/"))
```

Atau secara manual:
```python
CLASS_NAMES = sorted([
    "Arachnis_flos-aeris",
    "Bulbophyllum_lobbii",
    # ... 52 nama spesies
])
```

**5. Jalankan aplikasi**
```bash
python -m streamlit run deploy/app.py
```

Aplikasi akan terbuka di browser di `http://localhost:8501`

---

## ☁️ Deploy ke Streamlit Cloud (Step by Step)

### Langkah 1 — Siapkan Repository
Pastikan repository GitHub Anda berisi:
```
deploy/
├── app.py
├── model.py
└── requirements.txt
```

### Langkah 2 — Buat Akun Streamlit Cloud
1. Kunjungi [share.streamlit.io](https://share.streamlit.io)
2. Login dengan akun GitHub Anda

### Langkah 3 — Deploy Aplikasi
1. Klik tombol **"New app"**
2. Pilih repository: `alvindeo/orchid-classification-dinov2`
3. Set **Branch**: `main`
4. Set **Main file path**: `deploy/app.py`
5. Klik **"Deploy!"**

### Langkah 4 — Konfigurasi (Opsional)
Jika perlu mengatur resource atau secrets, buka **"Advanced settings"**:
- **Python version**: 3.11
- Untuk model besar, aktifkan opsi memory yang lebih besar jika tersedia

### Langkah 5 — Tunggu Build
Streamlit Cloud akan otomatis:
- Menginstall dependencies dari `requirements.txt`
- Menjalankan `app.py`
- Model akan di-download dari Hugging Face Hub saat pertama kali diakses

> **Catatan**: Download model (~330 MB) hanya terjadi sekali karena Streamlit Cloud meng-cache `@st.cache_resource`.

---

## 📁 Struktur Folder

```
orchid-classification-dinov2/
│
├── deploy/                         ← Folder deployment aplikasi web
│   ├── app.py                      ← Aplikasi Streamlit utama (UI + logic)
│   ├── model.py                    ← Arsitektur model & fungsi inferensi
│   ├── requirements.txt            ← Dependencies Python
│   └── README.md                   ← Dokumentasi ini
│
├── notebooks/                      ← Jupyter notebooks training & analisis
│   └── ...
│
├── output/                         ← Checkpoint model hasil training
│   └── orchid52_revisi_1/
│       └── experiments/
│           └── exp3_high_resolution/
│               └── checkpoints/
│                   └── best_val_accuracy.pt
│
└── ...
```

---

## 🖼️ Screenshot

> *Screenshot placeholder — tambahkan screenshot aplikasi setelah deployment*

| Hero Header | Upload & Prediksi | Tidak Dikenali |
|---|---|---|
| `[screenshot_hero.png]` | `[screenshot_result.png]` | `[screenshot_not_recognized.png]` |

---

## 🔧 Konfigurasi Penting

### Mengisi CLASS_NAMES
CLASS_NAMES **wajib** diisi dengan nama 52 spesies anggrek dari dataset, dalam urutan **sorted alfabetis** yang persis sama seperti saat training.

```python
# Cara otomatis — jalankan di lingkungan dengan akses ke dataset:
import os
CLASS_NAMES = sorted(os.listdir("/path/ke/dataset/train/"))
print(CLASS_NAMES)
# Salin output ke dalam deploy/app.py
```

### Threshold Confidence
Default threshold: `0.50` (50%). Dapat diubah di `deploy/app.py`:
```python
CONFIDENCE_THRESHOLD = 0.50  # Ubah sesuai kebutuhan
```

---

## 🌐 Sumber Daya

| Sumber | Link |
|---|---|
| 🤗 Model Checkpoint | [AlvinDeo/orchid52-dinov2](https://huggingface.co/AlvinDeo/orchid52-dinov2) |
| 🐱 GitHub Repository | [alvindeo/orchid-classification-dinov2](https://github.com/alvindeo/orchid-classification-dinov2) |
| 📄 DINOv2 Paper | [arxiv.org/abs/2304.07193](https://arxiv.org/abs/2304.07193) |
| 🎓 DINOv2 GitHub | [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2) |

---

## 🙏 Credit & Lisensi

### Credit
- **DINOv2** — Meta Research ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2))
- **Streamlit** — Streamlit Inc.
- **PyTorch** — PyTorch Foundation
- **Dataset** — Orchid-52 (52 spesies anggrek)

### Developer
**AlvinDeo** — Orchid52 Classification Project  
📧 Kontak: melalui [GitHub Issues](https://github.com/alvindeo/orchid-classification-dinov2/issues)

### Lisensi
Proyek ini dilisensikan di bawah [MIT License](LICENSE).  
Model DINOv2 backbone mengikuti lisensi Apache 2.0 dari Meta Research.

---

> ⚠️ **Disclaimer Botani**: Alat ini hanya untuk tujuan demonstrasi dan penelitian.  
> Klasifikasi botani yang akurat memerlukan konfirmasi dari ahli taksonomi tumbuhan.  
> Model terbatas pada 52 spesies anggrek dari dataset Orchid-52.
