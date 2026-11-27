# 📊 Analisis Komparatif: Paper Sarachai 2022 vs Notebook Orchid-v5 & v6

---

## 1. Ringkasan Paper Sarachai 2022

**Judul:** *Orchid Classification Using Homogeneous Ensemble of Small Deep Convolutional Neural Network*  
**Journal:** Machine Vision and Applications (2022) 33:17  
**DOI:** https://doi.org/10.1007/s00138-021-01267-6  
**Penulis:** Watcharin Sarachai, Jakramate Bootkrajang, Jeerayut Chaijaruwanich, Samerkae Somhom  
**Institusi:** Chiang Mai University, Thailand  
**Framework:** TensorFlow  
**Hardware:** GeForce RTX 2080 Ti (11GB)

### 1.1 Masalah dan Motivasi
Klasifikasi spesies anggrek dari foto sangat sulit karena:
- Banyak spesies yang **look-alike** (mirip satu sama lain), terutama dalam genus yang sama (contoh: *Dendrobium* dan *Paphiopedilum*)
- Variasi visual tinggi: bentuk daun, bunga, inflorescence (cluster / elongated / individual)
- Dataset relatif kecil → rentan overfitting

### 1.2 Dataset: Orchids-52
| Aspek | Detail |
|---|---|
| Jumlah kelas | 52 spesies anggrek Thailand |
| Jumlah gambar | 3.559 gambar |
| Min. gambar/kelas | ≥ 20 gambar |
| Jenis | Bunga anggrek Thailand asli |
| Challenge | Kelas look-alike antar genus |

Dataset ini juga diuji di dua dataset publik lainnya:
- **Oxford-17:** 1.360 gambar, 17 kelas
- **Oxford-102:** 8.189 gambar, 102 kelas

---

## 2. Arsitektur Model: HE-CNN (Homogeneous Ensemble CNN)

Paper ini mengusulkan **HE-CNN** — arsitektur hybrid tiga modul yang bekerja paralel:

```
Input Image (224×224×3)
        │
   ┌────┴─────────────────┐
   │                      │
[GPN]                  [LPN]
MobilenetV2-140        STN (Spatial Transformer Network)
(Global Features)      ↓
   │               Warped Images: 80% & 60%
   │               Shared Local Network (MobilenetV2-140)
   │               Y_0.8  +  Y_0.6
   │                      │
   └───────────[ENN]───────┘
         Ensemble Neural Network
               ↓
         Prediksi Final (52-way Softmax)
```

### 2.1 Komponen Detail

#### Global Prediction Network (GPN)
- Backbone: **MobilenetV2** dengan width multiplier α=1.4 (disebut MobilenetV2-140)
- Input: 224×224×3
- Output: 52-way softmax (prediksi intermediate Y_g)

#### Local Prediction Network (LPN)
- Layer 1: **Spatial Transformer Network (STN)** — memotong area penting di 2 skala: 80% dan 60% dari gambar asli, lalu di-resize kembali ke 224×224
- Layer 2: **Shared Local Network (SLN)** — satu set weight MobilenetV2 yang digunakan untuk dua skala sekaligus
- Output: Y_0.8 dan Y_0.6

#### Ensemble Neural Network (ENN)
- Menggabungkan Y_g, Y_0.8, Y_0.6 secara bertahap
- Step 1: Concat(Y_g, Y_0.8) → FC layer → residual add → h1
- Step 2: Concat(h1, Y_0.6) → FC layer → residual add → h2 → Final Softmax

### 2.2 Prosedur Training: 4-Step

| Step | Layer yang dilatih | LR | Batch | Iterasi |
|------|-------------------|----|-------|---------|
| 1 | GPN (FC baru) | 0.01 | 32 | 5.000 |
| 1 (fine-tune) | GPN (semua layer) | 0.0005 | 32 | 12.000 |
| 2 | STN (localization network) | 0.01 | 32 | 20.000 |
| 3 | ENN | 0.01 | 32 | 20.000 |
| 4 | Semua layer (fine-tune global) | 0.0005 | 16 | 50.000 |

### 2.3 Hyperparameter Paper
| Parameter | Nilai |
|---|---|
| Input size | 224×224 |
| Optimizer | RMSProp (γ=0.9) |
| Augmentasi | Random flip LR + Color distortion (brightness, saturation) |
| Regulasasi | Batch Normalization + Dropout (4 tempat) |
| Backbone | MobilenetV2-140 (α=1.4) |
| Parameters | ~15.44M |
| Pretrained | ImageNet (ILSVRC-2012) |

---

## 3. Ringkasan Notebook v5 (orchidv5.ipynb)

**Nama Internal:** ResNet50 + CBAM v3  
**Framework:** PyTorch 2.6.0+cu124  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6.4 GB)  
**Tanggal Run:** 2026-06-30

### 3.1 Arsitektur Model

```
Input (300×300×3)
        ↓
ResNet50 (pretrained ImageNet)
        ↓
[CBAM — Convolutional Block Attention Module]
  ├── Channel Attention (AvgPool + MaxPool → MLP → Sigmoid)
  └── Spatial Attention (AvgPool + MaxPool → Conv → Sigmoid)
        ↓
  Dropout
        ↓
  FC Layer (2048 → 52)
        ↓
  Softmax (52-way)
```

**CBAM** = Channel Attention + Spatial Attention yang di-inject setelah `layer4` ResNet50.

### 3.2 Konfigurasi Training v5

| Parameter | Nilai |
|---|---|
| Image size | 300×300 |
| Batch size | 16 |
| Epochs | 30 |
| Loss | CrossEntropyLoss (label_smoothing=0.1) |
| Optimizer | AdamW (Differential LR) |
| Scheduler | CosineAnnealingLR |
| Dropout | Ada |
| Early Stopping | Patience=10, monitor val_acc |
| Total params | 24.14M |

**Differential Learning Rates:**
| Layer Group | LR |
|---|---|
| backbone (frozen awal) | 5e-5 |
| cbam | 1e-4 |
| fc + dropout | 1e-3 |

**Progressive Unfreezing:**
- Epoch 4: Unfreeze `layer4` backbone
- Epoch 9: Unfreeze `layer3` backbone

### 3.3 Data Augmentation v5

**Train:**
- RandomResizedCrop(300, scale=(0.65, 1.0))
- RandomHorizontalFlip(p=0.5)
- RandomRotation(15°)
- ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1)
- RandomErasing(p=0.25)
- Normalize(ImageNet mean/std)
- **MixUp** (prob=0.3, alpha=0.2)

**Val/Test:**
- Resize(336×336) → CenterCrop(300) → Normalize

### 3.4 Split Dataset v5

| Split | Jumlah | Rata-rata/kelas |
|---|---|---|
| Train | 2.256 | ~43/kelas |
| Val | 564 | ~10/kelas |
| Test | 739 | ~14/kelas |

### 3.5 Hasil v5

**Best Validation Accuracy:** 99.29% (epoch 23)

**Test Metrics (TTA x3: original + hflip + zoom_crop):**

| Metrik | Nilai |
|---|---|
| Accuracy | **93.64%** |
| Precision (weighted) | 94.25% |
| Recall (weighted) | 93.64% |
| F1 (weighted) | 93.30% |
| F1 (macro) | 91.73% |
| Misclassifikasi | 47/739 (6.4%) |
| Training time | 1823.3 detik (~30 menit) |

---

## 4. Ringkasan Notebook v6 (orchidv6_tuned.ipynb)

**Nama Internal:** ResNet50 + CBAM v6 (Optuna Tuned)  
**Framework:** PyTorch 2.6.0+cu124  
**Hardware:** NVIDIA GeForce RTX 4050 Laptop GPU (6.4 GB)  
**Tanggal Run:** 2026-07-01

> v6 adalah versi turunan dari v5 yang **identik secara arsitektur**, tetapi menambahkan **Optuna Hyperparameter Tuning**.

### 4.1 Perbedaan v6 dari v5

**Tambahan di v6:**
- **Optuna Study:** 15 trials × maks 15 epoch, dengan MedianPruner (n_warmup_steps=5)
- **Search Space Optuna:**
  - `lr_backbone`: 1e-5 → 1e-4 (log scale)
  - `lr_cbam`: 5e-5 → 5e-4 (log scale)
  - `lr_fc`: 5e-4 → 5e-3 (log scale)
  - `mixup_alpha`: 0.1 → 0.4
  - `mixup_prob`: 0.1 → 0.5
- **MixUp dinamis** (prob dan alpha dari Optuna, bukan fixed)

### 4.2 Hasil Optuna (Best Trial)

| Parameter | Nilai Terbaik |
|---|---|
| lr_backbone | 6.361e-05 |
| lr_cbam | 1.713e-04 |
| lr_fc | 1.836e-03 |
| mixup_alpha | 0.2527 |
| mixup_prob | 0.3557 |
| **Best Val Accuracy** | **99.11%** |

### 4.3 Hasil Final Training v6

**Best Validation Accuracy:** 98.94% (epoch 19)

**Test Metrics (TTA x3):**

| Metrik | Nilai |
|---|---|
| Accuracy | **92.56%** |
| Precision (weighted) | 93.43% |
| Recall (weighted) | 92.56% |
| F1 (weighted) | 92.24% |
| F1 (macro) | 90.38% |
| Misklasifikasi | 55/739 (7.4%) |

> **Catatan:** v6 justru sedikit lebih rendah dari v5 di test set, meskipun val Optuna mencapai 99.11%. Ini kemungkinan disebabkan oleh overfitting pada validation set selama proses tuning Optuna (selection bias).

---

## 5. Perbedaan Utama: Paper vs Notebook

### 5.1 Perbandingan Arsitektur

| Aspek | Paper (HE-CNN) | Notebook v5 | Notebook v6 |
|---|---|---|---|
| **Backbone** | MobilenetV2-140 | ResNet50 | ResNet50 |
| **Attention** | STN (Spatial Transformer Network) | CBAM (Channel + Spatial) | CBAM (sama) |
| **Ensemble** | GPN + LPN + ENN (3 modul) | Single-branch + FC | Single-branch + FC |
| **Multi-scale** | Ya (80% & 60%) | Tidak | Tidak |
| **Parameters** | ~15.44M | 24.14M | 24.14M |
| **Input size** | 224×224 | 300×300 | 300×300 |
| **Framework** | TensorFlow | PyTorch | PyTorch |

### 5.2 Perbandingan Training

| Aspek | Paper (HE-CNN) | Notebook v5 | Notebook v6 |
|---|---|---|---|
| **Optimizer** | RMSProp (γ=0.9) | AdamW | AdamW (Optuna tuned) |
| **LR Backbone** | 0.0005 (fine-tune) | 5e-5 | 6.36e-5 (tuned) |
| **Batch size** | 16–32 | 16 | 16 |
| **Training steps** | 4-step iterasi | Epoch-based (30 epoch) | Optuna + 30 epoch |
| **Unfreezing** | Tidak (semua dilatih bertahap) | Progressive (layer4@ep4, layer3@ep9) | Progressive (sama) |
| **Loss** | Cross-entropy | CrossEntropy + Label Smoothing | CrossEntropy + Label Smoothing |
| **MixUp** | Tidak | Ya (prob=0.3, alpha=0.2) | Ya (Optuna tuned) |
| **RandomErasing** | Tidak | Ya (p=0.25) | Ya |

### 5.3 Perbandingan Evaluasi

| Aspek | Paper (HE-CNN) | Notebook v5 | Notebook v6 |
|---|---|---|---|
| **TTA** | Tidak disebutkan | Ya (3x: orig + hflip + zoom) | Ya (3x) |
| **Metrics** | Accuracy, Precision, Recall | Acc, Prec, Recall, F1 weighted+macro | Sama |
| **Top-K** | Tidak | Top-1 + Top-5 | Top-1 |
| **Grad-CAM** | Tidak | Ya | Ya |
| **Confusion Matrix** | Ya (Recall+Precision graph) | Ya (heatmap) | Ya (heatmap) |
| **Per-class accuracy** | Ya (via FN graph) | Ya (teks) | Ya (teks) |
| **Hyperparameter tuning** | Manual 4-step | Manual | **Optuna** (otomatis) |

---

## 6. Tabel Ringkasan Perbandingan Performa (Orchids-52)

| Model | Accuracy | Precision | Recall | F1 (weighted) | F1 (macro) | #Params | Input |
|---|---|---|---|---|---|---|---|
| **InceptionV3** (paper) | 90.53% | — | — | — | — | 24.4M | 224 |
| **InceptionV3-STN** (paper) | 93.32% | — | — | — | — | 127.0M | 224 |
| **MobilenetV2-140** (paper) | 92.29% | — | — | — | — | 4.4M | 224 |
| **HE-CNN** (paper, best) | **94.18%** | — | — | — | — | 15.44M | 224 |
| **ResNet50+CBAM v5** (kamu) | **93.64%** | 94.25% | 93.64% | 93.30% | 91.73% | 24.14M | 300 |
| **ResNet50+CBAM v6** (kamu) | 92.56% | 93.43% | 92.56% | 92.24% | 90.38% | 24.14M | 300 |

> **Catatan penting:** Paper Sarachai tidak melaporkan Precision/Recall/F1 per kelas secara detail untuk Orchids-52 (hanya melaporkan accuracy global), sementara notebook kamu jauh lebih lengkap dalam pelaporan.

---

## 7. Kesimpulan Analisis

### ✅ Keunggulan Paper Sarachai 2022
1. **Arsitektur novel** — HE-CNN dengan 3 modul (GPN+LPN+ENN) dirancang khusus untuk anggrek
2. **Multi-scale local features** via STN di 2 skala (80% & 60%)
3. **Model lebih ringan** — 15.44M parameter vs 24.14M di notebook
4. **Accuracy lebih tinggi** — 94.18% vs 93.64% (v5) menggunakan backbone yang lebih kecil
5. **Diuji di 3 dataset** (Oxford-17, Oxford-102, Orchids-52)

### ✅ Keunggulan Notebook Kamu (v5/v6)
1. **Metrik lebih lengkap** — Precision, Recall, F1 weighted+macro, per-class accuracy
2. **TTA (Test-Time Augmentation)** — meningkatkan robustness prediksi
3. **Label Smoothing + MixUp** — regularisasi modern yang tidak dipakai paper
4. **Grad-CAM** — interpretability/explainability model
5. **Optuna (v6)** — hyperparameter tuning otomatis
6. **Early Stopping** — mencegah overfitting
7. **Image size lebih besar** — 300×300 vs 224×224 (lebih banyak detail)
8. **Top-5 Accuracy** (v5) — evaluasi tambahan
9. **Misclassification analysis** — analisis kesalahan lebih detail
10. **Laporan lengkap** — disimpan ke CSV

### ⚡ Poin Kunci Perbedaan Utama
- Paper menggunakan **ensemble tiga branch** (global + local + ensemble), sedangkan notebook menggunakan **single-branch dengan attention** (CBAM)
- Paper fokus pada **efisiensi parameter** (MobilenetV2-140 yang kecil di setiap branch)
- Notebook kamu fokus pada **kelengkapan evaluasi dan reproducibility**
- v6 (Optuna) tidak selalu menghasilkan generalisasi lebih baik karena risiko **overfitting pada validation set** selama tuning
