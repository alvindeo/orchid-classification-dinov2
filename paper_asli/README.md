# 📚 Paper Asli — Referensi Utama Penelitian

Folder ini berisi paper-paper acuan utama yang menjadi landasan teoritis dan metodologis dalam penelitian klasifikasi anggrek (*Orchid Classification*) menggunakan dataset **Orchids-52**.

---

## 📁 Isi Folder

| File | Keterangan |
|---|---|
| `orchids-classification.pdf` | Paper utama #1 (Sarachai et al., 2019) — pembuat dataset Orchids-52 |
| `Sarachai2022_Article_OrchidClassificationUsingHomog.pdf` | Paper utama #2 (Sarachai et al., 2022) — HE-CNN, melampaui paper #1 |
| `ringkasan_5_paper_orchid52.html` | Ringkasan komprehensif 5 paper terkait dataset Orchids-52 |

---

## 📄 Daftar Paper Referensi

---

### 🔖 Paper #1

**Orchids Classification Using Spatial Transformer Network with Adaptive Scaling**

| Atribut | Detail |
|---|---|
| **Penulis** | Watcharin Sarachai, Jakramate Bootkrajang, Jeerayut Chaijaruwanich, Samerkae Somhom |
| **Institusi** | Data Science Research Center, Chiang Mai University, Thailand |
| **Penerbit** | Springer — IDEAL 2019 (International Conference on IDEAL) |
| **Tahun** | 2019 |
| **DOI** | Referensi [28] dalam Paper #2 |
| **Peran** | Pembuat dataset Orchids-52 · Baseline utama penelitian |

#### Arsitektur & Metode

- **Backbone**: InceptionV3 pre-trained dari ImageNet (ILSVRC-2012)
- **Modul utama**: Spatial Transformer Network (STN) dengan Adaptive Scaling
- **Nama model**: InceptionV3-STN
- **Pipeline 3 modul**:
  - **GPN** (*Global Part Network*) — menangkap fitur keseluruhan bunga anggrek
  - **LPN** (*Local Part Network*) — STN mencari fitur lokal di 4 skala berbeda (0.8, 0.7, 0.6, 0.4) pada organ spesifik (petal, sepal, labellum)
  - **ENN** (*Ensemble Neural Network*) — menggabungkan keluaran GPN & semua cabang LPN
- **Strategi**: Hybrid CNN yang memisahkan representasi fitur global dan lokal secara hierarkis
- **Jumlah parameter**: ~127 juta parameter (model sangat besar)

#### Kontribusi Utama
> Paper pertama yang memperkenalkan dataset **Orchids-52**, yaitu dataset 3.559 gambar dari 52 spesies anggrek Thailand.
> STN digunakan untuk secara otomatis memfokuskan perhatian model pada bagian bunga paling diskriminatif tanpa anotasi manual organ.
> Menjadi state-of-the-art pertama pada Orchids-52 dan menjadi baseline bagi seluruh penelitian berikutnya di domain ini.

#### Hasil
| Dataset | Akurasi |
|---|---|
| **Orchids-52** | **93.32%** ← *state-of-the-art saat itu* |
| Oxford-17 | 98.23% |
| Oxford-102 | 98.15% |

---

### 🔖 Paper #2

**Orchid Classification Using Homogeneous Ensemble of Small Deep Convolutional Neural Network**

| Atribut | Detail |
|---|---|
| **Penulis** | Watcharin Sarachai, Jakramate Bootkrajang, Jeerayut Chaijaruwanich, Samerkae Somhom |
| **Institusi** | Data Science Research Center, Chiang Mai University, Thailand |
| **Penerbit** | Springer — *Machine Vision and Applications* (2022) 33:17 |
| **Tahun** | 2022 |
| **Submitted** | 31 Agustus 2020 → Accepted: 18 November 2021 → Published: 13 Januari 2022 |
| **DOI** | https://doi.org/10.1007/s00138-021-01267-6 |
| **Peran** | Penyempurnaan paper #1 · State-of-the-art baru pada Orchids-52 |

#### Motivasi & Problem Statement

Paper #1 (InceptionV3-STN) memiliki **dua kelemahan utama** yang diidentifikasi:
1. **Terlalu besar**: 127 juta parameter — terlalu berat untuk deployment
2. **Desain general-purpose**: tidak dirancang khusus untuk mendeteksi perbedaan halus antar spesies anggrek

Paper #2 menjawab ini dengan arsitektur **HE-CNN** (*Homogeneous Ensemble of small deep CNN*) yang ringan namun lebih akurat.

#### Arsitektur & Metode: HE-CNN

**Backbone utama**: **MobilenetV2-140** (α = 1.4, width multiplier)
> MobilenetV2 dipilih karena menggunakan *depthwise separable convolution* yang jauh lebih efisien dan dapat di-scale dengan hyperparameter α.

**Pipeline 3 modul (dipertahankan dari paper #1, tapi diganti backbone-nya):**

| Modul | Fungsi | Backbone |
|---|---|---|
| **GPN** | Memprediksi spesies dari fitur *global* seluruh bunga | MobilenetV2-140 |
| **LPN** | Mendeteksi fitur *lokal* di 2 skala berbeda (80% & 60%) melalui STN | STN + Shared MobilenetV2-140 |
| **ENN** | Menggabungkan output Yg, Y0.8, Y0.6 menjadi prediksi final | Fully Connected (residual-style) |

**Detail LPN — Spatial Transformer Network (STN):**
- STN menghasilkan 2 *warped image* pada skala **80%** dan **60%** dari gambar asli
- Kedua skala dikembalikan ke ukuran 224×224 lalu diproses oleh *Shared Local Network*
- Shared Local Network menggunakan **bobot yang sama** untuk kedua skala → lebih efisien
- Output: Y₀.₈ dan Y₀.₆ (dua prediksi intermediate)

**Detail ENN — Residual Fusion:**
- Y_global + Y₀.₈ → FC layer → h₁ (dengan residual connection ke Yg)
- h₁ + Y₀.₆ → FC layer → h₂ → softmax 52-kelas
- Menggunakan fungsi aktivasi `tanh` dengan residual connection

#### Prosedur Training: 4-Step

| Step | Yang Dilatih | Keterangan |
|---|---|---|
| **Step 1** | GPN saja | Fine-tune MobilenetV2-140 pre-trained dari ImageNet pada Orchids-52 |
| **Step 2** | STN (LPN) saja | Weights GPN dibekukan; hanya lokalisasi STN yang diupdate + boundary loss |
| **Step 3** | ENN saja | Semua GPN & LPN dibekukan; hanya ENN yang dilatih |
| **Step 4** | Semua layer (fine-tune) | Full end-to-end training dengan LR=0.0005, batch=16, 50.000 iterasi |

> Training 1-step langsung tanpa bertahap menghasilkan performa tidak memuaskan. Prosedur 4-step ini adalah kontribusi metodologis utama paper ini.

#### Regularisasi yang Digunakan
- **Batch Normalization**: diterapkan di seluruh jaringan
- **Dropout**: di 4 titik — output STN, output GPN, output 2 cabang SLN
- **Data Augmentation**: random flip horizontal + color distortion (brightness, saturation, hue, contrast)
- **Optimizer**: RMSProp (γ = 0.9)
- **Boundary Loss**: mencegah STN menghasilkan bounding box di luar batas gambar

#### Kontribusi Utama
> 1. Membuktikan bahwa **ensemble model kecil (MobilenetV2)** dapat **melampaui model tunggal yang jauh lebih besar** (InceptionV3-STN dengan 127M parameter)
> 2. Mengurangi kompleksitas model **lebih dari 8×** (127M → 15.4M parameter) dengan tetap meningkatkan akurasi
> 3. Prosedur training 4-step yang terstruktur sebagai panduan melatih arsitektur hybrid multi-modul
> 4. Penggunaan *shared weights* pada LPN untuk efisiensi lebih lanjut

#### Hasil

**Perbandingan akurasi per training step pada Orchids-52:**
| Training Step | Orchids-52 |
|---|---|
| 2-step | 92.69% |
| 3-step | 93.37% |
| **4-step** | **94.18%** ← terbaik |

**Perbandingan dengan model lain:**
| Model | Orchids-52 | Oxford-17 | Oxford-102 | # Parameter |
|---|---|---|---|---|
| InceptionV3 | 90.53% | 98.53% | 97.50% | 24.4M |
| InceptionV3-STN *(Paper #1)* | 93.32% | 98.23% | 98.15% | **127.0M** |
| MobilenetV2-140 | 92.29% | 97.06% | 98.16% | 4.4M |
| **HE-CNN *(Paper #2)*** | **94.18%** | 97.43% | **98.39%** | **15.4M** |

> HE-CNN meningkatkan akurasi sebesar **+0.86%** dibanding InceptionV3-STN dengan hanya menggunakan **~12% jumlah parameter**-nya (15.4M vs 127M).

---

## 🗺️ Relasi Antar Paper

```
Paper #1 (2019) — InceptionV3-STN                Paper #2 (2022) — HE-CNN
─────────────────────────────────                ──────────────────────────────
Backbone  : InceptionV3 (besar)    ──evolusi──►  Backbone  : MobilenetV2-140 (kecil)
LPN       : 4 skala STN                          LPN       : 2 skala STN (shared weights)
Parameter : ~127 juta              ──efisien──►  Parameter : ~15.4 juta (8× lebih kecil)
Training  : tidak terstruktur                    Training  : 4-step terstruktur
Akurasi   : 93.32% pada Orchids-52 ──melampaui►  Akurasi   : 94.18% pada Orchids-52
Status    : State-of-the-art 2019               Status    : State-of-the-art 2022
```

---

## 🌸 Tentang Dataset Orchids-52

| Atribut | Nilai |
|---|---|
| **Nama** | Orchids-52 |
| **Jumlah kelas** | 52 spesies anggrek Thailand asli |
| **Jumlah gambar** | 3.559 gambar total (minimal 20 per kelas) |
| **Split (paper #2)** | Train + Test (tidak disebutkan rasio eksplisit) |
| **Diperkenalkan** | Sarachai et al. (Paper #1, 2019) |
| **Domain** | Fine-Grained Visual Classification (FGVC) |
| **Framework eksperimen** | TensorFlow (paper #2), ukuran input 224×224 |

**Tantangan utama dataset ini:**
- Perbedaan antar spesies sangat halus (*subtle inter-class differences*)
- Banyak spesies yang tampak mirip (terutama genus *Dendrobium* dan *Paphiopedilum*)
- Variasi bentuk inflorescence: *cluster*, *elongated*, *individual*
- Variasi latar belakang — beberapa kelas (no. 14–22) berbagi background yang sama
- Dataset relatif kecil untuk deep learning (3.559 gambar, 52 kelas)

---

## 📌 Catatan untuk Penelitian Ini

Paper #1 dan #2 di atas menjadi **acuan metode dan target baseline perbandingan**. Penelitian ini menggunakan pendekatan yang berbeda:

| Aspek | Paper #1 & #2 | Penelitian Ini |
|---|---|---|
| **Arsitektur** | Custom HE-CNN (GPN+LPN+ENN) | ResNet50, EfficientNet-B0, DenseNet121 |
| **Backbone** | InceptionV3 / MobilenetV2-140 | Pre-trained dari ImageNet |
| **Pendekatan** | Arsitektur hybrid multi-modul | Transfer learning single-model |
| **Target akurasi** | 93.32% (Paper #1) / 94.18% (Paper #2) | Mendekati atau melampaui 94.18% |
| **Dataset split** | Tidak disebutkan eksplisit | 80% train / 20% val dari folder train |

> **Target**: Apakah model-model standar (ResNet50, EfficientNet-B0, DenseNet121) dengan transfer learning sederhana dapat mendekati atau melampaui 94.18% yang dicapai HE-CNN yang jauh lebih kompleks pada Orchids-52?
