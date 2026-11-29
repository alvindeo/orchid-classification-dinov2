"""
model.py — Definisi arsitektur dan fungsi load/inferensi model Orchid52
==========================================================================
Proyek  : Orchid52 Classification dengan DINOv2 ViT-B/14
Author  : AlvinDeo
HF Repo : AlvinDeo/orchid52-dinov2
GitHub  : https://github.com/alvindeo/orchid-classification-dinov2
==========================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import streamlit as st
import os


# ---------------------------------------------------------------------------
# 1. DEFINISI ARSITEKTUR MODEL
# ---------------------------------------------------------------------------

class DINOv2GlobalBaseline(nn.Module):
    """
    Model klasifikasi anggrek berbasis DINOv2 ViT-B/14.
    Backbone DINOv2 mengekstrak embedding 768-dim, kemudian
    Linear Classifier memetakannya ke 52 kelas spesies anggrek.
    """

    def __init__(self, backbone, num_classes=52, embedding_dim=768, dropout=0.2):
        super().__init__()
        self.backbone   = backbone                              # DINOv2 ViT-B/14
        self.dropout    = nn.Dropout(dropout)                  # Regularisasi
        self.classifier = nn.Linear(embedding_dim, num_classes)  # Head linear

    def forward(self, x):
        """
        Forward pass: input tensor → dict berisi logits, embedding, global_feature.
        
        Args:
            x (Tensor): Batch gambar [B, 3, 518, 518]
        Returns:
            dict: {
                "logits"        : Tensor [B, 52]  — skor mentah per kelas
                "embedding"     : Tensor [B, 768] — fitur dari backbone
                "global_feature": Tensor [B, 768] — alias embedding (konsistensi)
            }
        """
        features = self.backbone(x)                      # Ekstraksi fitur backbone
        logits   = self.classifier(self.dropout(features))  # Klasifikasi linear
        return {
            "logits"        : logits,
            "embedding"     : features,
            "global_feature": features,
        }


# ---------------------------------------------------------------------------
# 2. PIPELINE PREPROCESSING (Eval Mode)
# ---------------------------------------------------------------------------

def get_eval_transform():
    """
    Mengembalikan pipeline transform untuk eval/inferensi.
    
    Pipeline ini WAJIB identik dengan notebook training agar
    distribusi input konsisten dengan yang dilihat model saat training.
    
    Langkah:
      1. Resize ke 590 px (= 518 × 1.14) — memberikan sedikit margin
      2. CenterCrop ke 518 × 518 — resolusi native DINOv2 ViT-B/14
      3. ToTensor()
      4. Normalize dengan mean/std ImageNet
    """
    return transforms.Compose([
        transforms.Resize(int(518 * 1.14)),       # = 590 px
        transforms.CenterCrop(518),               # Resolusi final: 518×518
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],           # Mean ImageNet
            std =[0.229, 0.224, 0.225],           # Std  ImageNet
        ),
    ])


# ---------------------------------------------------------------------------
# 3. LOAD MODEL DARI HUGGING FACE HUB
# ---------------------------------------------------------------------------

def load_model_from_hub(device: torch.device) -> DINOv2GlobalBaseline:
    """
    Men-download checkpoint dari Hugging Face Hub lalu memuat model ke device.

    Alur:
      1. hf_hub_download() mengambil file 'best_val_accuracy.pt'
         dari repo 'AlvinDeo/orchid52-dinov2' (cached otomatis)
      2. Backbone DINOv2 ViT-B/14 dibuat tanpa pretrained weights
         (weights sudah tercakup dalam checkpoint)
      3. DINOv2GlobalBaseline dibungkus backbone, kemudian
         state_dict di-load dari checkpoint
      4. Model di-set ke eval mode dan dikembalikan

    Args:
        device (torch.device): CPU atau CUDA

    Returns:
        DINOv2GlobalBaseline: Model siap inferensi (eval mode)

    Raises:
        RuntimeError : Jika download atau load state_dict gagal
        KeyError     : Jika format checkpoint tidak sesuai
    """
    from huggingface_hub import hf_hub_download

    # -- Download checkpoint dari HF Hub (akan di-cache setelah pertama) --
    checkpoint_path = hf_hub_download(
        repo_id  ="AlvinDeo/orchid52-dinov2",
        filename ="best_val_accuracy.pt",
        repo_type="model",
    )

    # -- Buat backbone DINOv2 tanpa pretrained (weights dari checkpoint) --
    backbone = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14",
        pretrained=False,
    )

    # -- Bungkus dengan head classifier --
    model = DINOv2GlobalBaseline(backbone, num_classes=52)

    # -- Load state_dict dari checkpoint --
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,   # Diperlukan karena checkpoint menyimpan metadata
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()             # Set ke inference mode (nonaktifkan dropout/bn train)
    model.to(device)

    return model


# ---------------------------------------------------------------------------
# 4. FUNGSI INFERENSI
# ---------------------------------------------------------------------------

def run_inference(
    model      : DINOv2GlobalBaseline,
    image      : Image.Image,
    device     : torch.device,
    class_names: list,
    top_k      : int = 5,
    threshold  : float = 0.50,
) -> dict:
    """
    Menjalankan inferensi pada satu gambar PIL.

    Langkah:
      1. Preprocess gambar → tensor
      2. Forward pass → logits
      3. Softmax → probabilitas 52 kelas
      4. Ambil top-k indeks dan skor
      5. Terapkan threshold confidence

    Args:
        model       : DINOv2GlobalBaseline yang sudah di-load
        image       : Gambar PIL (RGB)
        device      : torch.device
        class_names : List 52 nama spesies (sorted alphabetically)
        top_k       : Jumlah prediksi teratas (default=5)
        threshold   : Minimum confidence untuk dianggap valid (default=0.50)

    Returns:
        dict: {
            "recognized"    : bool   — True jika confidence ≥ threshold
            "top1_name"     : str    — Nama spesies prediksi utama
            "top1_conf"     : float  — Confidence prediksi utama (0–1)
            "top5"          : list   — [{name, conf}, ...] 5 prediksi teratas
            "all_probs"     : list   — Probabilitas semua 52 kelas
        }
    """
    transform = get_eval_transform()

    # -- Pastikan gambar dalam mode RGB --
    if image.mode != "RGB":
        image = image.convert("RGB")

    # -- Preprocess: PIL → Tensor [1, 3, 518, 518] --
    tensor = transform(image).unsqueeze(0).to(device)

    # -- Inferensi tanpa gradient (hemat memori) --
    with torch.no_grad():
        output = model(tensor)
        logits = output["logits"]                        # [1, 52]

    # -- Softmax → probabilitas --
    probs = F.softmax(logits, dim=-1).squeeze(0)        # [52]

    # -- Ambil top-k --
    top_probs, top_indices = torch.topk(probs, k=top_k)
    top_probs   = top_probs.cpu().tolist()
    top_indices = top_indices.cpu().tolist()
    all_probs   = probs.cpu().tolist()

    # -- Top-5 sebagai list of dict --
    top5 = [
        {"name": class_names[idx], "conf": conf}
        for idx, conf in zip(top_indices, top_probs)
    ]

    # -- Top-1 --
    top1_name = class_names[top_indices[0]]
    top1_conf = top_probs[0]

    # -- Terapkan threshold --
    recognized = top1_conf >= threshold

    return {
        "recognized" : recognized,
        "top1_name"  : top1_name,
        "top1_conf"  : top1_conf,
        "top5"       : top5,
        "all_probs"  : all_probs,
    }
