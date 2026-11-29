"""
model.py — Arsitektur dan fungsi inferensi Orchid52
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from huggingface_hub import hf_hub_download


class DINOv2GlobalBaseline(nn.Module):
    def __init__(self, backbone, num_classes=52, embedding_dim=768, dropout=0.2):
        super().__init__()
        self.backbone   = backbone
        self.dropout    = nn.Dropout(dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        logits   = self.classifier(self.dropout(features))
        return {
            "logits"        : logits,
            "embedding"     : features,
            "global_feature": features,
        }


def get_eval_transform():
    return transforms.Compose([
        transforms.Resize(int(518 * 1.14)),   # 590px
        transforms.CenterCrop(518),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std =[0.229, 0.224, 0.225],
        ),
    ])


def load_model_from_hub(device: torch.device) -> DINOv2GlobalBaseline:
    checkpoint_path = hf_hub_download(
        repo_id  ="AlvinDeo/orchid52-dinov2",
        filename ="best_val_accuracy.pt",
        repo_type="model",
    )

    backbone = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14",
        pretrained=False,
    )

    model = DINOv2GlobalBaseline(backbone, num_classes=52)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    model.to(device)

    return model


def run_inference(
    model      : DINOv2GlobalBaseline,
    image      : Image.Image,
    device     : torch.device,
    class_names: list,
    top_k      : int   = 5,
    threshold  : float = 0.50,
) -> dict:
    transform = get_eval_transform()

    if image.mode != "RGB":
        image = image.convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        logits = output["logits"]

    probs = F.softmax(logits, dim=-1).squeeze(0)
    top_probs, top_indices = torch.topk(probs, k=top_k)
    top_probs   = top_probs.cpu().tolist()
    top_indices = top_indices.cpu().tolist()

    top5 = [
        {"name": class_names[idx], "conf": conf}
        for idx, conf in zip(top_indices, top_probs)
    ]

    return {
        "recognized": top_probs[0] >= threshold,
        "top1_name" : class_names[top_indices[0]],
        "top1_conf" : top_probs[0],
        "top5"      : top5,
        "all_probs" : probs.cpu().tolist(),
    }