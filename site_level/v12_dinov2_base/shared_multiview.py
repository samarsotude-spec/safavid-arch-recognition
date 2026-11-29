from pathlib import Path
import math
import torch
from torch import nn
from torchvision import models
from torchvision.transforms import functional as TF
from PIL import Image, ImageEnhance, ImageFile, ImageOps
from transformers import AutoModel

def load_views(path, protocol, augmentation=None):
    ImageFile.LOAD_TRUNCATED_IMAGES = False
    with Image.open(path) as source:
        source.seek(0)
        source.load()
        image = ImageOps.exif_transpose(source).convert("RGB")

    width, height = image.size
    crop_side = max(1, round(0.8 * min(width, height)))
    boxes = [
        (0, 0, crop_side, crop_side),
        (width-crop_side, 0, width, crop_side),
        (0, height-crop_side, crop_side, height),
        (width-crop_side, height-crop_side, width, height),
    ]
    originals = [image] + [image.crop(box) for box in boxes]
    side = protocol["views"]["size"][0]
    canvases = []

    for view in originals:
        w, h = view.size
        scale = side / max(w, h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        view = view.resize(size, Image.Resampling.BILINEAR)

        if augmentation is not None:
            brightness = float(augmentation["brightness"])
            contrast = float(augmentation["contrast"])
            if not all(math.isfinite(v) and v > 0 for v in (brightness, contrast)):
                raise ValueError("Invalid augmentation factor")
            order = augmentation["apply_order"]
            if order == "brightness_then_contrast":
                view = ImageEnhance.Brightness(view).enhance(brightness)
                view = ImageEnhance.Contrast(view).enhance(contrast)
            elif order == "contrast_then_brightness":
                view = ImageEnhance.Contrast(view).enhance(contrast)
                view = ImageEnhance.Brightness(view).enhance(brightness)
            else:
                raise ValueError("Unknown augmentation order")

        canvas = Image.new(
            "RGB", (side, side), tuple(protocol["views"]["padding_rgb"])
        )
        canvas.paste(view, ((side-size[0]) // 2, (side-size[1]) // 2))
        canvases.append(canvas)

    return canvases

def load_tensor(path, protocol, augmentation=None):
    normalization = protocol["normalization"]
    return torch.stack([
        TF.normalize(TF.to_tensor(view),
                     normalization["mean"], normalization["std"])
        for view in load_views(path, protocol, augmentation)
    ])

class MultiViewClassifier(nn.Module):
    def __init__(self, name, protocol):
        super().__init__()
        self.name = name
        self.view_count = protocol["views"]["count"]
        specification = protocol["models"][name]

        if name in ("DINOv2-Small", "DINOv2-Base"):
            self.backbone = AutoModel.from_pretrained(
                specification["weights"],
                revision=specification["revision"],
            )
            dimension = self.backbone.config.hidden_size
        elif name == "ResNet50":
            self.backbone = models.resnet50(
                weights=models.ResNet50_Weights.IMAGENET1K_V2
            )
            dimension = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif name == "ConvNeXt-Tiny":
            self.backbone = models.convnext_tiny(
                weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
            )
            dimension = self.backbone.classifier[-1].in_features
            self.backbone.classifier[-1] = nn.Identity()
        else:
            raise ValueError(name)

        if dimension != specification["dimension"]:
            raise ValueError("Feature dimension mismatch")

        self.head = nn.Linear(dimension, 2)
        generator = torch.Generator(device="cpu").manual_seed(
            protocol["initialization"]["head_seed"]
        )
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01,
                        generator=generator)
        nn.init.zeros_(self.head.bias)

    def set_stage(self, finetune):
        self.train()
        self.backbone.requires_grad_(finetune)
        self.backbone.eval()
        self.head.requires_grad_(True)
        self.head.train()

    def forward(self, images):
        if images.ndim != 5 or images.shape[1] != self.view_count:
            raise ValueError("Expected [images, 5, channels, height, width]")
        batch, views, channels, height, width = images.shape
        flat = images.reshape(batch * views, channels, height, width)
        if self.name in ("DINOv2-Small", "DINOv2-Base"):
            features = self.backbone(pixel_values=flat).last_hidden_state[:, 0]
        else:
            features = self.backbone(flat)
        pooled = features.reshape(batch, views, -1).mean(dim=1)
        return self.head(pooled)

def make_optimizer(model, protocol):
    cfg = protocol["training"]
    return torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(),
             "lr": cfg["learning_rates"]["backbone"]},
            {"params": model.head.parameters(),
             "lr": cfg["learning_rates"]["head"]},
        ],
        betas=tuple(cfg["betas"]),
        eps=cfg["epsilon"],
        weight_decay=cfg["weight_decay"],
    )
