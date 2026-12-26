import hashlib
from pathlib import Path

import timm
import torch
from torch import nn
from torchvision import models


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def state(path):
    weights = torch.load(path, weights_only=True, map_location="cpu")
    return weights.get("state_dict", weights)


def student(path=None):
    model = models.mobilenet_v3_large(weights=None)
    model.classifier[-1] = nn.Linear(1280, 2)
    if path is not None:
        model.load_state_dict(state(path), strict=True)
    return model


def panderm(base_path):
    """Map the published PanDerm Base encoder to timm's LayerScale and QKV layout."""
    model = timm.create_model("vit_base_patch16_224", num_classes=2, init_values=1.0)
    raw = state(base_path)
    params = {}
    for key, value in raw.items():
        key = key.replace(".gamma_1", ".ls1.gamma").replace(".gamma_2", ".ls2.gamma")
        if key.endswith(".attn.q_bias"):
            prefix = key.removesuffix("q_bias")
            params[prefix + "qkv.bias"] = torch.cat(
                (value, torch.zeros_like(value), raw[prefix + "v_bias"])
            )
        elif not key.endswith(".attn.v_bias"):
            params[key] = value
    missing, extra = model.load_state_dict(params, strict=False)
    if set(missing) != {"head.weight", "head.bias"} or extra:
        raise ValueError(f"Unexpected PanDerm Base layout: {missing=}, {extra=}")
    return model


def teacher(kind, path):
    if kind == "panderm_base":
        model = panderm(path)
    else:
        if kind == "panderm":
            model = timm.create_model("vit_base_patch16_224", num_classes=2, init_values=1.0)
        elif kind in {"convnext_small", "convnext_tiny"}:
            model = models.get_model(kind, weights=None, num_classes=2)
        else:
            raise ValueError(f"Unknown teacher architecture: {kind}")
        model.load_state_dict(state(path), strict=True)
    return model.eval().requires_grad_(False)


def encode(net, images):
    """Return features before classification. PanDerm contributes no class scores."""
    if isinstance(net, models.ConvNeXt):
        pooled = net.avgpool(net.features(images))
        return net.classifier[:2](pooled)
    if isinstance(net, models.MobileNetV3):
        return net.avgpool(net.features(images)).flatten(1)
    return net.forward_head(net.forward_features(images), pre_logits=True)
