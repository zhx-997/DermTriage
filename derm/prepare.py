"""Prepare binary MobileNet/ConvNeXt checkpoints or adapt the PanDerm Base encoder."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models, transforms as T

from .data import Lesions
from .models import panderm
from .train import seed_all


def stages(model, kind, epochs):
    if kind == "panderm":
        model.requires_grad_(False)
        model.head.requires_grad_(True)
        yield 1, [{"params": model.head.parameters(), "lr": 1e-3}]
        blocks = model.blocks[-4:]
        blocks.requires_grad_(True)
        yield epochs, [
            {"params": blocks.parameters(), "lr": 2e-5},
            {"params": model.head.parameters(), "lr": 2e-4},
        ]
    else:
        yield epochs, [
            {"params": model.features.parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 5e-4},
        ]


def prepare(args):
    if args.epochs < 1 or args.batch < 2 or args.steps < 1:
        raise ValueError("Expected positive epochs and steps, batch >= 2")
    seed_all(20260930)
    data = Lesions(args.manifest)
    device = torch.device(args.device)
    if args.kind == "panderm":
        if args.base is None:
            raise ValueError("Supply the original PanDerm Base encoder with --base")
        model = panderm(args.base)
        data.augment = T.Compose([
            T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
            T.RandomRotation(15), T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
    else:
        if args.base is not None:
            raise ValueError("--base is only for PanDerm")
        model = models.get_model(args.kind, weights=models.get_model_weights(args.kind).DEFAULT)
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 2)
    model.to(device).train()
    batches = DataLoader(data, batch_size=args.batch, shuffle=True, drop_last=True, num_workers=args.workers)
    if len(batches) < args.steps:
        raise ValueError("Not enough lesions for the requested steps without replacement")
    args.out.mkdir(parents=True, exist_ok=False)
    class_weights = torch.tensor([1.0, 2.0], device=device)
    for n_epochs, groups in stages(model, args.kind, args.epochs):
        optimizer = torch.optim.AdamW(groups, weight_decay=0.05)
        for _ in range(n_epochs):
            running = 0.0
            for step, (image, label, _) in enumerate(batches, 1):
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(image.to(device)), label.to(device), weight=class_weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                running += loss.detach().item()
                if step == args.steps:
                    break
            print(f"updates={step} mean_loss={running / step:.6f}", flush=True)
    torch.save({"state_dict": model.cpu().state_dict()}, args.out / "model.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--kind", required=True,
                        choices=["panderm", "mobilenet_v3_large", "convnext_small", "convnext_tiny"])
    parser.add_argument("--base", type=Path)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())
