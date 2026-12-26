import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from .data import Lesions
from .grouped import GroupedHeads
from .losses import DualHeads, objective
from .models import digest, encode, student, teacher


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False


def setup(args, data, device):
    if args.arm == "grouped":
        config = json.loads(args.config.read_text(encoding="utf-8"))
        specs = config["teachers"]
        kinds = [row["kind"] for row in specs]
        if kinds[0] != "convnext_small":
            raise ValueError("The first teacher must supply the task-specific ConvNeXt-Small logits")
    else:
        config = None
        kinds = {"M0": [], "M1": ["convnext_small"]}.get(args.arm, ["convnext_small", "panderm"])
    if len(kinds) != len(args.teachers):
        raise ValueError(f"Expected checkpoints in this order: {kinds}")
    teachers = [teacher(kind, path).to(device) for kind, path in zip(kinds, args.teachers, strict=True)]
    seed_all(args.seed)
    net = student(args.student).to(device)
    if args.arm == "grouped":
        with torch.no_grad():
            anchors = data.anchors(config["anchors"], args.seed).to(device)
            banks = [encode(model, anchors) for model in teachers]
        heads = GroupedHeads(banks, [row["reliability"] for row in specs], [row["groups"] for row in specs])
    else:
        # Same initialization order in all four arms, including the two without feature losses.
        heads = DualHeads()
    return net, heads.to(device), teachers, config


def train(args):
    if min(args.steps, args.epochs) < 1 or args.batch < 2 or args.workers < 0:
        raise ValueError("Expected positive steps and epochs, batch >= 2 and workers >= 0")
    device = torch.device(args.device)
    amp = device.type == "cuda"
    data = Lesions(args.manifest)
    net, heads, teachers, config = setup(args, data, device)
    params = list(net.parameters())
    if args.arm in {"M2", "M3", "grouped"}:
        params.extend(heads.parameters())
    opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=amp, init_scale=128.0, growth_interval=1000)
    history, order = [], hashlib.sha256()
    args.out.mkdir(parents=True, exist_ok=False)
    for epoch in range(1, args.epochs + 1):
        net.train()
        sums = CounterLoss()
        for x, y, indices in data.batches(epoch, args.steps, args.batch, args.workers, args.seed):
            for i in indices.tolist():
                order.update(("|".join(data.keys[i]) + "\n").encode())
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                parts = objective(args.arm, net, heads, teachers, x.to(device), y.to(device))
                loss = sum(parts.values())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training objective")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() < scale:
                raise FloatingPointError("AMP skipped an update")
            sums.add(parts)
        if sums.steps != args.steps:
            raise RuntimeError("Update count changed")
        history.append({"epoch": epoch, "updates": epoch * args.steps, "terms": sums.mean()})
        print(json.dumps(history[-1]), flush=True)

    report = {
        "arm": args.arm, "seed": args.seed, "batch": args.batch, "workers": args.workers,
        "epochs": args.epochs, "steps_per_epoch": args.steps, "device": device.type,
        "lesions": len(data), "mel_lesions": sum(data.labels), "images": sum(map(len, data.images)),
        "student_sha256": digest(args.student), "teachers_sha256": [digest(p) for p in args.teachers],
        "batch_sequence_sha256": order.hexdigest(), "grouping": config, "history": history,
    }
    torch.save({"state_dict": net.cpu().state_dict(), "arm": args.arm}, args.out / "student.pt")
    (args.out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class CounterLoss:
    def __init__(self):
        self.steps = 0
        self.sums = {}

    def add(self, terms):
        self.steps += 1
        for name, value in terms.items():
            self.sums[name] = self.sums.get(name, 0.0) + value.detach()

    def mean(self):
        return {key: float(total / self.steps) for key, total in self.sums.items()}


def main():
    parser = argparse.ArgumentParser(description="Train one paired student arm")
    parser.add_argument("--arm", choices=["M0", "M1", "M2", "M3", "grouped"], required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--student", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, nargs="+", default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/grouped.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cpu")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
