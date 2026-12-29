import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from derm.data import Lesions, read_image, transform
from derm.grouped import decompose, profile
from derm.losses import objective
from derm.models import digest, encode, state
from derm.train import CounterLoss, setup
from docs.animation.example import EXAMPLE, PHANTOM, TRAINING, calculate, read


def norm(parameters):
    return torch.linalg.vector_norm(torch.stack([p.grad.detach().norm() for p in parameters])).item()


@torch.no_grad()
def describe_teachers(teachers, heads, image):
    expected, _, _ = calculate(read(EXAMPLE))
    stats = []
    for i, net in enumerate(teachers):
        bank = getattr(heads, f"bank_{i}")
        feature = encode(net, image)
        if bank.shape != (6, 768) or feature.shape != (1, 768):
            raise ValueError("Expected the six-anchor prototype")
        raw = F.normalize(feature) @ F.normalize(bank).T
        torch.testing.assert_close(profile(feature, bank)[0], expected[i], atol=5e-6, rtol=0)
        energy = feature.reshape(24, 32).double().square().mean(1).sqrt()
        stats.append({
            "rms_per_32": energy.tolist(),
            "cosines": raw[0].tolist(),
            "mean": raw.mean().item(),
            "centered_norm": (raw - raw.mean()).norm().item(),
        })
    return stats


@torch.no_grad()
def describe_projection(heads, inputs, output):
    vectors, features = inputs
    z = torch.stack([profile(x, getattr(heads, f"bank_{i}")) for i, x in enumerate(features)])
    target = decompose(z, heads.mix)
    projections = heads.projections(vectors.detach()).view(len(vectors), 3, 6)
    active = target.norm(dim=-1) > 1e-5
    pairs = []
    for a, b in combinations(range(3), 2):
        valid = active[:, a] & active[:, b]
        cos2 = F.cosine_similarity(projections[:, a], projections[:, b], eps=1e-6).square()
        pairs.append({"count": int(valid.sum()), "sum_cos2": cos2[valid].sum().item()})
    count = sum(x["count"] for x in pairs)
    expected = .1 * sum(x["sum_cos2"] for x in pairs) / max(1, count)
    torch.testing.assert_close(output["orthogonal"].detach(), torch.tensor(expected), atol=1e-7, rtol=0)
    return {"pairs": pairs, "mean_projection": projections.mean(0).tolist()}


def measure(args):
    reference = read(TRAINING)
    if digest(args.initial) != reference["student_sha256"]:
        raise ValueError("Student initialization differs from the run")
    if [digest(p) for p in args.teachers] != reference["teachers_sha256"]:
        raise ValueError("Teacher checkpoints differ from the run")
    if digest(args.student) != read(PHANTOM.with_suffix(".json"))["checkpoint_sha256"]:
        raise ValueError("Expected the exported prototype student")
    config = reference["grouping"]
    if read(args.config) != config:
        raise ValueError("Use the prototype configuration with six anchors")
    data = Lesions(args.manifest)
    if (len(data), sum(map(len, data.images))) != (reference["lesions"], reference["images"]):
        raise ValueError("The training pool has changed")
    settings = SimpleNamespace(arm="grouped", config=args.config, teachers=args.teachers,
                               student=args.initial, seed=reference["seed"])
    net, heads, teachers, _ = setup(settings, data, torch.device("cpu"))
    x = read_image(PHANTOM, transform(False))[None]
    teacher_trace = describe_teachers(teachers, heads, x)
    params = list(net.parameters()) + list(heads.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
    steps, projection = [], []
    order = hashlib.sha256()

    def observe(module, inputs, output):
        projection.append(describe_projection(module, inputs, output))

    hook = heads.register_forward_hook(observe)
    for history in reference["history"]:
        net.train()
        sums = CounterLoss()
        for images, labels, ids in data.batches(history["epoch"], reference["steps_per_epoch"],
                                               reference["batch"], reference["workers"], reference["seed"]):
            for index in ids.tolist():
                order.update(("|".join(data.keys[index]) + "\n").encode())
            optimizer.zero_grad(set_to_none=True)
            parts = objective("grouped", net, heads, teachers, images, labels)
            loss = sum(parts.values())
            loss.backward()
            if any(p.grad is not None for net_t in teachers for p in net_t.parameters()):
                raise RuntimeError("A frozen teacher received a gradient")
            before = torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True).item()
            after = norm(params)
            optimizer.step()
            sums.add(parts)
            steps.append({
                "update": len(steps) + 1, "epoch": history["epoch"],
                "weighted_losses": {k: float(v.detach()) for k, v in parts.items()},
                "loss": float(loss.detach()), "gradient_norm": before, "clipped_norm": after,
                **projection[-1],
            })
            print("update", len(steps), "loss", steps[-1]["loss"], "gradient", before, after, flush=True)
        for name, value in sums.mean().items():
            torch.testing.assert_close(value, history["terms"][name], atol=1e-6, rtol=1e-5)
    hook.remove()
    if order.hexdigest() != reference["batch_sequence_sha256"]:
        raise ValueError("Training order has changed")
    if len(steps) != 6 or len(projection) != len(steps):
        raise ValueError("Expected six recorded updates")
    exported = state(args.student)
    recovered = net.state_dict()
    torch.testing.assert_close(recovered, exported, atol=1e-6, rtol=1e-5)
    delta = max(float((recovered[k] - exported[k]).abs().max()) for k in exported)
    print("exported", len(exported), "tensors, maximum absolute difference", delta)
    net.load_state_dict(exported, strict=True)
    net.eval()
    with torch.inference_mode():
        features = encode(net, x)
        logits = net.classifier(features)
        torch.testing.assert_close(logits, net(x))
        score = logits.softmax(1)[0, 1].item()
        torch.testing.assert_close(score, read(PHANTOM.with_suffix(".json"))["mel_score"], atol=1e-7, rtol=0)
    return {
        "run": TRAINING.name, "input": PHANTOM.name, "image_sha256": digest(PHANTOM),
        "photos_per_lesion_histogram": dict(sorted(Counter(map(len, data.images)).items())),
        "teachers": teacher_trace, "updates": steps,
        "replay": {"state_tensors": len(exported), "max_abs_difference": delta},
        "student": {"logits": logits[0].tolist(), "mel_score": score,
                    "pooled_rms_per_32": features.view(30, 32).double().square().mean(1).sqrt().tolist(),
                    "channel_means": x.mean((0, 2, 3)).tolist()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay the six archived CPU updates and export batch statistics")
    for flag in ("manifest", "config", "initial", "student", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--teachers", type=Path, nargs=3, required=True)
    args = parser.parse_args()
    result = measure(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
