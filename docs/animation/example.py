import argparse
import hashlib
import json
from pathlib import Path

import torch

from derm.grouped import decompose, profile, routing


ROOT = Path(__file__).resolve().parents[2]
TRAINING = ROOT / "results/grouped_training.json"
PHANTOM = ROOT / "docs/application/phantom.png"
EXAMPLE = ROOT / "docs/animation/phantom_profiles.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@torch.inference_mode()
def measure(manifest, weights):
    from derm.data import Lesions, read_image, transform
    from derm.models import encode, teacher

    run = read(TRAINING)
    data = Lesions(manifest)
    if (len(data), sum(map(len, data.images))) != (run["lesions"], run["images"]):
        raise ValueError("The manifest must match the grouped run")
    bank = data.anchors(run["grouping"]["anchors"], run["seed"])
    sample = read_image(PHANTOM, transform(False)).unsqueeze(0)
    if sha256(PHANTOM) != read(PHANTOM.with_suffix(".json"))["image_sha256"]:
        raise ValueError("Phantom image differs from the workstation input")
    vectors = []
    for spec, path, expected in zip(run["grouping"]["teachers"], weights, run["teachers_sha256"], strict=True):
        if sha256(path) != expected:
            raise ValueError(f"Unexpected checkpoint for {spec['kind']}")
        net = teacher(spec["kind"], path)
        features = encode(net, sample)
        references = encode(net, bank)
        vector = profile(features, references)
        vectors.append(vector[0].tolist())
        del net
    return {
        "input": "phantom.png",
        "image_sha256": sha256(PHANTOM),
        "run": "grouped_training.json",
        "teacher_order": [s["kind"] for s in run["grouping"]["teachers"]],
        "profiles": vectors,
    }


def calculate(record):
    config = read(TRAINING)["grouping"]
    specs = config["teachers"]
    if record["input"] != PHANTOM.name or record["image_sha256"] != sha256(PHANTOM) or record["run"] != TRAINING.name:
        raise ValueError("Example image or training run has changed")
    if record["teacher_order"] != [t["kind"] for t in specs]:
        raise ValueError("Teacher order differs from the training configuration")
    z = torch.tensor(record["profiles"], dtype=torch.float32)
    if z.shape != (len(specs), config["anchors"]) or not torch.isfinite(z).all():
        raise ValueError("Expected one finite similarity vector per teacher")
    if (z.mean(dim=1).abs() > 1e-5).any() or ((z.norm(dim=1) - 1).abs() > 1e-5).any():
        raise ValueError("Expected centered unit profiles for the phantom example")
    mix = routing([s["reliability"] for s in specs], [s["groups"] for s in specs])
    targets = decompose(z[:, None, :], mix)[0]
    means = mix[1:] @ z
    return z, means, targets


def main():
    parser = argparse.ArgumentParser(description="Reproduce grouped training targets for the rendered phantom")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--teachers", type=Path, nargs=3)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if any([args.manifest, args.teachers, args.out]):
        if not all([args.manifest, args.teachers, args.out]):
            parser.error("Supply --manifest, --teachers and --out together for a new measurement")
        sample = measure(args.manifest, args.teachers)
    else:
        sample = read(EXAMPLE)
    z, means, targets = calculate(sample)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(sample, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print("anchor      z1       z2       z3        c       m1       m2       p1       p2")
    table = torch.cat([z, targets[:1], means, targets[1:]])
    for column, values in enumerate(table.T, 1):
        print(f"a{column:<5}", " ".join(f"{v:8.4f}" for v in values))
    print(f"p1 dot p2 = {targets[1].dot(targets[2]).item():.8g}")


if __name__ == "__main__":
    main()
