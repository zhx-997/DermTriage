import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from derm.data import Lesions, read_image, transform
from derm.models import digest, student
from derm.predict import predict


@torch.inference_mode()
def summarize(net, images):
    features = []
    y = images
    for i, layer in enumerate(net.features):
        y = layer(y)
        if i in (1, 3, 6, 12, 16):
            _, c, h, w = y.shape
            if h != w or h % 7:
                raise ValueError("Expected square feature maps divisible by seven")
            energy = y.double().square().mean((0, 1))
            rms = F.avg_pool2d(energy[None, None], h // 7).squeeze().sqrt()
            if not torch.isfinite(rms).all() or rms.max() <= 0:
                raise ValueError("Invalid feature energy")
            response = (rms / rms.max() * 100).round().int().tolist()
            features.append({"index": i, "width": w, "channels": c, "response": response})

    logits = net.classifier(net.avgpool(y).flatten(1))
    torch.testing.assert_close(logits, net(images))
    if len(features) != 5 or logits.shape != (len(images), 2):
        raise ValueError("Unexpected network layout")
    return features, logits


def main():
    parser = argparse.ArgumentParser(description="Export 7 x 7 spatial RMS summaries for the two animations")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="Small training set used for the grouped prototype")
    group.add_argument("--phantom", type=Path, help="Rendered silicone phantom for the workstation")
    args = parser.parse_args()
    if torch.load(args.checkpoint, weights_only=True, map_location="cpu")["arm"] != "grouped":
        raise ValueError("Expected a grouped student")
    if args.manifest:
        data = Lesions(args.manifest)
        paths = [path for lesion in data.images for path in lesion]
        report = json.loads((args.checkpoint.parent / "metrics.json").read_text(encoding="utf-8"))
        if (report["arm"], report["images"], report["lesions"]) != ("grouped", len(paths), len(data)):
            raise ValueError("Training set size differs from the checkpoint report")
        source = "grouped_training.json"
    else:
        paths = [args.phantom]
        source = "phantom.png"
    images = torch.stack([read_image(path, transform(False)) for path in paths])
    features, logits = summarize(student(args.checkpoint).eval(), images)
    summary = {
        "source": source,
        "model": "MobileNetV3-Large",
        "images": len(paths),
        "transform": "RGB 224 x 224, ImageNet normalization, no augmentation",
        "measure": "RMS over all images, channels and pixels in each of 7 x 7 spatial bins. "
                   "Values are rounded to percent of each layer's maximum.",
        "features": features,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    if args.phantom:
        prediction = predict(args.checkpoint, args.phantom)
        score = prediction["mel_score"]
        torch.testing.assert_close(logits.softmax(1)[0, 1], torch.tensor(score))
        summary.update(prediction, image_sha256=digest(args.phantom),
                       checkpoint_sha256=digest(args.checkpoint))
        print(json.dumps(prediction))
    name = "phantom.json" if args.phantom else "student_spatial_rms.json"
    (args.out / name).write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
