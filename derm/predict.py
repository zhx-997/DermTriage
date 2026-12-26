import argparse
import json
from pathlib import Path

import torch

from .data import read_image, transform
from .models import student


@torch.inference_mode()
def predict(checkpoint, image):
    net = student(checkpoint).eval()
    x = read_image(image, transform(False)).unsqueeze(0)
    score = net(x).softmax(dim=1)[0, 1].item()
    if not 0 <= score <= 1:
        raise FloatingPointError("Invalid score")
    return {"mel_score": score, "use": "Research only. Uncalibrated model score."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score one image with the student on CPU")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    print(json.dumps(predict(args.checkpoint, args.image)))
