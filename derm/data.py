import csv
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T


def transform(augment):
    ops = [T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)]
    if augment:
        ops.extend([T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.1, 0.1, 0.1)])
    return T.Compose(ops + [
        T.ToTensor(),
        T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


def read_image(path, preprocess):
    with Image.open(path) as image:
        return preprocess(image.convert("RGB"))


def seed_worker(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


class Lesions(Dataset):
    def __init__(self, manifest):
        manifest = Path(manifest)
        paths, labels, seen = {}, {}, set()
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                key = (row["source"].strip(), row["lesion_id"].strip())
                path = (manifest.parent / row["path"]).resolve(strict=True)
                label = int(row["label"])
                if not all(key) or row["split"] != "train" or not path.is_file():
                    raise ValueError("Expected a training-only manifest with source and lesion IDs")
                if path in seen or label not in (0, 1) or labels.get(key, label) != label:
                    raise ValueError("Duplicate path, invalid label or inconsistent lesion labels")
                paths.setdefault(key, []).append(path)
                labels[key] = label
                seen.add(path)
        if set(labels.values()) != {0, 1}:
            raise ValueError("Both classes are required in the training pool")
        self.keys = sorted(paths)
        self.images = [paths[key] for key in self.keys]
        self.labels = [labels[key] for key in self.keys]
        counts = Counter((src, labels[src, lesion]) for src, lesion in self.keys)
        self.weights = [counts[src, labels[src, lesion]] ** -0.5 for src, lesion in self.keys]
        self.augment = transform(True)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        path = random.choice(self.images[index])
        return read_image(path, self.augment), self.labels[index], index

    def anchors(self, size, seed):
        indices = random.Random(seed).sample(range(len(self)), size)
        preprocess = transform(False)
        return torch.stack([read_image(self.images[i][0], preprocess) for i in indices])

    def batches(self, epoch, steps, batch, workers, seed):
        sampler = WeightedRandomSampler(
            self.weights, steps * batch, replacement=True,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        return DataLoader(
            self, batch_size=batch, sampler=sampler, num_workers=workers,
            worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(seed + 90000 + epoch),
        )
