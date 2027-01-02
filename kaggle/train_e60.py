import copy
import csv
import hashlib
import io
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import timm
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms as T


ROOT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
SEEDS = (42, 137, 2027)
ARMS = ("A", "B", "C", "D", "E", "P", "O", "V", "R", "F", "G")
EPOCHS, STEPS, BATCH, NREF = 4, 240, 16, 32
PRIOR = ((0.9, 0.1), (0.8, 0.2), (0.1, 0.9))
CHECKPOINTS = {
    "best_multisource_mobilenet_v3.pt": "804b9514d53f1eee9d13b952c865ef1e18443ac1e8d592ec50bf6b044b8f79c3",
    "sm_convnext_small_last.pt": "2cc97cc221f4efbcd2e97c441f84d9d3b88b9a757b4999de0561fd8108817ad9",
    "e60_mixed_convnext_tiny_seed20261004_state.pt": "3c24913eeb2c392c8d4a2ed8645ec0be015f78f9288e015fa6219a38d6f76a42",
    "panderm_last4blocks_last.pt": "dee1bd198ca424641e6696b333d6bcadd8d63f8082b7a75e67acde76ec01947c",
}
MANIFESTS = {
    "e60_training_image_manifest.csv": "dc8ddaa4d63fcc67b441c3c511e252e2138a67222261a88bd778f64ab51c5754",
    "isic2020_train_only.csv": "30c1911e903eefec8e33369c2f2b5c9b10fe850af003098ea471c8b5d4ee1802",
    "e51_dev_splits.csv": "dcdaa83c1d8c31fb47ea4a08671f4086158a7ccceecde0b4b7a898f64337dccc",
    "e51_dev_image_download_manifest.csv": "e2d08db94a3ccb2b712506dcf86425c5feb34fb6ea14812004a88f4b316396ea",
}
STRATA = {("BCN", 0): 2504, ("BCN", 1): 426, ("HAM", 0): 4798, ("HAM", 1): 430,
          ("ISIC2020", 0): 19244, ("ISIC2020", 1): 348}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs():
    names = MANIFESTS | CHECKPOINTS
    dirs = {"skin-cancer-mnist-ham10000", "bcn20000", "isic2020_train_images"}
    hits = defaultdict(list)
    for item in ROOT.rglob("*"):
        if item.name in names or item.name in dirs:
            hits[item.name].append(item)
    paths = {}
    for name in sorted(set(names) | dirs):
        require(len(hits[name]) == 1, f"Expected one {name}, got {len(hits[name])}")
        path = hits[name][0]
        if name in names:
            require(digest(path) == names[name], f"Checksum mismatch: {name}")
        paths[name] = path
        print("VERIFIED", name, flush=True)
    return paths


def load_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validated_rows(paths):
    pool, original, dev, files = [load_rows(paths[name]) for name in MANIFESTS]
    require([len(x) for x in (pool, original, dev, files)] == [36305, 19883, 6641, 6641], "Input size")
    require({r["split"] for r in original} == {"train"}, "Unexpected training partition")
    require({r["split"] for r in dev} == {"calibrate", "select"}, "Unexpected development partition")
    train_people = {r["patient_id"] for r in original}
    dev_people = {r["patient_id"] for r in dev}
    require(len(train_people) == 1234 and len(dev_people) == 412 and not train_people & dev_people,
            "Patient intersection")
    ids = {r["image_id"] for r in dev}
    require(len(ids) == 6641 and ids == {r["image_id"] for r in files}, "E51 image alignment")
    require(ids.isdisjoint(r["image_id"] for r in pool), "Train/dev image overlap")
    require({r["sha256"] for r in files}.isdisjoint(r["file_sha256"] for r in pool), "Train/dev byte overlap")
    for field in ("image_id", "file_sha256", "pixel_sha256"):
        require(len({r[field] for r in pool}) == len(pool), f"Duplicate training {field}")
    labels = {r["image_id"]: r["label"] for r in original}
    require(all(labels[r["image_id"]] == r["label"] for r in pool if r["source"] == "ISIC2020"),
            "Training label conflict")
    return pool


def index_images(root, ids):
    by_id = {}
    for p in sorted(root.rglob("*")):
        iid = p.stem.upper()
        if iid not in ids or p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        if iid in by_id:
            require(digest(by_id[iid]) == digest(p), "Conflicting duplicate image")
        by_id[iid] = p
    require(by_id.keys() == ids, f"Missing training images in {root.name}: {len(ids - by_id.keys())}")
    return by_id


def preprocess(training):
    ops = [T.Resize((224, 224), interpolation=T.InterpolationMode.BILINEAR)]
    if training:
        ops += [T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.ColorJitter(0.1, 0.1, 0.1)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


class Pool(Dataset):
    def __init__(self, paths):
        self.rows = validated_rows(paths)
        roots = {"BCN": "bcn20000", "HAM": "skin-cancer-mnist-ham10000", "ISIC2020": "isic2020_train_images"}
        self.files = {s: index_images(paths[root], {r["image_id"] for r in self.rows if r["source"] == s})
                      for s, root in roots.items()}
        groups = defaultdict(list)
        for i, r in enumerate(self.rows):
            groups[(r["source"], r["lesion_id"])].append(i)
        self.groups, self.strata, self.weights = [], defaultdict(list), []
        for key, ids in sorted(groups.items()):
            label, = {int(self.rows[i]["label"]) for i in ids}
            s = (key[0], label)
            self.strata[s].append(len(self.groups))
            self.groups.append(ids)
            self.weights.append(STRATA[s] ** -0.5)
        require({s: len(v) for s, v in self.strata.items()} == STRATA, "Wrong source or class balance")
        self.transform = preprocess(True)

    def __len__(self):
        return len(self.groups)

    def read(self, i, transform):
        r = self.rows[i]
        data = self.files[r["source"]][r["image_id"]].read_bytes()
        require(hashlib.sha256(data).hexdigest() == r["file_sha256"], "Training image bytes changed")
        with Image.open(io.BytesIO(data)) as image:
            return transform(image.convert("RGB"))

    def __getitem__(self, index):
        i = random.choice(self.groups[index])
        return self.read(i, self.transform), int(self.rows[i]["label"]), i

    def references(self):
        # 固定参照集。每个来源各取相同数量的正类和负类病灶。
        rng = random.Random(20261231)
        refs = []
        for key in sorted(STRATA):
            size = 6 if key[0] == "ISIC2020" else 5
            refs += [rng.choice(self.groups[j]) for j in rng.sample(self.strata[key], size)]
        require(len(set(refs)) == NREF, "Reference set")
        images = torch.stack([self.read(i, preprocess(False)) for i in refs])
        return images.cuda(), hashlib.sha256(json.dumps(refs).encode()).hexdigest()

    def batches(self, seed):
        sample = WeightedRandomSampler(self.weights, EPOCHS * STEPS * BATCH, replacement=True,
                                       generator=torch.Generator().manual_seed(seed))
        return DataLoader(self, batch_size=BATCH, sampler=sample, num_workers=3, pin_memory=True,
                          generator=torch.Generator().manual_seed(seed + 90000))


def networks(paths):
    student = models.mobilenet_v3_large(weights=None)
    student.classifier[-1] = nn.Linear(1280, 2)
    small = models.convnext_small(weights=None, num_classes=2)
    tiny = models.convnext_tiny(weights=None, num_classes=2)
    vit = timm.create_model("vit_base_patch16_224", pretrained=False, num_classes=2, init_values=1.0)
    for net, name in zip((student, small, tiny, vit), CHECKPOINTS, strict=True):
        state = torch.load(paths[name], map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("state_dict", state), strict=True)
        del state
    require(sum(p.numel() for p in student.parameters()) == 4204594, "Unexpected student size")
    return student, [net.eval().requires_grad_(False).cuda() for net in (small, tiny, vit)]


@torch.no_grad()
def encode(teachers, x):
    small, e60, vit = teachers
    with torch.autocast("cuda", dtype=torch.float16):
        a = small.classifier[:2](small.avgpool(small.features(x)))
        b = e60.classifier[:2](e60.avgpool(e60.features(x)))
        c = vit.forward_head(vit.forward_features(x), pre_logits=True)
        scores = e60.classifier[2](b)
    return torch.stack((a, b, c), dim=1).float(), scores.float()


def group(z, q):
    mix = q / q.sum(dim=1, keepdim=True)
    centers = mix.transpose(1, 2) @ z
    common = z.mean(dim=1, keepdim=True)
    return centers, torch.cat((common, (centers - common).relu()), dim=1)


def similarity(x):
    unit = F.normalize(x, dim=-1, eps=1e-6)
    return unit @ unit.transpose(1, 2)


@torch.no_grad()
def targets(features, banks, prior):
    affinities = torch.einsum("btd,atd->bta", F.normalize(features, dim=-1), banks)
    z = F.normalize(affinities - affinities.mean(dim=-1, keepdim=True), dim=-1, eps=1e-6)
    q = prior.expand(len(z), -1, -1)
    centers, fixed = group(z, q)
    _, permuted = group(z, q.flip(1))
    alignment = F.normalize(z, dim=-1) @ F.normalize(centers, dim=-1).transpose(1, 2)
    adaptive_q = (q.log() + alignment).softmax(dim=-1)
    _, adaptive = group(z, adaptive_q)
    stats = torch.stack(((adaptive_q - q).abs().mean(), similarity(fixed)[:, 0, 1:].abs().mean(),
                         fixed[:, 1:].norm(dim=-1).mean(), adaptive[:, 1:].norm(dim=-1).mean()))
    return dict(C=z, D=fixed, E=fixed, P=permuted, O=fixed, V=fixed, R=fixed, F=adaptive, G=adaptive), stats


def objective(arm, logits, labels, soft, projected, target):
    ce = 0.2 * F.cross_entropy(logits, labels)
    zero = ce.new_zeros(())
    kd = zero if arm == "A" else 3.6 * F.kl_div(F.log_softmax(logits / 3, dim=1), soft, reduction="batchmean")
    shared, private, relation = zero, zero, zero
    if arm not in ("A", "B"):
        errors = (projected - target).square().sum(dim=-1)
        if arm == "C":
            private = 0.3 * errors.mean()
        else:
            shared = 0.2 * errors[:, 0].mean()
            if arm != "D":
                private = 0.1 * errors[:, 1:].mean()
        if arm in ("O", "V", "R", "G"):
            active = target.norm(dim=-1) > 1e-5
            pairs = (active[:, :, None] & active[:, None, :]).triu(diagonal=1)
            if arm == "V":
                pairs[:, 0] = False
            delta = similarity(projected)
            if arm in ("R", "G"):
                delta = delta - similarity(target)
            relation = 0.1 * (delta.square() * pairs).sum() / pairs.sum().clamp_min(1)
    return torch.stack((ce, kd, shared, private, relation))


class StudentArm:
    def __init__(self, arm, base, head):
        self.name = arm
        self.model = copy.deepcopy(base).cuda().train()
        self.head = None if arm in ("A", "B") else copy.deepcopy(head).cuda()
        self.params = list(self.model.parameters())
        if self.head is not None:
            self.params.extend(self.head.parameters())
        self.opt = torch.optim.AdamW(self.params, lr=1e-4, weight_decay=1e-4, fused=True)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=16, growth_interval=2000)
        self.totals = torch.zeros(7, device="cuda")
        self.history = []
        self.steps = 0

    def update(self, x, y, soft, supervision, rng):
        self.opt.zero_grad(set_to_none=True)
        # 每组从同一 CUDA 随机状态计算 dropout，传入同一个增强批次。
        torch.cuda.set_rng_state(rng)
        with torch.autocast("cuda", dtype=torch.float16):
            pooled = self.model.avgpool(self.model.features(x)).flatten(1)
            logits = self.model.classifier(pooled).float()
        projected = None
        if self.head is not None:
            projected = self.head(pooled.float()).reshape(len(x), 3, NREF)
        parts = objective(self.name, logits, y, soft, projected, supervision.get(self.name))
        self.scaler.scale(parts.sum()).backward()
        self.scaler.unscale_(self.opt)
        norm = nn.utils.clip_grad_norm_(self.params, 5.0, error_if_nonfinite=True)
        self.scaler.step(self.opt)
        self.scaler.update()
        self.steps += 1
        self.totals[:5] += parts.detach()
        self.totals[5] += norm
        self.totals[6] += (norm > 5).float()
        if self.steps % STEPS == 0:
            require(torch.isfinite(self.totals).all() and self.scaler.get_scale() == 16, "Invalid training step")
            self.history.append((self.totals / STEPS).tolist())
            self.totals.zero_()
        return logits.detach()

    def export(self, seed):
        require(self.steps == EPOCHS * STEPS and len(self.history) == EPOCHS, "Incomplete training")
        counts = {int(self.opt.state[p]["step"].item()) for p in self.params}
        require(counts == {self.steps}, f"Skipped update: {counts}")
        state = self.model.cpu().state_dict()
        require(all(torch.isfinite(t).all() for t in state.values()), "Non-finite checkpoint")
        path = OUT / f"student_{seed}_{self.name}.pt"
        torch.save(dict(state_dict=state, arm=self.name, seed=seed, steps=self.steps), path)
        restored = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
        require(state.keys() == restored.keys() and all(torch.equal(v, restored[k]) for k, v in state.items()),
                "Saved weights are not identical")
        return dict(steps=self.steps, history=self.history, sha256=digest(path))


def paired_run(seed, data, base, teachers, banks):
    torch.manual_seed(seed)
    head = nn.Linear(960, 3 * NREF)
    arms = [StudentArm(a, base, head) for a in ARMS]
    order, pixels = hashlib.sha256(), hashlib.sha256()
    prior = torch.tensor(PRIOR, device="cuda")
    history, summary = [], torch.zeros(4, device="cuda")
    start = time.monotonic()
    for step, (x, y, indices) in enumerate(data.batches(seed), 1):
        order.update(indices.numpy().tobytes())
        if (step - 1) % STEPS == 0:
            pixels.update(x.numpy().tobytes())
        x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
        features, teacher_logits = encode(teachers, x)
        soft = (teacher_logits / 3).softmax(dim=1)
        supervision, stats = targets(features, banks, prior)
        summary += stats
        if step == 1:
            z = supervision["C"].double()
            a, b, c = z.unbind(dim=1)
            mean = (a + b + c) / 3
            group1 = ((9*a + 8*b + c) / 18 - mean).relu()
            group2 = ((a + 2*b + 9*c) / 12 - mean).relu()
            expected = torch.stack((mean, group1, group2), dim=1)
            torch.testing.assert_close(supervision["E"].double(), expected, atol=2e-6, rtol=1e-5)
            require(stats[0] > 0 and not torch.equal(supervision["P"], supervision["E"]), "Degenerate routing")
        rng = torch.cuda.get_rng_state()
        for i, arm in enumerate(arms):
            logits = arm.update(x, y, soft, supervision, rng)
            if step == 1:
                if i == 0:
                    first = logits
                torch.testing.assert_close(logits, first, rtol=0, atol=0)
        if step % STEPS == 0:
            history.append((summary / STEPS).tolist())
            summary.zero_()
        if step == 1 or step % 60 == 0:
            print("TRAIN", seed, step, "arms", len(arms), "seconds", round(time.monotonic() - start, 1), flush=True)
    outputs = {a.name: a.export(seed) for a in arms}
    require(len(outputs) == len(ARMS), "Missing arm")
    return dict(seed=seed, sample_order=order.hexdigest(), first_batches=pixels.hexdigest(),
                routing=history, arms=outputs, seconds=time.monotonic() - start)


def main():
    require(ROOT.is_dir() and OUT.is_dir() and torch.cuda.is_available(), "Kaggle GPU required")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    print("G3", torch.cuda.get_device_name(0), torch.__version__, flush=True)
    paths = inputs()
    data = Pool(paths)
    base, teachers = networks(paths)
    refs, reference_hash = data.references()
    features, logits = encode(teachers, refs)
    require(features.shape == (NREF, 3, 768) and torch.isfinite(features).all(), "Reference features")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        torch.testing.assert_close(logits, teachers[1](refs).float(), rtol=1e-4, atol=1e-4)
    banks = F.normalize(features, dim=-1)
    print("READY", len(data), "lesions", len(data.rows), "images", flush=True)
    report = dict(protocol="G3-E60", seeds=SEEDS, arms=ARMS, batch=BATCH, steps=STEPS, epochs=EPOCHS,
                  references=NREF, reference_hash=reference_hash, prior=PRIOR, weights=CHECKPOINTS,
                  train_images=len(data.rows), lesions=len(data), manifests=MANIFESTS, device=torch.cuda.get_device_name(0),
                  versions=dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__), timm=timm.__version__),
                  history_columns=["ce", "kd", "shared", "feature_or_private", "relation", "gradient_norm", "clip_rate"],
                  routing_columns=["mean_abs_q_change", "abs_common_private_cos", "fixed_norm", "adaptive_norm"],
                  runs=[])
    for seed in SEEDS:
        result = paired_run(seed, data, base, teachers, banks)
        report["runs"].append(result)
        (OUT / f"run_{seed}.json").write_text(json.dumps(result, allow_nan=False))
        print("SEED_COMPLETE", seed, flush=True)
    require(len({r["sample_order"] for r in report["runs"]}) == len(SEEDS), "Seeds share sample sequence")
    (OUT / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("TRAINING_COMPLETE", len(SEEDS) * len(ARMS), flush=True)


if __name__ == "__main__":
    main()
