import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torchvision import models


ROOT, OUT = Path("/kaggle/input"), Path("/kaggle/working")
SEEDS = [42, 137, 2027]
ARMS = list("ABCDEPOVRFG")
CONTRASTS = ("E-C", "E-D", "E-P", "E-B", "B-A", "C-B", "D-B", "O-E", "V-E", "R-E", "F-E", "G-F", "G-E")
DEV_SHA = "dcdaa83c1d8c31fb47ea4a08671f4086158a7ccceecde0b4b7a898f64337dccc"
E60 = "e60_mixed_convnext_tiny_seed20261004_state.pt"
E60_SHA = "3c24913eeb2c392c8d4a2ed8645ec0be015f78f9288e015fa6219a38d6f76a42"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def one(name):
    hits = list(ROOT.rglob(name))
    require(len(hits) == 1, f"Expected one {name} found {len(hits)}")
    return hits[0]


def checked(path, expected):
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, f"Checksum: {path.name}")
    return path


def data():
    with checked(one("e51_dev_splits.csv"), DEV_SHA).open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["image_id"])
    meta = json.loads(one("images.json").read_text())
    order = hashlib.sha256("\n".join(r["image_id"] for r in rows).encode()).hexdigest()
    require(order == meta["dev"]["order"] and len(rows) == 6641, "E51 row order mismatch")
    y = np.array([int(r["label"]) for r in rows], dtype=np.int64)
    who = np.array([r["patient_id"] for r in rows])
    split = np.array([r["split"] for r in rows])
    cal, sel = split == "calibrate", split == "select"
    require((cal.sum(), y[cal].sum(), sel.sum(), y[sel].sum()) == (3550, 69, 3091, 53), "E51 partitions")
    require(len(set(who[cal])) == len(set(who[sel])) == 206 and not set(who[cal]) & set(who[sel]),
            "Patient overlap")
    stress_y = np.load(checked(one("stress_labels.npy"), meta["stress"]["labels_sha256"]), allow_pickle=False)
    require(len(stress_y) == 2741 and stress_y.sum() == 534 and set(stress_y) == {0, 1}, "ISIC 2019 labels")
    images = []
    for key, n in [("dev", len(y)), ("stress", len(stress_y))]:
        path = checked(one(key + ".npy"), meta[key]["sha256"])
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        require(array.shape == (n, 224, 224, 3) and array.dtype == np.uint8, "Invalid image format")
        images.append(array)
    return images, cal, sel, y, who[sel], stress_y


def load_network(training, arm, seed):
    if arm == "E60":
        net = models.convnext_tiny(weights=None, num_classes=2)
        state = torch.load(checked(one(E60), E60_SHA), weights_only=True, map_location="cpu")
    else:
        row = training["runs"][SEEDS.index(seed)]["arms"][arm]
        require(len(row["history"]) == 4 and row["steps"] == 960, "Incomplete arm")
        path = checked(one(f"student_{seed}_{arm}.pt"), row["sha256"])
        obj = torch.load(path, weights_only=True, map_location="cpu")
        require((obj["seed"], obj["arm"], obj["steps"]) == (seed, arm, 960), "Model assignment")
        net = models.mobilenet_v3_large(weights=None)
        net.classifier[-1] = nn.Linear(1280, 2)
        state = obj["state_dict"]
    net.load_state_dict(state, strict=True)
    require(sum(p.numel() for p in net.parameters()) == (27821666 if arm == "E60" else 4204594),
            "Unexpected size")
    return net.eval().to(memory_format=torch.channels_last)


@torch.inference_mode()
def predict(images, nets):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    output = []
    for start in range(0, len(images), 64):
        x = torch.from_numpy(images[start:start + 64].copy()).permute(0, 3, 1, 2)
        x = (x.float() / 255 - mean) / std
        logits = torch.stack([net(x) for net in nets], dim=0)
        output.append(logits.float().softmax(dim=2)[:, :, 1].cpu().numpy())
        if start % 1024 == 0:
            print("FP32", len(nets), "models", start + len(x), "/", len(images), flush=True)
    scores = np.concatenate(output, axis=1)
    require(scores.shape == (len(nets), len(images)) and np.isfinite(scores).all(), "Invalid scores")
    return scores


def metrics(y, s, threshold):
    pred = s >= threshold
    tp = int(y[pred].sum())
    # stable sort preserves the ascending image IDs at ties.
    k = len(y) // 2
    top = np.argsort(-s, kind="stable")[:k]
    return dict(auroc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)),
                detected=tp, flagged=int(pred.sum()), false_positive=int(pred.sum()) - tp,
                sensitivity=tp / int(y.sum()), flags_per_100=float(pred.mean() * 100),
                top_half=int(y[top].sum()), meets_goal=bool(tp >= np.ceil(0.9*y.sum()) and pred.sum() <= k))


def summarize(y, cal, sel, stress_y, dev_scores, stress_scores):
    positive = np.sort(dev_scores[cal & (y == 1)])[::-1]
    cut = float(positive[62])
    require((positive >= cut).sum() >= 63 and (positive > cut).sum() < 63, "Calibration error")
    return dict(threshold=cut, dev=metrics(y[sel], dev_scores[sel], cut), stress=metrics(stress_y, stress_scores, cut))


class PatientBootstrap:
    def __init__(self, y, patients):
        self.y = y
        labels, self.group = np.unique(patients, return_inverse=True)
        self.n = len(labels)
        require(self.n == 206 and len(set(patients[y == 1])) == 43, "Unexpected evaluation patients")
        rng = np.random.default_rng(20270102)
        sampled = rng.integers(self.n, size=(2000, self.n))
        self.counts = np.stack([np.bincount(row, minlength=self.n) for row in sampled]).astype(float)
        self.pos, self.neg = self.group[y == 1], self.group[y == 0]
        self.den = ((self.counts @ np.bincount(self.pos, minlength=self.n)) *
                    (self.counts @ np.bincount(self.neg, minlength=self.n)))
        require((self.den > 0).all(), "Single-class patient draw")

    def distribution(self, scores):
        # Collapse the positive-negative comparisons into patient pairs before resampling.
        a = scores[self.y == 1, None]
        b = scores[None, self.y == 0]
        wins = (a > b).astype(float) + 0.5 * (a == b)
        index = self.pos[:, None] * self.n + self.neg[None, :]
        by_pair = np.bincount(index.ravel(), weights=wins.ravel(), minlength=self.n**2).reshape(self.n, self.n)
        values = ((self.counts @ by_pair) * self.counts).sum(axis=1) / self.den
        np.testing.assert_allclose(wins.mean(), roc_auc_score(self.y, scores), rtol=0, atol=1e-12)
        for j in (0, 499, 1999):
            expected = roc_auc_score(self.y, scores, sample_weight=self.counts[j, self.group])
            np.testing.assert_allclose(values[j], expected, rtol=0, atol=1e-12)
        return values


def compare(runs, draws):
    pairs = {}
    for name in CONTRASTS:
        end, start = name.split("-")
        interval = np.quantile(np.mean([d[end] - d[start] for d in draws], axis=0), [0.025, 0.975])
        result = {"patient_95": interval.tolist()}
        for domain in ("dev", "stress"):
            result[domain] = {}
            for metric in ("auroc", "ap", "detected", "flagged", "top_half"):
                delta = [run[end][domain][metric] - run[start][domain][metric] for run in runs]
                result[domain][metric] = dict(delta=delta, mean=float(np.mean(delta)))
        d = result["dev"]["auroc"]["delta"]
        result["consistent_gain"] = bool(min(d) > 0 and interval[0] > 0)
        result["consistent_loss"] = bool(max(d) < 0 and interval[1] < 0)
        pairs[name] = result
    return pairs


def changes(y, cal, sel, predictions, runs):
    result = {}
    for i, seed in enumerate(SEEDS):
        flags, ranks = {}, {}
        for arm in ARMS:
            score = predictions[f"{arm}_{seed}"][:len(y)]
            threshold = runs[i][arm]["threshold"]
            # Reconstruct both decisions independently from the complete score vector.
            np.testing.assert_equal(np.partition(score[cal & (y == 1)], 6)[6], threshold)
            flags[arm] = score[sel] >= threshold
            ranks[arm] = np.zeros(sel.sum(), dtype=bool)
            ranks[arm][np.lexsort((np.flatnonzero(sel), -score[sel]))[:1545]] = True
            require(int(y[sel][ranks[arm]].sum()) == runs[i][arm]["dev"]["top_half"], "Rank mismatch")
        paired = {}
        for pair in CONTRASTS:
            end, start = pair.split("-")
            paired[pair] = {}
            for key, decisions, label in (("mel", flags, 1), ("false_positive", flags, 0), ("top_mel", ranks, 1)):
                a, b = decisions[start], decisions[end]
                mask = y[sel] == label
                paired[pair][key] = dict(gained=int((~a & b & mask).sum()), lost=int((a & ~b & mask).sum()))
        result[str(seed)] = paired
    return result


def effect_plot(pairs):
    labels = {
        "E-C": "Grouped vs individual",
        "E-D": "Grouped vs shared only",
        "E-P": "Original vs permuted groups",
        "E-B": "Grouped vs E60 logits only",
        "B-A": "E60 logits vs labels only",
        "O-E": "All pairs orthogonal",
        "V-E": "Private pair orthogonal",
        "R-E": "Match target correlations",
        "F-E": "Adaptive vs fixed groups",
        "G-F": "Correlation loss, adaptive",
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "font.size": 11})
    fig, ax = plt.subplots(figsize=(12.2, 6.6))
    fig.subplots_adjust(left=0.318, right=0.735, top=0.83, bottom=0.15)
    fig.text(0.035, 0.935, "Does grouping help the student rank images?", fontsize=19,
             fontweight="bold", color="#122c4b")
    fig.text(0.035, 0.887, "ISIC 2020 development split   /   206 patients   /   3,091 images   /   53 MEL",
             color="#405873", fontsize=11)
    ax.axvline(0, color="#586b81", lw=1.2, zorder=1)
    ax.axhspan(-0.48, 0.48, facecolor="#ecf6fc", zorder=0)
    for i, name in enumerate(labels):
        row = pairs[name]
        avg = row["dev"]["auroc"]["mean"]
        low, high = row["patient_95"]
        color = "#0051a5" if i == 0 else "#176c72"
        ax.hlines(i, low, high, color=color, lw=2, zorder=2)
        ax.scatter([avg], [i], color=color, s=55, zorder=3)
        ax.text(1.032, i, f"{avg:+.4f}   [{low:+.4f}, {high:+.4f}]", va="center",
                transform=ax.get_yaxis_transform(), fontsize=10.5, color="#122c4b",
                fontweight="bold" if i == 0 else "normal")
    ax.set_yticks(range(len(labels)), [f"{k}    {v}" for k, v in labels.items()])
    ax.set_ylim(len(labels)-0.48, -0.52)
    ax.set_xlabel("Difference in AUROC  (first arm minus second)", labelpad=8)
    ax.grid(axis="x", alpha=0.25)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    ax.text(1.032, 1.03, "Mean     [95% interval]", transform=ax.transAxes, color="#405873")
    fig.text(0.035, 0.022, "Seed-wise differences averaged over three runs. Intervals use 2,000 paired patient resamples.",
             fontsize=10, color="#405873")
    fig.canvas.draw()
    boxes = [t.get_window_extent() for t in [*ax.texts, *ax.get_yticklabels(), *fig.texts]]
    require(not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i+1:]), "Overlapping plot labels")
    fig.savefig(OUT / "e60-effects.svg", metadata={"Date": None}, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def aggregate(runs):
    result = {}
    for arm in ARMS:
        result[arm] = {}
        for domain in ("dev", "stress"):
            rows = [run[arm][domain] for run in runs]
            result[arm][domain] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "meets_goal"}
            result[arm][domain]["seeds_meeting_goal"] = sum(int(r["meets_goal"]) for r in rows)
    return result


def main():
    require(ROOT.is_dir() and OUT.is_dir(), "Kaggle required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    print("Kaggle CPU FP32", torch.__version__, flush=True)
    training = json.loads(one("training.json").read_text())
    require(training["seeds"] == SEEDS and training["arms"] == ARMS and training["weights"][E60] == E60_SHA
            and training["protocol"] == "G3-E60" and training["references"] == 32, "Training protocol")
    require([r["seed"] for r in training["runs"]] == SEEDS and
            len({r["sample_order"] for r in training["runs"]}) == 3, "Training seeds")
    images, cal, sel, y, patients, stress_y = data()
    boot = PatientBootstrap(y[sel], patients)
    runs, draws, predictions = [], [], {}
    ref = [load_network(training, "E60", None)]
    dev_ref, stress_ref = [predict(x, ref)[0] for x in images]
    teacher = summarize(y, cal, sel, stress_y, dev_ref, stress_ref)
    require(abs(teacher["dev"]["auroc"] - 0.9119548610679816) < 0.002, "E60 reference mismatch")
    print("E60", teacher, flush=True)
    del ref
    predictions["E60"] = np.concatenate((dev_ref, stress_ref))
    for seed in SEEDS:
        nets = [load_network(training, name, seed) for name in ARMS]
        dev, stress = [predict(x, nets) for x in images]
        del nets
        run, distributions = {}, {}
        for arm, scores, other in zip(ARMS, dev, stress, strict=True):
            run[arm] = summarize(y, cal, sel, stress_y, scores, other)
            distributions[arm] = boot.distribution(scores[sel])
            predictions[f"{arm}_{seed}"] = np.concatenate((scores, other))
        runs.append(run)
        draws.append(distributions)
        print("EVALUATED", seed, len(run), flush=True)
    pairs = compare(runs, draws)
    report = dict(protocol="G3-E60", inference="Kaggle CPU FP32", seeds=SEEDS, arms=ARMS, primary="E-C",
                  calibration=dict(images=3550, mel=69, patients=206, required=63),
                  dev=dict(images=3091, mel=53, patients=206, mel_patients=43, capacity=1545),
                  stress=dict(images=2741, mel=534, patients_known=False),
                  bootstrap=dict(replicates=2000, unit="patient", seed=20270102, fixed_models=True),
                  teacher=teacher, runs=runs, means=aggregate(runs), contrasts=pairs,
                  paired=changes(y, cal, sel, predictions, runs))
    np.savez_compressed(OUT / "private_scores.npz", **predictions)
    (OUT / "e60-ablation.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    effect_plot(pairs)
    print("COMPLETE", pairs["E-C"], flush=True)


if __name__ == "__main__":
    main()
