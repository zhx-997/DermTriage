import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/kaggle/input")
OUT = Path("/kaggle/working")
SEEDS = [42, 137, 2027]
ARMS = list("ABCDEPOVRFG")


def require(value, message):
    if not value:
        raise ValueError(message)


def find(name):
    path, = ROOT.rglob(name)
    return path


def rows(name):
    with find(name).open(encoding="utf-8-sig", newline="") as f:
        return sorted(csv.DictReader(f), key=lambda r: r["image_id"])


def top_half(scores):
    order = sorted(range(len(scores)), key=lambda j: (-float(scores[j]), j))
    flags = np.zeros(len(order), dtype=bool)
    flags[order[:len(order)//2]] = True
    return flags


def check_metrics(y, scores, threshold, row):
    pred = scores >= threshold
    tp = int(np.count_nonzero(pred & (y == 1)))
    n = int(pred.sum())
    covered = int(y[top_half(scores)].sum())
    require([tp, n, n - tp, covered] ==
            [row["detected"], row["flagged"], row["false_positive"], row["top_half"]], "Decision counts")
    np.testing.assert_allclose([roc_auc_score(y, scores), average_precision_score(y, scores),
                                tp / y.sum(), n * 100 / len(y)],
                               [row["auroc"], row["ap"], row["sensitivity"], row["flags_per_100"]],
                               rtol=0, atol=1e-12)
    require(row["meets_goal"] == bool(tp * 10 >= 9 * int(y.sum()) and 2 * n <= len(y)), "Goal rule")


def historical_subset(select):
    identity = [(r["image_id"], r["patient_id"], r["label"]) for r in select]
    files = [f"e51_select_predictions_M{i}.csv" for i in range(4)]
    files.extend(f"seed_{seed}_select_predictions.csv" for seed in (20261004, 20261005))
    masks = []
    for name in files:
        table = rows(name)
        require([(r["image_id"], r["patient_id"], r["label"]) for r in table] == identity, "History mismatch")
        masks.append(top_half([float(r["score"]) for r in table]))
    missed = np.array([r["label"] == "1" for r in select]) & ~np.any(masks[:4], axis=0)
    subset = missed & masks[4] & masks[5]
    require((missed.sum(), subset.sum()) == (10, 8), "Historical subset mismatch")
    return subset


def check_primary(y, people, scores, report):
    # 独立用 scikit-learn 按患者重复次数加权，逐次核对主比较。
    patients, inverse = np.unique(people, return_inverse=True)
    rng = np.random.default_rng(20270102)
    draws = rng.integers(len(patients), size=(2000, len(patients)))
    diffs = []
    for sample in draws:
        w = np.bincount(sample, minlength=len(patients))[inverse]
        d = [roc_auc_score(y, scores[f"E_{s}"], sample_weight=w)
             - roc_auc_score(y, scores[f"C_{s}"], sample_weight=w) for s in SEEDS]
        diffs.append(float(np.mean(d)))
    interval = np.percentile(diffs, [2.5, 97.5])
    np.testing.assert_allclose(interval, report["contrasts"]["E-C"]["patient_95"], rtol=0, atol=1e-12)
    return interval.tolist()


def main():
    require(OUT.is_dir() and ROOT.is_dir(), "Only run on Kaggle")
    report = json.loads(find("e60-ablation.json").read_text())
    train = json.loads(find("training.json").read_text())
    require(report["arms"] == train["arms"] == ARMS and train["seeds"] == report["seeds"] == SEEDS,
            "Protocol mismatch")
    sums = [r["arms"][a]["sha256"] for r in train["runs"] for a in ARMS]
    require(len(set(sums)) == 33 and all(r["arms"][a]["steps"] == 960 for r in train["runs"] for a in ARMS),
            "Training outputs")
    dev = rows("e51_dev_splits.csv")
    ids = hashlib.sha256("\n".join(r["image_id"] for r in dev).encode()).hexdigest()
    meta = json.loads(find("images.json").read_text())
    require(ids == meta["dev"]["order"], "Independent E51 manifest order")
    stress_y = np.load(find("stress_labels.npy"), allow_pickle=False)
    select = [r for r in dev if r["split"] == "select"]
    people = [r["patient_id"] for r in select]
    y = np.array([int(r["label"]) for r in select])
    index = [i for i, r in enumerate(dev) if r["split"] == "select"]
    positive = [i for i, r in enumerate(dev) if r["split"] == "calibrate" and r["label"] == "1"]
    require(len(positive) == 69 and len(select) == 3091 and y.sum() == 53, "E51 labels")
    subset = historical_subset(select)
    scores, coverage = {}, {a: [] for a in ARMS}
    with np.load(find("private_scores.npz"), allow_pickle=False) as archive:
        for key in archive.files:
            all_scores = archive[key]
            require(len(all_scores) == len(dev) + len(stress_y) and np.isfinite(all_scores).all(), "Score length")
            threshold = float(sorted(all_scores[positive])[6])
            scores[key] = all_scores[index]
            if key == "E60":
                row = report["teacher"]
            else:
                arm, seed = key.split("_")
                row = report["runs"][SEEDS.index(int(seed))][arm]
                coverage[arm].append(int(np.sum(subset & top_half(scores[key]))))
            require(row["threshold"] == threshold, "Calibration")
            check_metrics(y, scores[key], threshold, row["dev"])
            check_metrics(stress_y, all_scores[len(dev):], threshold, row["stress"])
    require(list(scores) == ["E60"] + [f"{arm}_{s}" for s in SEEDS for arm in ARMS], "Score assignment")
    for name, pair in report["contrasts"].items():
        new, old = name.split("-")
        for section in ("dev", "stress"):
            for metric, summary in pair[section].items():
                ds = [r[new][section][metric] - r[old][section][metric] for r in report["runs"]]
                np.testing.assert_allclose(ds, summary["delta"], rtol=0, atol=1e-12)
                np.testing.assert_allclose(sum(ds)/3, summary["mean"], rtol=0, atol=1e-12)
    print("All 34 models checked on both evaluation sets", flush=True)
    interval = check_primary(y, people, scores, report)
    receipt = dict(checked_models=len(scores), unique_students=len(set(sums)), primary_bootstrap_draws=2000,
                   primary_95=interval, historical_subset=int(subset.sum()), seeds=SEEDS,
                   historical_top_half_covered=coverage, routing_mean=np.mean(
                       np.array([r["routing"] for r in train["runs"]]), axis=(0, 1)).tolist())
    (OUT / "e60-audit.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print("AUDIT_COMPLETE", receipt, flush=True)


if __name__ == "__main__":
    main()
