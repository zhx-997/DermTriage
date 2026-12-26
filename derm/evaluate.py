"""Calibrate on one partition, then compare paired image scores on another."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def load(path):
    rows = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            item = row["image_id"].strip()
            patient = row["patient_id"].strip() if "patient_id" in row else None
            label, score = int(row["label"]), float(row["score"])
            if not item or item in rows or patient == "" or label not in (0, 1) or not 0 <= score <= 1:
                raise ValueError("Missing ID, duplicate image, invalid label or invalid score")
            rows[item] = (patient, label, score)
    if {r[1] for r in rows.values()} != {0, 1}:
        raise ValueError("Both classes required in each partition")
    return rows


def stack(paths):
    tables = [load(path) for path in paths]
    ids = sorted(tables[0])
    truth = {item: tables[0][item][:2] for item in ids}
    for table in tables[1:]:
        if {key: row[:2] for key, row in table.items()} != truth:
            raise ValueError("Arms differ in image IDs, patient IDs or labels")
    patients, y = zip(*truth.values(), strict=True)
    scores = np.array([[table[key][2] for key in ids] for table in tables])
    return set(ids), np.array(patients), np.array(y), scores


def threshold(y, score):
    positive = np.sort(score[y == 1])
    return float(positive[len(positive) - math.ceil(0.9 * len(positive))])


def operating(y, score, cut):
    flags = score >= cut
    tp = int(flags[y == 1].sum())
    return {
        "threshold": cut, "detected": tp, "flagged": int(flags.sum()),
        "sensitivity": tp / int(y.sum()), "flags_per_100": float(100 * flags.mean()),
    }


def paired_flags(y, scores, models):
    flags = {
        name: score >= info["threshold"]
        for (name, info), score in zip(models.items(), scores, strict=True)
    }
    changes = {}
    names = list(flags)
    for i, start in enumerate(names):
        for end in names[i + 1:]:
            pair = {}
            for label, mask in [("MEL", y == 1), ("non_MEL", y == 0)]:
                a, b = flags[start][mask], flags[end][mask]
                pair[label] = {
                    "both": int((a & b).sum()), "start_only": int((a & ~b).sum()),
                    "end_only": int((~a & b).sum()), "neither": int((~a & ~b).sum()),
                }
            changes[f"{start}_to_{end}"] = pair
    return changes


def compare(calibrate, select, arms, replicates=0, seed=20261002):
    if not arms or len(set(arms)) != len(arms) or not len(calibrate) == len(select) == len(arms):
        raise ValueError("Supply one calibration and selection file per distinct model")
    cids, cp, cy, cs = stack(calibrate)
    ids, patients, y, scores = stack(select)
    if cids & ids or (cp[0] is None) != (patients[0] is None):
        raise ValueError("Overlapping images or inconsistent availability of patient IDs")
    has_patients = patients[0] is not None
    if has_patients and set(cp) & set(patients):
        raise ValueError("Patients overlap the calibration and selection sets")
    result = {
        "calibration_images": len(cy), "calibration_mel": int(cy.sum()),
        "images": len(y), "mel": int(y.sum()), "models": {},
    }
    if has_patients:
        units, clusters = np.unique(patients, return_inverse=True)
        result.update(patients=len(units), mel_patients=len(set(patients[y == 1])))
    for name, cal, score in zip(arms, cs, scores, strict=True):
        cut = threshold(cy, cal)
        result["models"][name] = {
            "auroc": float(roc_auc_score(y, score)),
            "ap": float(average_precision_score(y, score)),
            **operating(y, score, cut),
        }
    if len(arms) > 1:
        result["paired_flags"] = paired_flags(y, scores, result["models"])
    if replicates < 0 or (replicates and (not has_patients or len(arms) < 2)):
        raise ValueError("Patient bootstrap requires patient IDs and a positive draw count")
    if replicates:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(replicates):
            sampled = rng.integers(len(units), size=len(units))
            # Give all images from a patient the same resampling multiplicity.
            weights = np.bincount(sampled, minlength=len(units))[clusters]
            if not weights[y == 1].any() or not weights[y == 0].any():
                raise ValueError("A draw contained only one class")
            draws.append([roc_auc_score(y, score, sample_weight=weights) for score in scores])
        deltas = np.diff(draws, axis=1)
        result["patient_bootstrap"] = {
            "replicates": replicates, "seed": seed,
            "paired_delta_auroc_95": {
                f"{arms[i + 1]}-{arms[i]}": np.quantile(deltas[:, i], [0.025, 0.975]).tolist()
                for i in range(len(arms) - 1)
            },
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--calibrate", type=Path, nargs="+", required=True)
    parser.add_argument("--select", type=Path, nargs="+", required=True)
    parser.add_argument("--bootstrap", type=int, default=0)
    args = parser.parse_args()
    print(json.dumps(compare(args.calibrate, args.select, args.arms, args.bootstrap), indent=2, allow_nan=False))
