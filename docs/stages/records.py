import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


TRACE = load("results/stage_trace.json")
RUN = load("results/grouped_training.json")
SAMPLE = load("docs/application/phantom.json")
EXAMPLE = load("docs/animation/phantom_profiles.json")
EVAL = load("results/ablation.json")["e56"]["development"]
FLAGS = load("results/paired_flags.json")
TEACHERS = RUN["grouping"]["teachers"]
STEPS = TRACE["updates"]
Z = np.asarray(EXAMPLE["profiles"])
Q = np.asarray([item["groups"] for item in TEACHERS])
WEIGHTS = Q / Q.sum(axis=0)
COMMON = Z.mean(axis=0)
MEANS = WEIGHTS.T @ Z
TARGETS = np.maximum(MEANS - COMMON, 0)
SCORES = EVAL["models"]
LOSS_KEYS = ("labels", "cnn_logits", "shared", "private", "orthogonal")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify():
    with (ROOT / "docs/application/phantom.png").open("rb") as file:
        image_hash = hashlib.file_digest(file, "sha256").hexdigest()
    require(all(item["image_sha256"] == image_hash for item in (SAMPLE, TRACE, EXAMPLE)), "Image changed")
    require(TRACE["photos_per_lesion_histogram"] == {"1": 8, "2": 2}, "Update the lesion diagram")
    require((RUN["images"], RUN["lesions"], RUN["grouping"]["anchors"]) == (12, 10, 6), "Wrong training pool")
    require(RUN["seed"] == 42 and len(STEPS) == 6 and RUN["batch"] == 4, "Update the training timeline")
    require(EXAMPLE["teacher_order"] == [s["kind"] for s in TEACHERS], "Teacher order mismatch")
    require(all(s["reliability"] == 1 for s in TEACHERS), "Update the weighting formula")
    np.testing.assert_allclose(Q, [[.9,.1],[.8,.2],[.1,.9]])
    for i, model in enumerate(TRACE["teachers"]):
        raw = np.asarray(model["cosines"])
        require(raw.shape == (6,) and len(model["rms_per_32"]) == 24, "Feature count mismatch")
        np.testing.assert_allclose(raw.mean(),model["mean"],atol=1e-7)
        centered = raw - raw.mean()
        np.testing.assert_allclose(np.linalg.norm(centered), model["centered_norm"],atol=1e-7)
        np.testing.assert_allclose(centered / np.linalg.norm(centered), Z[i], atol=2e-6)
    np.testing.assert_allclose(MEANS[1] - COMMON, -1.5 * (MEANS[0]-COMMON),atol=1e-7)
    np.testing.assert_allclose(TARGETS[0] * TARGETS[1], 0.,atol=1e-9)
    for i, step in enumerate(STEPS):
        parts = step["weighted_losses"]
        require(step["update"] == i+1 and step["epoch"] == i//3+1, "Training step order changed")
        require(len(step["pairs"])==3 and all(p["count"] == 4 for p in step["pairs"]), "Pair count changed")
        np.testing.assert_allclose(parts["orthogonal"], .1*sum(p["sum_cos2"] for p in step["pairs"])/12,atol=1e-7)
        np.testing.assert_allclose(step["loss"], sum(parts.values()),atol=1e-6)
        np.testing.assert_allclose(step["clipped_norm"],min(step["gradient_norm"],5.),atol=2e-6)
        require(np.asarray(step["mean_projection"]).shape == (3,6), "Expected three six-dimensional projections")
    for epoch in RUN["history"]:
        subset = [s for s in STEPS if s["epoch"] == epoch["epoch"]]
        for key in LOSS_KEYS:
            np.testing.assert_allclose(np.mean([s["weighted_losses"][key] for s in subset]),
                                       epoch["terms"][key], atol=2e-7)
    student = TRACE["student"]
    logit = np.asarray(student["logits"])
    score = np.exp(logit[1] - np.logaddexp(*logit))
    np.testing.assert_allclose([student["mel_score"],SAMPLE["mel_score"]], score, atol=1e-7)
    require(len(student["pooled_rms_per_32"]) == 30, "Expected a 960-dimensional pooled feature")
    require([s["width"] for s in SAMPLE["features"]] == [112,56,28,14,7], "Unexpected feature shapes")
    require(EVAL["mel"]==53 and EVAL["images"]==3091 and EVAL["calibration_mel"]==69, "Check the evaluation fold")
    for name, pair in FLAGS.items():
        for j, model in enumerate(name.split("_to_")):
            key = ["start_only","end_only"][j]
            tp = pair["MEL"]["both"] + pair["MEL"][key]
            fp = pair["non_MEL"]["both"] + pair["non_MEL"][key]
            require((tp,tp+fp)==(SCORES[model]["detected"],SCORES[model]["flagged"]), "Pairing changed")


if __name__ == "__main__":
    verify()
    print("Verified the phantom, six reference positions, six updates, student score and paired evaluation counts.")
