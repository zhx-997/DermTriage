import json
import unittest
from pathlib import Path

import torch

from derm.grouped import decompose, profile, routing
from derm.data import read_image, transform
from derm.models import digest, student

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


class GroupingIdentities(unittest.TestCase):
    def setUp(self):
        config = read("configs/grouped.json")["teachers"]
        self.weights = [spec["reliability"] for spec in config]
        self.groups = [spec["groups"] for spec in config]
        self.mix = routing(self.weights, self.groups)

    def test_convex_combinations(self):
        torch.testing.assert_close(self.mix.sum(1), torch.ones(len(self.mix)))
        self.assertTrue((self.mix >= 0).all())
        self.assertFalse(torch.equal(self.mix[1], self.mix[2]))

    def test_identical_teachers_preserve_every_basis_vector(self):
        basis = torch.eye(len(self.groups))
        result = decompose(basis.expand(len(self.weights), -1, -1), self.mix)
        torch.testing.assert_close(result[:, 0], basis)
        torch.testing.assert_close(result[:, 1:], torch.zeros_like(result[:, 1:]))

    def test_teacher_permutation(self):
        basis = torch.eye(len(self.weights)).unsqueeze(1)
        original = decompose(basis, self.mix)
        reversed_mix = routing(self.weights[::-1], self.groups[::-1])
        torch.testing.assert_close(decompose(basis.flip(0), reversed_mix), original)

    def test_reliability_scale_invariance(self):
        weights = self.mix[1]
        torch.testing.assert_close(routing(weights, self.groups), routing(weights * 2, self.groups))
        torch.testing.assert_close(routing(weights, self.groups)[0], weights)

    def test_anchor_profiles_ignore_feature_axis_order(self):
        basis = torch.eye(len(self.groups))
        torch.testing.assert_close(profile(basis, basis), profile(basis.flip(1), basis.flip(1)))

    def test_reject_unassigned_group(self):
        with self.assertRaises(ValueError):
            routing(self.weights, [[1, 0]] * len(self.weights))


class StudyChecks(unittest.TestCase):
    def test_paired_runs(self):
        data = read("results/ablation.json")["e56"]
        self.assertEqual(set(data["training"]), {"M0", "M1", "M2", "M3"})
        self.assertEqual(len(set(data["sample_order_sha256"].values())), 1)
        self.assertEqual(data["amp_skips"], 0)
        for history in data["training"].values():
            self.assertEqual([record["updates"] for record in history], [240, 480, 720, 960])

    def test_counts_and_threshold_transfer(self):
        report = read("results/ablation.json")
        dev = report["e56"]["development"]
        stress = report["e57_isic2019_exploratory"]
        for partition in [dev, stress]:
            for scores in partition["models"].values():
                self.assertAlmostEqual(scores["sensitivity"], scores["detected"] / partition["mel"])
                self.assertAlmostEqual(scores["flags_per_100"], 100 * scores["flagged"] / partition["images"])
        for name, scores in stress["e51_transfer"].items():
            self.assertEqual(scores["threshold"], dev["models"][name]["threshold"])

    def test_inference_parameter_budget(self):
        model = student()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4_204_594)
        self.assertEqual(model.classifier[-1].out_features, 2)

    def test_paired_flags_reconstruct_margins(self):
        dev = read("results/ablation.json")["e56"]["development"]
        for name, change in read("results/paired_flags.json").items():
            start, end = name.split("_to_")
            self.assertEqual(sum(change["MEL"].values()), dev["mel"])
            self.assertEqual(sum(change["non_MEL"].values()), dev["images"] - dev["mel"])
            for arm, key in [(start, "start_only"), (end, "end_only")]:
                summary = dev["models"][arm]
                self.assertEqual(change["MEL"]["both"] + change["MEL"][key], summary["detected"])
                self.assertEqual(sum(row["both"] + row[key] for row in change.values()), summary["flagged"])

    def test_grouped_run(self):
        run = read("results/grouped_training.json")
        self.assertEqual(run["arm"], "grouped")
        self.assertEqual(run["history"][-1]["updates"], run["epochs"] * run["steps_per_epoch"])
        self.assertEqual(len(run["teachers_sha256"]), len(run["grouping"]["teachers"]))
        for epoch in run["history"]:
            for name in ["labels", "cnn_logits", "shared", "private", "orthogonal"]:
                self.assertGreater(epoch["terms"][name], 0)

    def test_averaged_group_targets(self):
        summary = read("results/grouped_profile_means.json")
        run = read("results/grouped_training.json")
        teachers = run["grouping"]["teachers"]
        self.assertEqual(summary["teacher_order"], [t["kind"] for t in teachers])
        self.assertEqual(summary["images"], run["images"])
        means = torch.tensor(summary["teacher_mean"], dtype=torch.float64)
        targets = torch.tensor(summary["target_mean"], dtype=torch.float64)
        mix = routing([t["reliability"] for t in teachers], [t["groups"] for t in teachers]).double()
        self.assertEqual(means.shape, (len(teachers), run["grouping"]["anchors"]))
        shared, first, second = mix @ means
        torch.testing.assert_close(shared, targets[0], atol=1e-6, rtol=0)
        # The two deviations have opposite signs for each input. Recover their
        # signed means from mean positive parts without applying ReLU after averaging.
        torch.testing.assert_close(second - shared, -1.5 * (first - shared), atol=1e-7, rtol=0)
        torch.testing.assert_close(targets[1] - targets[2] / 1.5, first - shared, atol=2e-6, rtol=0)
        self.assertTrue((targets[1:] >= 0).all())

    def test_student_response_maps(self):
        training = read("results/student_spatial_rms.json")
        sample = read("docs/application/phantom.json")
        self.assertEqual(training["images"], read("results/grouped_training.json")["images"])
        self.assertEqual(sample["images"], 1)
        for report in (training, sample):
            shapes = [(f["index"], f["channels"], f["width"]) for f in report["features"]]
            self.assertEqual(shapes, [(1, 16, 112), (3, 24, 56), (6, 40, 28), (12, 112, 14), (16, 960, 7)])
            values = torch.tensor([f["response"] for f in report["features"]])
            self.assertEqual(values.shape, (5, 7, 7))
            self.assertTrue((values >= 0).all())
            self.assertTrue((values.amax(dim=(1, 2)) == 100).all())

    def test_rendered_input(self):
        sample = read("docs/application/phantom.json")
        image = ROOT / "docs/application/phantom.png"
        self.assertEqual(digest(image), sample["image_sha256"])
        tensor = read_image(image, transform(False))
        self.assertEqual(tensor.shape, (3, 224, 224))
        self.assertTrue(torch.isfinite(tensor).all())
        self.assertTrue(0 <= sample["mel_score"] <= 1)
