"""Reliability-weighted shared and private distillation with fixed training anchors."""

import torch
import torch.nn.functional as F
from torch import nn


def routing(reliability, memberships):
    weights = torch.as_tensor(reliability, dtype=torch.float32)
    groups = torch.as_tensor(memberships, dtype=torch.float32)
    if weights.ndim != 1 or groups.ndim != 2 or len(weights) != len(groups):
        raise ValueError("Provide one reliability and one group distribution per teacher")
    if not 2 <= groups.shape[1] < len(weights):
        raise ValueError("Expected 2 <= number of groups < number of teachers")
    if not torch.isfinite(weights).all() or not torch.isfinite(groups).all():
        raise ValueError("Routing values must be finite")
    if (weights <= 0).any() or (groups < 0).any():
        raise ValueError("Reliability must be positive and memberships nonnegative")
    if not torch.allclose(groups.sum(1), torch.ones_like(weights)) or (groups.sum(0) == 0).any():
        raise ValueError("Membership rows must sum to one and all groups need support")
    # The first row pools all teachers. Each following row sums to one within a group.
    mass = torch.cat([weights[:, None], weights[:, None] * groups], dim=1)
    return (mass / mass.sum(dim=0)).T.contiguous()


def profile(features, anchors):
    # Anchor indices, unlike raw embedding coordinates, mean the same thing for each encoder.
    similarity = F.normalize(features.float()) @ F.normalize(anchors.float()).T
    return F.normalize(similarity - similarity.mean(dim=1, keepdim=True), eps=1e-6)


@torch.no_grad()
def decompose(profiles, mixing):
    """profiles: teacher x image x anchor. Compute only K+1 pooled representations."""
    pooled = torch.einsum("gn,nba->bga", mixing, profiles)
    shared = pooled[:, :1]
    # Keep excess affinity. Opposing deviations then occupy different anchor coordinates.
    private = (pooled[:, 1:] - shared).relu()
    return torch.cat([shared, private], dim=1)


class GroupedHeads(nn.Module):
    def __init__(self, anchors, reliability, memberships):
        super().__init__()
        mix = routing(reliability, memberships)
        if len(anchors) != mix.size(1) or len(anchors[0]) < 3:
            raise ValueError("Every teacher needs features for at least three common anchors")
        dimension = len(anchors[0])
        for index, bank in enumerate(anchors):
            if bank.ndim != 2 or len(bank) != dimension or not torch.isfinite(bank).all():
                raise ValueError("Invalid or misaligned anchor bank")
            self.register_buffer(f"bank_{index}", bank.detach().float())
        self.register_buffer("mix", mix)
        self.projections = nn.Linear(960, dimension * len(mix))

    def forward(self, student_features, teacher_features):
        if len(teacher_features) != self.mix.size(1):
            raise ValueError("Teacher count changed after anchor encoding")
        projected = self.projections(student_features).float().view(len(student_features), len(self.mix), -1)
        with torch.autocast(projected.device.type, enabled=False):
            profiles = torch.stack([
                profile(t.detach(), getattr(self, f"bank_{i}")) for i, t in enumerate(teacher_features)
            ])
            target = decompose(profiles, self.mix)
            errors = (projected - target).square().sum(dim=-1)
            unit = F.normalize(projected, dim=-1, eps=1e-6)
            cosines = unit @ unit.transpose(1, 2)
            active = target.norm(dim=-1) > 1e-5
            pairs = (active[:, :, None] & active[:, None, :]).triu(diagonal=1)
            penalty = (cosines.square() * pairs).sum() / pairs.sum().clamp_min(1)
            return {
                "shared": 0.2 * errors[:, 0].mean(),
                "private": 0.1 * errors[:, 1:].mean(),
                "orthogonal": 0.1 * penalty,
            }
