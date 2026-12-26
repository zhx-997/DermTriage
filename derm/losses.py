import torch
import torch.nn.functional as F
from torch import nn

from .models import encode


class DualHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Linear(960, 768)
        self.vit = nn.Linear(960, 768)

    def forward(self, features, cnn, vit, orthogonal):
        a, b = self.cnn(features).float(), self.vit(features).float()
        terms = {
            "cnn_features": 0.2 * F.mse_loss(a, cnn.float()),
            "vit_features": 0.1 * (1 - F.cosine_similarity(b, vit.float())).mean(),
        }
        if orthogonal:
            terms["orthogonal"] = 0.1 * F.cosine_similarity(a, b).square().mean()
        return terms


def objective(arm, net, heads, teachers, x, y):
    """Return individually weighted contributions to the optimization objective."""
    if arm not in {"M0", "M1", "M2", "M3", "grouped"}:
        raise ValueError(f"Unknown arm: {arm}")
    f = encode(net, x)
    logits = net.classifier(f).float()
    terms = {"labels": 0.2 * F.cross_entropy(logits, y)}
    if arm == "M0":
        return terms
    with torch.no_grad():
        targets = [encode(model, x) for model in teachers]
        cnn_logits = teachers[0].classifier[2](targets[0]).float()
    temperature = 3.0
    terms["cnn_logits"] = 0.4 * temperature**2 * F.kl_div(
        F.log_softmax(logits / temperature, dim=1),
        F.softmax(cnn_logits / temperature, dim=1),
        reduction="batchmean",
    )
    if arm in {"M2", "M3"}:
        terms.update(heads(f, *targets, orthogonal=arm == "M3"))
    if arm == "grouped":
        terms.update(heads(f, targets))
    return terms
