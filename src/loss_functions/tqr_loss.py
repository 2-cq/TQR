import torch
import torch.nn as nn
import torch.nn.functional as F


def batch_positive_probability(class_freq, dataset_size, batch_size, eps=1e-8):
    class_freq = class_freq.float().clamp_min(0.0)
    dataset_size = max(float(dataset_size), 1.0)
    batch_size = max(float(batch_size), 1.0)
    prob = (class_freq / dataset_size).clamp(0.0, 1.0 - eps)
    q = 1.0 - torch.exp(batch_size * torch.log1p(-prob))
    return q.clamp_min(eps)


class TQRObservationCorrectedAPLoss(nn.Module):
    """TQR objective: ASL plus q_c-corrected positive-frontier logit rank.

    This is the canonical loss used by `train_tqr.py`:

    - ASL remains the pointwise multi-label classification objective.
    - Positive-frontier ranking is applied on final logits only.
    - Class observation probability correction uses 1 / q_c.
    - No local-score rank is used.
    - Rank scale is self-normalized by stop-gradient ASL / rank.
    """

    def __init__(
        self,
        class_freq,
        dataset_size,
        batch_size,
        gamma_neg=4,
        gamma_pos=0,
        clip_value=0.05,
        eps=1e-8,
    ):
        super().__init__()
        class_freq = class_freq.float()
        self.register_buffer("class_freq", class_freq)
        self.register_buffer(
            "class_observe_prob",
            batch_positive_probability(class_freq, dataset_size, batch_size, eps=eps),
        )
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip_value
        self.eps = eps

    def _validate_shapes(self, diagnostics, target):
        logits = diagnostics["logits"]
        if target.shape != logits.shape:
            raise ValueError(
                f"target shape {tuple(target.shape)} must match logits shape {tuple(logits.shape)}"
            )
        if logits.ndim != 2:
            raise ValueError(f"logits must be rank 2, got shape {tuple(logits.shape)}")
        if self.class_freq.numel() != logits.shape[1]:
            raise ValueError(
                f"class_freq must have {logits.shape[1]} entries, got {self.class_freq.numel()}"
            )

    def asymmetric_loss(self, logits, target):
        logits_f = logits.float()

        xs_pos = torch.sigmoid(logits_f)
        xs_neg = torch.sigmoid(-logits_f)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1.0)

        loss = target * F.logsigmoid(logits_f)
        loss = loss + (1.0 - target) * torch.log(xs_neg.clamp(min=self.eps))

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt = xs_pos * target + xs_neg * (1.0 - target)
            gamma = self.gamma_pos * target + self.gamma_neg * (1.0 - target)
            loss = loss * torch.pow(1.0 - pt, gamma)

        return -loss.mean()

    def q_corrected_positive_frontier_rank_loss(self, scores, target):
        scores = scores.float()
        target = target.to(device=scores.device, dtype=scores.dtype)
        q = self.class_observe_prob.to(device=scores.device, dtype=scores.dtype)
        class_weights = 1.0 / q.clamp_min(self.eps)
        weighted_losses = []
        used_weights = []
        valid_classes = 0

        for class_idx in range(scores.shape[1]):
            class_target = target[:, class_idx]
            pos_mask = class_target > 0
            neg_mask = ~pos_mask
            if not pos_mask.any() or not neg_mask.any():
                continue

            pos_scores = scores[pos_mask, class_idx]
            neg_scores = scores[neg_mask, class_idx]
            violations = neg_scores.view(1, -1) - pos_scores.view(-1, 1)
            neg_frontier = torch.logsumexp(violations, dim=1)
            neg_frontier = neg_frontier - torch.log(
                violations.new_tensor(float(neg_scores.numel()))
            )
            class_loss = F.softplus(neg_frontier).mean()
            weight = class_weights[class_idx]
            weighted_losses.append(weight * class_loss)
            used_weights.append(weight)
            valid_classes += 1

        if not weighted_losses:
            return scores.new_zeros(()), 0

        numerator = torch.stack(weighted_losses).sum()
        denominator = torch.stack(used_weights).sum().clamp_min(self.eps)
        return numerator / denominator, valid_classes

    def forward(self, diagnostics, target):
        logits = diagnostics["logits"]
        self._validate_shapes(diagnostics, target)
        target = target.to(device=logits.device, dtype=logits.float().dtype)

        loss_cls = self.asymmetric_loss(logits, target)
        rank_raw, valid_rank_classes = self.q_corrected_positive_frontier_rank_loss(
            logits,
            target,
        )
        rank_scale = loss_cls.detach() / rank_raw.detach().clamp_min(self.eps)
        loss_rank = rank_scale * rank_raw

        loss = loss_cls + loss_rank
        return loss, {
            "loss_cls": loss_cls.detach(),
            "loss_rank": loss_rank.detach(),
            "loss_q_corrected_rank": rank_raw.detach(),
            "valid_rank_classes": logits.new_tensor(float(valid_rank_classes)),
            "mean_class_observe_prob": self.class_observe_prob.mean().detach(),
        }
