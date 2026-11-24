import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalDiceLoss(nn.Module):
    def __init__(
        self,
        focal_weight=0.50,
        dice_weight=0.50,
        gamma=2.0,
        ignore_index=2,
    ):
        super().__init__()

        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.gamma = gamma
        self.ignore_index = ignore_index

    def forward(self, logits, target):
        valid = target != self.ignore_index

        if not valid.any():
            return logits.sum() * 0.0

        safe_target = target.clone()
        safe_target[~valid] = 0

        ce = F.cross_entropy(
            logits.float(),
            safe_target.long(),
            reduction="none",
        )

        pt = torch.exp(-ce)

        focal = (
            ((1 - pt) ** self.gamma) * ce
        )[valid].mean()

        probs = torch.softmax(
            logits.float(),
            dim=1,
        )[:, 1]

        foreground = (target == 1).float()
        valid_float = valid.float()

        probs = probs * valid_float
        foreground = foreground * valid_float

        intersection = (
            probs * foreground
        ).sum()

        denominator = (
            probs.sum() + foreground.sum()
        )

        dice = 1 - (
            (2 * intersection + 1.0)
            / (denominator + 1.0)
        )

        return (
            self.focal_weight * focal
            + self.dice_weight * dice
        )
