import math
from typing import Dict, Optional

import torch


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.value = 0.0
        self.sum = 0.0
        self.count = 0
        self.average = 0.0

    def update(self, value: float, n: int = 1):
        self.value = float(value)
        self.sum += float(value) * n
        self.count += n

        if self.count > 0:
            self.average = self.sum / self.count


def build_confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    predictions = predictions.view(-1).long()
    targets = targets.view(-1).long()

    valid = (
        (targets >= 0)
        & (targets < num_classes)
        & (predictions >= 0)
        & (predictions < num_classes)
    )

    predictions = predictions[valid]
    targets = targets[valid]

    indices = targets * num_classes + predictions

    matrix = torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    )

    matrix = matrix.reshape(
        num_classes,
        num_classes,
    )

    return matrix


def classification_metrics_from_confusion_matrix(
    confusion_matrix: torch.Tensor,
    eps: float = 1e-12,
) -> Dict[str, float]:
    confusion_matrix = confusion_matrix.float()

    true_positive = torch.diag(
        confusion_matrix
    )

    false_positive = (
        confusion_matrix.sum(dim=0)
        - true_positive
    )

    false_negative = (
        confusion_matrix.sum(dim=1)
        - true_positive
    )

    support = confusion_matrix.sum(dim=1)

    precision = true_positive / (
        true_positive
        + false_positive
        + eps
    )

    recall = true_positive / (
        true_positive
        + false_negative
        + eps
    )

    f1 = (
        2.0
        * precision
        * recall
        / (
            precision
            + recall
            + eps
        )
    )

    valid_classes = support > 0

    if valid_classes.any():
        macro_precision = precision[
            valid_classes
        ].mean()

        macro_recall = recall[
            valid_classes
        ].mean()

        macro_f1 = f1[
            valid_classes
        ].mean()
    else:
        macro_precision = torch.tensor(
            0.0,
            device=confusion_matrix.device,
        )

        macro_recall = torch.tensor(
            0.0,
            device=confusion_matrix.device,
        )

        macro_f1 = torch.tensor(
            0.0,
            device=confusion_matrix.device,
        )

    total = confusion_matrix.sum()

    if total > 0:
        accuracy = (
            true_positive.sum()
            / total
        )
    else:
        accuracy = torch.tensor(
            0.0,
            device=confusion_matrix.device,
        )

    return {
        "accuracy": accuracy.item(),
        "macro_precision": macro_precision.item(),
        "macro_recall": macro_recall.item(),
        "macro_f1": macro_f1.item(),
    }


def compute_classification_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int = 7,
) -> Dict[str, float]:
    if logits.ndim == 2:
        predictions = torch.argmax(
            logits,
            dim=1,
        )

    elif logits.ndim == 1:
        predictions = logits.long()

    else:
        raise ValueError(
            "Logits must have shape [B, C] or predictions must have shape [B]."
        )

    confusion_matrix = build_confusion_matrix(
        predictions=predictions,
        targets=targets,
        num_classes=num_classes,
    )

    metrics = (
        classification_metrics_from_confusion_matrix(
            confusion_matrix
        )
    )

    return metrics


def compute_regression_metrics(
    predictions: torch.Tensor,
    targets: torch.Tensor,
) -> Dict[str, float]:
    predictions = predictions.float().view(-1)
    targets = targets.float().view(-1)

    valid = (
        torch.isfinite(predictions)
        & torch.isfinite(targets)
    )

    predictions = predictions[valid]
    targets = targets[valid]

    if predictions.numel() == 0:
        return {
            "mae": float("nan"),
            "mse": float("nan"),
            "rmse": float("nan"),
        }

    errors = predictions - targets

    mae = torch.mean(
        torch.abs(errors)
    )

    mse = torch.mean(
        errors ** 2
    )

    rmse = torch.sqrt(mse)

    return {
        "mae": mae.item(),
        "mse": mse.item(),
        "rmse": rmse.item(),
    }


class ClassificationMetricTracker:
    def __init__(
        self,
        num_classes: int = 7,
        device: Optional[torch.device] = None,
    ):
        self.num_classes = num_classes

        if device is None:
            device = torch.device("cpu")

        self.device = device

        self.reset()

    def reset(self):
        self.confusion_matrix = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.long,
            device=self.device,
        )

    @torch.no_grad()
    def update(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ):
        logits = logits.detach()
        targets = targets.detach()

        if logits.ndim == 2:
            predictions = torch.argmax(
                logits,
                dim=1,
            )
        else:
            predictions = logits.long()

        batch_matrix = build_confusion_matrix(
            predictions=predictions,
            targets=targets,
            num_classes=self.num_classes,
        )

        batch_matrix = batch_matrix.to(
            self.confusion_matrix.device
        )

        self.confusion_matrix += batch_matrix

    def compute(self) -> Dict[str, float]:
        return (
            classification_metrics_from_confusion_matrix(
                self.confusion_matrix
            )
        )


class RegressionMetricTracker:
    def __init__(self):
        self.reset()

    def reset(self):
        self.absolute_error_sum = 0.0
        self.squared_error_sum = 0.0
        self.count = 0

    @torch.no_grad()
    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ):
        predictions = predictions.detach().float().view(-1)
        targets = targets.detach().float().view(-1)

        valid = (
            torch.isfinite(predictions)
            & torch.isfinite(targets)
        )

        predictions = predictions[valid]
        targets = targets[valid]

        if predictions.numel() == 0:
            return

        errors = predictions - targets

        self.absolute_error_sum += (
            torch.abs(errors)
            .sum()
            .item()
        )

        self.squared_error_sum += (
            (errors ** 2)
            .sum()
            .item()
        )

        self.count += predictions.numel()

    def compute(self) -> Dict[str, float]:
        if self.count == 0:
            return {
                "mae": float("nan"),
                "mse": float("nan"),
                "rmse": float("nan"),
            }

        mae = (
            self.absolute_error_sum
            / self.count
        )

        mse = (
            self.squared_error_sum
            / self.count
        )

        rmse = math.sqrt(mse)

        return {
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
        }