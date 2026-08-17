from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassificationLoss(nn.Module):
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        if class_weights is not None:
            self.register_buffer(
                "class_weights",
                class_weights.float(),
            )
        else:
            self.class_weights = None

        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        return F.cross_entropy(
            logits,
            targets.long(),
            weight=self.class_weights,
            label_smoothing=self.label_smoothing,
        )


class RegressionLoss(nn.Module):
    def __init__(
        self,
        loss_type: str = "mse",
        reduction: str = "mean",
    ):
        super().__init__()

        self.loss_type = loss_type.lower()
        self.reduction = reduction

        if self.loss_type not in {
            "mse",
            "smooth_l1",
            "l1",
        }:
            raise ValueError(
                f"Unsupported regression loss: {loss_type}"
            )

    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
    ) -> torch.Tensor:
        predictions = predictions.float().view(-1)
        targets = targets.float().view(-1)

        valid = (
            torch.isfinite(predictions)
            & torch.isfinite(targets)
        )

        predictions = predictions[valid]
        targets = targets[valid]

        if predictions.numel() == 0:
            return torch.zeros(
                (),
                device=predictions.device,
                dtype=predictions.dtype,
            )

        if self.loss_type == "mse":
            return F.mse_loss(
                predictions,
                targets,
                reduction=self.reduction,
            )

        if self.loss_type == "l1":
            return F.l1_loss(
                predictions,
                targets,
                reduction=self.reduction,
            )

        return F.smooth_l1_loss(
            predictions,
            targets,
            reduction=self.reduction,
        )


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        lambda_regression: float = 0.5,
        enable_regression: bool = True,
        class_weights: Optional[torch.Tensor] = None,
        regression_loss: str = "mse",
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        self.lambda_regression = (
            lambda_regression
        )

        self.enable_regression = (
            enable_regression
        )

        self.classification_loss = (
            ClassificationLoss(
                class_weights=class_weights,
                label_smoothing=label_smoothing,
            )
        )

        if enable_regression:
            self.regression_loss = RegressionLoss(
                loss_type=regression_loss,
            )
        else:
            self.regression_loss = None

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        intensity_predictions: Optional[
            torch.Tensor
        ] = None,
        intensity_targets: Optional[
            torch.Tensor
        ] = None,
    ) -> Dict[str, torch.Tensor]:
        classification_loss = (
            self.classification_loss(
                logits,
                labels,
            )
        )

        regression_loss = torch.zeros(
            (),
            device=logits.device,
            dtype=classification_loss.dtype,
        )

        if self.enable_regression:
            if intensity_predictions is None:
                raise ValueError(
                    "Intensity predictions are required when regression is enabled."
                )

            if intensity_targets is None:
                raise ValueError(
                    "Intensity targets are required when regression is enabled."
                )

            regression_loss = (
                self.regression_loss(
                    intensity_predictions,
                    intensity_targets,
                )
            )

        total_loss = (
            classification_loss
            + self.lambda_regression
            * regression_loss
        )

        return {
            "total_loss": total_loss,
            "classification_loss": classification_loss,
            "regression_loss": regression_loss,
        }


def build_loss(
    enable_regression: bool = True,
    lambda_regression: float = 0.5,
    class_weights: Optional[torch.Tensor] = None,
    regression_loss: str = "mse",
) -> MultiTaskLoss:
    return MultiTaskLoss(
        lambda_regression=lambda_regression,
        enable_regression=enable_regression,
        class_weights=class_weights,
        regression_loss=regression_loss,
    )