from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantitativeEmotionPredictionHead(nn.Module):
    def __init__(
        self,
        in_features: int = 160,
        num_classes: int = 7,
        dropout: float = 0.3,
        enable_regression: bool = True,
        enable_temporal_branch: bool = False,
    ):
        super().__init__()

        self.in_features = in_features
        self.num_classes = num_classes
        self.enable_regression = enable_regression
        self.enable_temporal_branch = enable_temporal_branch

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.dropout = nn.Dropout(
            p=dropout
        )

        if enable_temporal_branch:
            self.temporal_fusion = nn.Sequential(
                nn.Linear(
                    in_features * 2,
                    in_features,
                ),
                nn.SiLU(inplace=True),
            )
        else:
            self.temporal_fusion = None

        self.classifier = nn.Linear(
            in_features,
            num_classes,
        )

        if enable_regression:
            self.regressor = nn.Linear(
                in_features,
                1,
            )
        else:
            self.regressor = None

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(
                    module.weight,
                    mean=0.0,
                    std=0.01,
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

    def global_pool(
        self,
        feature: torch.Tensor,
    ) -> torch.Tensor:
        if feature.ndim == 4:
            feature = self.pool(
                feature
            ).flatten(1)

        elif feature.ndim != 2:
            raise ValueError(
                "Feature must have shape [B, C, H, W] or [B, C]."
            )

        return feature

    def fuse_temporal_features(
        self,
        current_feature: torch.Tensor,
        previous_feature: torch.Tensor,
    ) -> torch.Tensor:
        if not self.enable_temporal_branch:
            raise RuntimeError(
                "Temporal branch is disabled."
            )

        current_feature = self.global_pool(
            current_feature
        )

        previous_feature = self.global_pool(
            previous_feature
        )

        if current_feature.shape != previous_feature.shape:
            raise ValueError(
                "Current and previous features must have identical shapes."
            )

        frame_difference = (
            current_feature - previous_feature
        )

        fused = torch.cat(
            [
                current_feature,
                frame_difference,
            ],
            dim=1,
        )

        fused = self.temporal_fusion(
            fused
        )

        return fused

    def forward(
        self,
        feature: torch.Tensor,
        previous_feature: Optional[torch.Tensor] = None,
        return_probabilities: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        global_feature = self.global_pool(
            feature
        )

        if (
            self.enable_temporal_branch
            and previous_feature is not None
        ):
            prediction_feature = (
                self.fuse_temporal_features(
                    feature,
                    previous_feature,
                )
            )
        else:
            prediction_feature = global_feature

        prediction_feature = self.dropout(
            prediction_feature
        )

        logits = self.classifier(
            prediction_feature
        )

        output = {
            "logits": logits,
            "intensity": None,
            "feature": prediction_feature,
            "global_feature": global_feature,
        }

        if return_probabilities:
            output["probabilities"] = F.softmax(
                logits,
                dim=1,
            )

        if self.regressor is not None:
            intensity = self.regressor(
                prediction_feature
            )

            output["intensity"] = intensity.squeeze(
                dim=-1
            )

        return output


if __name__ == "__main__":
    head = QuantitativeEmotionPredictionHead(
        in_features=160,
        num_classes=7,
        enable_regression=True,
    )

    x = torch.randn(4, 160, 14, 14)

    output = head(
        x,
        return_probabilities=True,
    )

    for key, value in output.items():
        if value is not None:
            print(key, value.shape)