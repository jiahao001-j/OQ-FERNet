from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn

from .mobilenetv4 import MobileNetV4ConvS
from .regional_reweighting import (
    OcclusionAwareRegionalReweighting,
)
from .emotion_head import (
    QuantitativeEmotionPredictionHead,
)


class OQFERNet(nn.Module):
    def __init__(
        self,
        num_classes: int = 7,
        feature_dim: int = 160,
        dropout: float = 0.3,
        region_kernel_size: int = 3,
        enable_regional_reweighting: bool = True,
        enable_regression: bool = True,
        enable_temporal_branch: bool = False,
        backbone_pretrained: bool = False,
        backbone_checkpoint: Optional[str] = None,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.feature_dim = feature_dim
        self.enable_regional_reweighting = (
            enable_regional_reweighting
        )
        self.enable_regression = enable_regression
        self.enable_temporal_branch = (
            enable_temporal_branch
        )

        self.backbone = MobileNetV4ConvS(
            feature_dim=feature_dim,
            pretrained=backbone_pretrained,
            checkpoint_path=backbone_checkpoint,
        )

        if enable_regional_reweighting:
            self.regional_reweighting = (
                OcclusionAwareRegionalReweighting(
                    channels=feature_dim,
                    num_regions=3,
                    kernel_size=region_kernel_size,
                )
            )
        else:
            self.regional_reweighting = nn.Identity()

        self.prediction_head = (
            QuantitativeEmotionPredictionHead(
                in_features=feature_dim,
                num_classes=num_classes,
                dropout=dropout,
                enable_regression=enable_regression,
                enable_temporal_branch=enable_temporal_branch,
            )
        )

    def extract_backbone_feature(
        self,
        image: torch.Tensor,
    ) -> torch.Tensor:
        return self.backbone(image)

    def extract_enhanced_feature(
        self,
        image: torch.Tensor,
        return_region_weights: bool = False,
    ):
        feature = self.extract_backbone_feature(
            image
        )

        if not self.enable_regional_reweighting:
            if return_region_weights:
                return feature, None

            return feature

        return self.regional_reweighting(
            feature,
            return_weights=return_region_weights,
        )

    def forward(
        self,
        image: torch.Tensor,
        previous_image: Optional[torch.Tensor] = None,
        return_region_weights: bool = False,
        return_probabilities: bool = False,
    ) -> Dict[str, Optional[torch.Tensor]]:
        if return_region_weights:
            (
                enhanced_feature,
                region_weights,
            ) = self.extract_enhanced_feature(
                image,
                return_region_weights=True,
            )
        else:
            enhanced_feature = (
                self.extract_enhanced_feature(
                    image,
                    return_region_weights=False,
                )
            )
            region_weights = None

        previous_feature = None

        if (
            previous_image is not None
            and self.enable_temporal_branch
        ):
            previous_feature = (
                self.extract_enhanced_feature(
                    previous_image,
                    return_region_weights=False,
                )
            )

        output = self.prediction_head(
            feature=enhanced_feature,
            previous_feature=previous_feature,
            return_probabilities=return_probabilities,
        )

        output["enhanced_feature"] = (
            enhanced_feature
        )

        if return_region_weights:
            output["region_weights"] = (
                region_weights
            )

        return output

    def load_checkpoint(
        self,
        checkpoint_path: str,
        strict: bool = True,
    ):
        checkpoint_path = Path(
            checkpoint_path
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint does not exist: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        if isinstance(checkpoint, dict):
            if "model" in checkpoint:
                checkpoint = checkpoint["model"]

            elif "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]

        cleaned_state_dict = {}

        for key, value in checkpoint.items():
            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state_dict[key] = value

        self.load_state_dict(
            cleaned_state_dict,
            strict=strict,
        )


def build_oq_fernet(
    num_classes: int = 7,
    enable_regression: bool = True,
    enable_regional_reweighting: bool = True,
    enable_temporal_branch: bool = False,
    **kwargs,
):
    return OQFERNet(
        num_classes=num_classes,
        enable_regression=enable_regression,
        enable_regional_reweighting=enable_regional_reweighting,
        enable_temporal_branch=enable_temporal_branch,
        **kwargs,
    )


if __name__ == "__main__":
    model = OQFERNet(
        num_classes=7,
        enable_regression=True,
        enable_temporal_branch=False,
    )

    x = torch.randn(
        2,
        3,
        224,
        224,
    )

    output = model(
        x,
        return_region_weights=True,
        return_probabilities=True,
    )

    for key, value in output.items():
        if isinstance(value, torch.Tensor):
            print(key, value.shape)

        elif isinstance(value, dict):
            print(
                key,
                {
                    name: tensor.shape
                    for name, tensor in value.items()
                },
            )

        else:
            print(key, value)