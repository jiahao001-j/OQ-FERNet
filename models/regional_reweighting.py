from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OcclusionAwareRegionalReweighting(nn.Module):
    def __init__(
        self,
        channels: int = 160,
        num_regions: int = 3,
        kernel_size: int = 3,
    ):
        super().__init__()

        if num_regions != 3:
            raise ValueError(
                "OQ-FERNet uses exactly three facial regions."
            )

        if kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be odd."
            )

        self.channels = channels
        self.num_regions = num_regions

        self.region_attention = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            bias=False,
        )

        self.sigmoid = nn.Sigmoid()

    def split_regions(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(
                "Input feature must have shape [B, C, H, W]."
            )

        height = x.shape[2]

        if height < 3:
            raise ValueError(
                "Feature height must be at least 3."
            )

        base_size = height // 3
        remainder = height % 3

        upper_end = base_size
        middle_end = base_size * 2

        if remainder == 1:
            middle_end += 1

        elif remainder == 2:
            upper_end += 1
            middle_end += 2

        upper = x[:, :, :upper_end, :]
        middle = x[:, :, upper_end:middle_end, :]
        lower = x[:, :, middle_end:, :]

        return upper, middle, lower

    @staticmethod
    def regional_descriptor(
        region: torch.Tensor,
    ) -> torch.Tensor:
        return F.adaptive_avg_pool2d(
            region,
            output_size=1,
        ).flatten(1)

    def generate_region_weights(
        self,
        descriptors: torch.Tensor,
    ) -> torch.Tensor:
        if descriptors.ndim != 3:
            raise ValueError(
                "Descriptors must have shape [B, R, C]."
            )

        region_response = descriptors.mean(
            dim=-1,
            keepdim=False,
        )

        region_response = region_response.unsqueeze(1)

        weights = self.region_attention(
            region_response
        )

        weights = self.sigmoid(weights)

        weights = weights.squeeze(1)

        return weights

    def forward(
        self,
        x: torch.Tensor,
        return_weights: bool = False,
    ):
        upper, middle, lower = self.split_regions(x)

        upper_descriptor = self.regional_descriptor(
            upper
        )
        middle_descriptor = self.regional_descriptor(
            middle
        )
        lower_descriptor = self.regional_descriptor(
            lower
        )

        descriptors = torch.stack(
            [
                upper_descriptor,
                middle_descriptor,
                lower_descriptor,
            ],
            dim=1,
        )

        weights = self.generate_region_weights(
            descriptors
        )

        upper_weight = weights[:, 0].view(
            -1,
            1,
            1,
            1,
        )

        middle_weight = weights[:, 1].view(
            -1,
            1,
            1,
            1,
        )

        lower_weight = weights[:, 2].view(
            -1,
            1,
            1,
            1,
        )

        weighted_upper = upper * upper_weight
        weighted_middle = middle * middle_weight
        weighted_lower = lower * lower_weight

        enhanced_feature = torch.cat(
            [
                weighted_upper,
                weighted_middle,
                weighted_lower,
            ],
            dim=2,
        )

        if not return_weights:
            return enhanced_feature

        weight_dict: Dict[str, torch.Tensor] = {
            "upper": weights[:, 0],
            "middle": weights[:, 1],
            "lower": weights[:, 2],
        }

        return enhanced_feature, weight_dict


if __name__ == "__main__":
    module = OcclusionAwareRegionalReweighting(
        channels=160
    )

    x = torch.randn(4, 160, 14, 14)

    feature, weights = module(
        x,
        return_weights=True,
    )

    print(feature.shape)

    for name, value in weights.items():
        print(name, value.shape)