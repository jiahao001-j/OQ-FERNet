from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn


class ConvBNAct(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        stride: int = 1,
        groups: int = 1,
        activation: bool = True,
    ):
        padding = kernel_size // 2

        layers = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]

        if activation:
            layers.append(nn.SiLU(inplace=True))

        super().__init__(*layers)


class UniversalInvertedBottleneck(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        expansion_ratio: float = 4.0,
        kernel_size: int = 3,
    ):
        super().__init__()

        hidden_channels = int(round(in_channels * expansion_ratio))

        self.use_residual = (
            stride == 1 and in_channels == out_channels
        )

        self.expand = ConvBNAct(
            in_channels=in_channels,
            out_channels=hidden_channels,
            kernel_size=1,
            stride=1,
        )

        self.depthwise = ConvBNAct(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=hidden_channels,
        )

        self.project = ConvBNAct(
            in_channels=hidden_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            activation=False,
        )

        self.out_activation = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        x = self.expand(x)
        x = self.depthwise(x)
        x = self.project(x)

        if self.use_residual:
            x = x + identity

        x = self.out_activation(x)

        return x


class UIBStage(nn.Sequential):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_blocks: int,
        first_stride: int,
        expansion_ratio: float = 4.0,
        kernel_size: int = 3,
    ):
        blocks = []

        blocks.append(
            UniversalInvertedBottleneck(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=first_stride,
                expansion_ratio=expansion_ratio,
                kernel_size=kernel_size,
            )
        )

        for _ in range(1, num_blocks):
            blocks.append(
                UniversalInvertedBottleneck(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    stride=1,
                    expansion_ratio=expansion_ratio,
                    kernel_size=kernel_size,
                )
            )

        super().__init__(*blocks)


class MobileNetV4ConvS(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        feature_dim: int = 160,
        expansion_ratio: float = 4.0,
        pretrained: bool = False,
        checkpoint_path: Optional[str] = None,
    ):
        super().__init__()

        self.feature_dim = feature_dim

        self.stem = ConvBNAct(
            in_channels=in_channels,
            out_channels=16,
            kernel_size=3,
            stride=1,
        )

        self.stage1 = UIBStage(
            in_channels=16,
            out_channels=24,
            num_blocks=2,
            first_stride=2,
            expansion_ratio=expansion_ratio,
        )

        self.stage2 = UIBStage(
            in_channels=24,
            out_channels=48,
            num_blocks=4,
            first_stride=2,
            expansion_ratio=expansion_ratio,
        )

        self.stage3 = UIBStage(
            in_channels=48,
            out_channels=96,
            num_blocks=6,
            first_stride=2,
            expansion_ratio=expansion_ratio,
        )

        self.stage4 = UIBStage(
            in_channels=96,
            out_channels=160,
            num_blocks=3,
            first_stride=2,
            expansion_ratio=expansion_ratio,
        )

        if feature_dim == 160:
            self.final_projection = nn.Identity()
        else:
            self.final_projection = ConvBNAct(
                in_channels=160,
                out_channels=feature_dim,
                kernel_size=1,
                stride=1,
            )

        self._initialize_weights()

        if pretrained:
            if checkpoint_path is None:
                raise ValueError(
                    "checkpoint_path must be provided when pretrained=True."
                )

            self.load_pretrained(checkpoint_path)

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def load_pretrained(self, checkpoint_path: str):
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Checkpoint does not exist: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
        )

        if isinstance(checkpoint, dict):
            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            elif "model" in checkpoint:
                checkpoint = checkpoint["model"]

        cleaned_state_dict = {}

        for key, value in checkpoint.items():
            if key.startswith("backbone."):
                key = key[len("backbone."):]

            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state_dict[key] = value

        self.load_state_dict(
            cleaned_state_dict,
            strict=False,
        )

    def forward_features(self, x: torch.Tensor):
        features = {}

        x = self.stem(x)
        features["stem"] = x

        x = self.stage1(x)
        features["stage1"] = x

        x = self.stage2(x)
        features["stage2"] = x

        x = self.stage3(x)
        features["stage3"] = x

        x = self.stage4(x)
        features["stage4"] = x

        x = self.final_projection(x)
        features["final"] = x

        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x)
        return features["final"]


def mobilenetv4_conv_s(
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None,
    **kwargs,
):
    return MobileNetV4ConvS(
        pretrained=pretrained,
        checkpoint_path=checkpoint_path,
        **kwargs,
    )


if __name__ == "__main__":
    model = MobileNetV4ConvS()

    x = torch.randn(2, 3, 224, 224)

    features = model.forward_features(x)

    for name, feature in features.items():
        print(name, feature.shape)