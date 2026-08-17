import random
from typing import Optional, Tuple, Union

import torch


Number = Union[int, float]


def _validate_image_tensor(
    image: torch.Tensor,
):
    if image.ndim not in {3, 4}:
        raise ValueError(
            "Image must have shape [C, H, W] or [B, C, H, W]."
        )


def _to_batch(
    image: torch.Tensor,
) -> Tuple[torch.Tensor, bool]:
    if image.ndim == 3:
        return image.unsqueeze(0), True

    return image, False


def _restore_shape(
    image: torch.Tensor,
    was_single: bool,
) -> torch.Tensor:
    if was_single:
        return image.squeeze(0)

    return image


def _apply_rectangle(
    image: torch.Tensor,
    top: int,
    left: int,
    height: int,
    width: int,
    fill_value: Number = 0.0,
) -> torch.Tensor:
    _validate_image_tensor(image)

    batch, was_single = _to_batch(
        image
    )

    output = batch.clone()

    image_height = output.shape[-2]
    image_width = output.shape[-1]

    top = max(
        0,
        min(top, image_height),
    )

    left = max(
        0,
        min(left, image_width),
    )

    bottom = max(
        top,
        min(top + height, image_height),
    )

    right = max(
        left,
        min(left + width, image_width),
    )

    output[
        :,
        :,
        top:bottom,
        left:right,
    ] = fill_value

    return _restore_shape(
        output,
        was_single,
    )


def apply_eye_occlusion(
    image: torch.Tensor,
    vertical_range: Tuple[
        float,
        float,
    ] = (0.22, 0.45),
    horizontal_range: Tuple[
        float,
        float,
    ] = (0.12, 0.88),
    fill_value: Number = 0.0,
) -> torch.Tensor:
    _validate_image_tensor(image)

    height = image.shape[-2]
    width = image.shape[-1]

    top = int(
        height * vertical_range[0]
    )

    bottom = int(
        height * vertical_range[1]
    )

    left = int(
        width * horizontal_range[0]
    )

    right = int(
        width * horizontal_range[1]
    )

    return _apply_rectangle(
        image=image,
        top=top,
        left=left,
        height=bottom - top,
        width=right - left,
        fill_value=fill_value,
    )


def apply_mouth_occlusion(
    image: torch.Tensor,
    vertical_range: Tuple[
        float,
        float,
    ] = (0.62, 0.86),
    horizontal_range: Tuple[
        float,
        float,
    ] = (0.18, 0.82),
    fill_value: Number = 0.0,
) -> torch.Tensor:
    _validate_image_tensor(image)

    height = image.shape[-2]
    width = image.shape[-1]

    top = int(
        height * vertical_range[0]
    )

    bottom = int(
        height * vertical_range[1]
    )

    left = int(
        width * horizontal_range[0]
    )

    right = int(
        width * horizontal_range[1]
    )

    return _apply_rectangle(
        image=image,
        top=top,
        left=left,
        height=bottom - top,
        width=right - left,
        fill_value=fill_value,
    )


def apply_random_occlusion(
    image: torch.Tensor,
    area_ratio: Tuple[
        float,
        float,
    ] = (0.08, 0.20),
    aspect_ratio: Tuple[
        float,
        float,
    ] = (0.5, 2.0),
    fill_value: Number = 0.0,
    generator: Optional[
        random.Random
    ] = None,
) -> torch.Tensor:
    _validate_image_tensor(image)

    if generator is None:
        generator = random

    height = image.shape[-2]
    width = image.shape[-1]

    image_area = height * width

    target_area = image_area * (
        generator.uniform(
            area_ratio[0],
            area_ratio[1],
        )
    )

    ratio = generator.uniform(
        aspect_ratio[0],
        aspect_ratio[1],
    )

    occlusion_height = int(
        round(
            (target_area * ratio)
            ** 0.5
        )
    )

    occlusion_width = int(
        round(
            (target_area / ratio)
            ** 0.5
        )
    )

    occlusion_height = max(
        1,
        min(
            occlusion_height,
            height,
        ),
    )

    occlusion_width = max(
        1,
        min(
            occlusion_width,
            width,
        ),
    )

    max_top = (
        height
        - occlusion_height
    )

    max_left = (
        width
        - occlusion_width
    )

    top = generator.randint(
        0,
        max_top,
    )

    left = generator.randint(
        0,
        max_left,
    )

    return _apply_rectangle(
        image=image,
        top=top,
        left=left,
        height=occlusion_height,
        width=occlusion_width,
        fill_value=fill_value,
    )


def apply_occlusion(
    image: torch.Tensor,
    occlusion_type: str,
    fill_value: Number = 0.0,
    seed: Optional[int] = None,
) -> torch.Tensor:
    occlusion_type = (
        occlusion_type.lower()
    )

    if occlusion_type in {
        "none",
        "clean",
        "no_occlusion",
    }:
        return image.clone()

    if occlusion_type in {
        "eye",
        "eyes",
        "eye_occlusion",
    }:
        return apply_eye_occlusion(
            image=image,
            fill_value=fill_value,
        )

    if occlusion_type in {
        "mouth",
        "mouth_occlusion",
    }:
        return apply_mouth_occlusion(
            image=image,
            fill_value=fill_value,
        )

    if occlusion_type in {
        "random",
        "random_occlusion",
    }:
        generator = random.Random(
            seed
        )

        return apply_random_occlusion(
            image=image,
            fill_value=fill_value,
            generator=generator,
        )

    raise ValueError(
        f"Unsupported occlusion type: {occlusion_type}"
    )


class SyntheticOcclusion:
    def __init__(
        self,
        occlusion_type: str,
        probability: float = 1.0,
        fill_value: Number = 0.0,
        seed: Optional[int] = None,
    ):
        if not 0.0 <= probability <= 1.0:
            raise ValueError(
                "probability must be between 0 and 1."
            )

        self.occlusion_type = (
            occlusion_type
        )

        self.probability = (
            probability
        )

        self.fill_value = (
            fill_value
        )

        self.random_generator = (
            random.Random(seed)
        )

    def __call__(
        self,
        image: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.random_generator.random()
            > self.probability
        ):
            return image

        random_seed = (
            self.random_generator.randint(
                0,
                2**31 - 1,
            )
        )

        return apply_occlusion(
            image=image,
            occlusion_type=self.occlusion_type,
            fill_value=self.fill_value,
            seed=random_seed,
        )