from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import torch
from PIL import Image
from torchvision import transforms


def build_train_transform(
    image_size: int = 224,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
    horizontal_flip_prob: float = 0.5,
    random_erasing_prob: float = 0.25,
):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=horizontal_flip_prob),
            transforms.RandomResizedCrop(
                size=image_size,
                scale=(0.90, 1.00),
                ratio=(0.95, 1.05),
            ),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(
                p=random_erasing_prob,
                scale=(0.02, 0.15),
                ratio=(0.3, 3.3),
                value="random",
            ),
        ]
    )


def build_eval_transform(
    image_size: int = 224,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
):
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


@torch.no_grad()
def compute_dataset_statistics(
    image_paths: Iterable,
    image_size: int = 224,
    max_samples: Optional[int] = None,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    paths = list(image_paths)

    if max_samples is not None:
        paths = paths[:max_samples]

    if len(paths) == 0:
        raise ValueError("No images were provided for statistics computation.")

    preprocessing = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0

    for image_path in paths:
        image_path = Path(image_path)

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = preprocessing(image).double()

        channel_sum += tensor.sum(dim=(1, 2))
        channel_squared_sum += (tensor ** 2).sum(dim=(1, 2))
        pixel_count += tensor.shape[1] * tensor.shape[2]

    mean = channel_sum / pixel_count
    variance = channel_squared_sum / pixel_count - mean ** 2
    std = torch.sqrt(torch.clamp(variance, min=1e-12))

    mean_tuple = tuple(mean.tolist())
    std_tuple = tuple(std.tolist())

    return mean_tuple, std_tuple


def get_transform(
    split: str,
    image_size: int = 224,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
):
    split = split.lower()

    if split in {"train", "training"}:
        return build_train_transform(
            image_size=image_size,
            mean=mean,
            std=std,
        )

    if split in {"val", "validation", "test", "testing"}:
        return build_eval_transform(
            image_size=image_size,
            mean=mean,
            std=std,
        )

    raise ValueError(f"Unsupported split: {split}")