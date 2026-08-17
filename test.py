import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from datasets.rafdb import RAFDBDataset
from datasets.affectnet import AffectNetDataset
from datasets.transforms import build_eval_transform

from models.oq_fernet import OQFERNet

from utils.metrics import (
    ClassificationMetricTracker,
    RegressionMetricTracker,
)

from utils.occlusion import apply_occlusion
from train import collate_samples, build_model


def load_config(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def build_test_dataset(
    config,
    mean,
    std,
):
    dataset_name = config[
        "experiment"
    ]["dataset"].lower()

    dataset_config = config[
        "dataset"
    ]

    transform = build_eval_transform(
        image_size=dataset_config.get(
            "image_size",
            224,
        ),
        mean=mean,
        std=std,
    )

    if "raf" in dataset_name:
        return RAFDBDataset(
            root=dataset_config["root"],
            split="test",
            transform=transform,
        )

    if "affectnet" in dataset_name:
        return AffectNetDataset(
            root=dataset_config["root"],
            split="validation",
            transform=transform,
            use_intensity=True,
        )

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


@torch.no_grad()
def run_test(
    model,
    loader,
    device,
    occlusion_type="none",
):
    model.eval()

    classification_tracker = ClassificationMetricTracker(
        num_classes=model.num_classes,
        device=device,
    )

    regression_tracker = RegressionMetricTracker()

    for batch_index, batch in enumerate(loader):
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        if occlusion_type != "none":
            occluded_images = []

            for image_index, image in enumerate(
                images
            ):
                seed = (
                    batch_index * images.size(0)
                    + image_index
                )

                occluded_image = apply_occlusion(
                    image=image,
                    occlusion_type=occlusion_type,
                    seed=seed,
                )

                occluded_images.append(
                    occluded_image
                )

            images = torch.stack(
                occluded_images,
                dim=0,
            )

        output = model(
            images
        )

        classification_tracker.update(
            output["logits"],
            labels,
        )

        intensity_targets = batch.get(
            "intensity"
        )

        if (
            intensity_targets is not None
            and output["intensity"] is not None
        ):
            intensity_targets = intensity_targets.to(
                device,
                non_blocking=True,
            )

            regression_tracker.update(
                output["intensity"],
                intensity_targets,
            )

    results = classification_tracker.compute()

    regression_results = (
        regression_tracker.compute()
    )

    results.update(
        regression_results
    )

    return results


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--occlusion",
        type=str,
        default="none",
        choices=[
            "none",
            "eye",
            "mouth",
            "random",
        ],
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    config = load_config(
        args.config
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
    )

    normalization = checkpoint.get(
        "normalization"
    )

    if normalization is None:
        raise KeyError(
            "Normalization statistics are missing from checkpoint."
        )

    mean = normalization[
        "mean"
    ]

    std = normalization[
        "std"
    ]

    dataset = build_test_dataset(
        config,
        mean,
        std,
    )

    loader = DataLoader(
        dataset,
        batch_size=config.get(
            "evaluation",
            {},
        ).get(
            "batch_size",
            64,
        ),
        shuffle=False,
        num_workers=config[
            "training"
        ].get(
            "num_workers",
            8,
        ),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_samples,
    )

    model = build_model(
        config
    )

    state_dict = checkpoint.get(
        "model",
        checkpoint,
    )

    model.load_state_dict(
        state_dict,
        strict=True,
    )

    model = model.to(
        device
    )

    results = run_test(
        model=model,
        loader=loader,
        device=device,
        occlusion_type=args.occlusion,
    )

    print(
        json.dumps(
            results,
            indent=2,
        )
    )

    if args.output is not None:
        output_path = Path(
            args.output
        )

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                results,
                file,
                indent=2,
            )


if __name__ == "__main__":
    main()