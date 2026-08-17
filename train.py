import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from datasets.rafdb import RAFDBDataset
from datasets.affectnet import AffectNetDataset
from datasets.transforms import (
    build_train_transform,
    build_eval_transform,
    compute_dataset_statistics,
)

from models.oq_fernet import OQFERNet
from utils.losses import MultiTaskLoss
from utils.metrics import (
    ClassificationMetricTracker,
    RegressionMetricTracker,
)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def collate_samples(batch):
    images = torch.stack(
        [item["image"] for item in batch],
        dim=0,
    )

    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long,
    )

    output = {
        "image": images,
        "label": labels,
    }

    intensities = [
        item.get("intensity")
        for item in batch
    ]

    if all(value is not None for value in intensities):
        output["intensity"] = torch.tensor(
            intensities,
            dtype=torch.float32,
        )

    if all("path" in item for item in batch):
        output["path"] = [
            item["path"]
            for item in batch
        ]

    return output


def build_raw_dataset(
    config: Dict,
    split: str,
):
    dataset_name = config["experiment"]["dataset"].lower()
    dataset_config = config["dataset"]

    if "raf" in dataset_name:
        return RAFDBDataset(
            root=dataset_config["root"],
            split=split,
            transform=None,
        )

    if "affectnet" in dataset_name:
        return AffectNetDataset(
            root=dataset_config["root"],
            split=split,
            transform=None,
            use_intensity=True,
        )

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


def get_normalization_statistics(
    config: Dict,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    raw_train_dataset = build_raw_dataset(
        config,
        split="train",
    )

    image_size = config["dataset"].get(
        "image_size",
        224,
    )

    mean, std = compute_dataset_statistics(
        raw_train_dataset.get_image_paths(),
        image_size=image_size,
    )

    return mean, std


def build_datasets(
    config: Dict,
    mean,
    std,
):
    dataset_name = config["experiment"]["dataset"].lower()
    dataset_config = config["dataset"]

    image_size = dataset_config.get(
        "image_size",
        224,
    )

    train_transform = build_train_transform(
        image_size=image_size,
        mean=mean,
        std=std,
    )

    eval_transform = build_eval_transform(
        image_size=image_size,
        mean=mean,
        std=std,
    )

    if "raf" in dataset_name:
        train_dataset = RAFDBDataset(
            root=dataset_config["root"],
            split="train",
            transform=train_transform,
        )

        eval_dataset = RAFDBDataset(
            root=dataset_config["root"],
            split="test",
            transform=eval_transform,
        )

        return train_dataset, eval_dataset

    if "affectnet" in dataset_name:
        train_dataset = AffectNetDataset(
            root=dataset_config["root"],
            split="train",
            transform=train_transform,
            use_intensity=True,
        )

        eval_dataset = AffectNetDataset(
            root=dataset_config["root"],
            split="validation",
            transform=eval_transform,
            use_intensity=True,
        )

        return train_dataset, eval_dataset

    raise ValueError(
        f"Unsupported dataset: {dataset_name}"
    )


def build_model(
    config: Dict,
    enable_regional_reweighting: Optional[bool] = None,
    enable_regression: Optional[bool] = None,
):
    model_config = config["model"]

    if enable_regional_reweighting is None:
        enable_regional_reweighting = model_config[
            "regional_reweighting"
        ].get(
            "enabled",
            True,
        )

    if enable_regression is None:
        enable_regression = model_config[
            "prediction_head"
        ]["regression"].get(
            "enabled",
            False,
        )

    backbone_config = model_config.get(
        "backbone",
        {},
    )

    checkpoint = backbone_config.get(
        "checkpoint",
        None,
    )

    use_pretrained = (
        backbone_config.get("pretrained", False)
        and checkpoint is not None
    )

    model = OQFERNet(
        num_classes=model_config[
            "prediction_head"
        ]["classification"].get(
            "num_classes",
            7,
        ),
        feature_dim=160,
        dropout=model_config[
            "prediction_head"
        ].get(
            "dropout",
            0.3,
        ),
        region_kernel_size=model_config[
            "regional_reweighting"
        ].get(
            "attention",
            {},
        ).get(
            "kernel_size",
            3,
        ),
        enable_regional_reweighting=enable_regional_reweighting,
        enable_regression=enable_regression,
        enable_temporal_branch=model_config.get(
            "temporal_branch",
            {},
        ).get(
            "enabled",
            False,
        ),
        backbone_pretrained=use_pretrained,
        backbone_checkpoint=checkpoint,
    )

    return model


def build_optimizer(
    model: torch.nn.Module,
    config: Dict,
):
    optimizer_config = config["training"]["optimizer"]

    name = optimizer_config[
        "name"
    ].lower()

    if name != "adamw":
        raise ValueError(
            f"Unsupported optimizer: {name}"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config[
            "learning_rate"
        ],
        weight_decay=optimizer_config[
            "weight_decay"
        ],
    )

    return optimizer


def build_scheduler(
    optimizer,
    config: Dict,
):
    scheduler_config = config["training"]["scheduler"]

    name = scheduler_config[
        "name"
    ].lower()

    if name not in {
        "cosine",
        "cosineannealing",
    }:
        raise ValueError(
            f"Unsupported scheduler: {name}"
        )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["training"]["epochs"],
        eta_min=scheduler_config.get(
            "min_learning_rate",
            1e-6,
        ),
    )

    return scheduler


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    use_amp,
):
    model.train()

    total_loss_sum = 0.0
    classification_loss_sum = 0.0
    regression_loss_sum = 0.0
    sample_count = 0

    classification_tracker = ClassificationMetricTracker(
        num_classes=model.num_classes,
        device=device,
    )

    regression_tracker = RegressionMetricTracker()

    for batch in loader:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        intensity_targets = batch.get(
            "intensity"
        )

        if intensity_targets is not None:
            intensity_targets = intensity_targets.to(
                device,
                non_blocking=True,
            )

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.cuda.amp.autocast(
            enabled=use_amp
        ):
            output = model(images)

            losses = criterion(
                logits=output["logits"],
                labels=labels,
                intensity_predictions=output["intensity"],
                intensity_targets=intensity_targets,
            )

            loss = losses["total_loss"]

        scaler.scale(
            loss
        ).backward()

        scaler.step(
            optimizer
        )

        scaler.update()

        batch_size = images.size(0)

        total_loss_sum += (
            losses["total_loss"].item()
            * batch_size
        )

        classification_loss_sum += (
            losses["classification_loss"].item()
            * batch_size
        )

        regression_loss_sum += (
            losses["regression_loss"].item()
            * batch_size
        )

        sample_count += batch_size

        classification_tracker.update(
            output["logits"],
            labels,
        )

        if (
            output["intensity"] is not None
            and intensity_targets is not None
        ):
            regression_tracker.update(
                output["intensity"],
                intensity_targets,
            )

    metrics = classification_tracker.compute()

    regression_metrics = regression_tracker.compute()

    metrics.update(
        regression_metrics
    )

    metrics["total_loss"] = (
        total_loss_sum
        / max(sample_count, 1)
    )

    metrics["classification_loss"] = (
        classification_loss_sum
        / max(sample_count, 1)
    )

    metrics["regression_loss"] = (
        regression_loss_sum
        / max(sample_count, 1)
    )

    return metrics


@torch.no_grad()
def evaluate(
    model,
    loader,
    criterion,
    device,
):
    model.eval()

    classification_tracker = ClassificationMetricTracker(
        num_classes=model.num_classes,
        device=device,
    )

    regression_tracker = RegressionMetricTracker()

    total_loss_sum = 0.0
    sample_count = 0

    for batch in loader:
        images = batch["image"].to(
            device,
            non_blocking=True,
        )

        labels = batch["label"].to(
            device,
            non_blocking=True,
        )

        intensity_targets = batch.get(
            "intensity"
        )

        if intensity_targets is not None:
            intensity_targets = intensity_targets.to(
                device,
                non_blocking=True,
            )

        output = model(
            images
        )

        losses = criterion(
            logits=output["logits"],
            labels=labels,
            intensity_predictions=output["intensity"],
            intensity_targets=intensity_targets,
        )

        batch_size = images.size(0)

        total_loss_sum += (
            losses["total_loss"].item()
            * batch_size
        )

        sample_count += batch_size

        classification_tracker.update(
            output["logits"],
            labels,
        )

        if (
            output["intensity"] is not None
            and intensity_targets is not None
        ):
            regression_tracker.update(
                output["intensity"],
                intensity_targets,
            )

    metrics = classification_tracker.compute()

    regression_metrics = regression_tracker.compute()

    metrics.update(
        regression_metrics
    )

    metrics["total_loss"] = (
        total_loss_sum
        / max(sample_count, 1)
    )

    return metrics


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    metrics,
    mean,
    std,
    config,
    seed,
):
    checkpoint = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "metrics": metrics,
        "normalization": {
            "mean": mean,
            "std": std,
        },
        "config": config,
        "seed": seed,
    }

    torch.save(
        checkpoint,
        path,
    )


def run_experiment(
    config: Dict,
    seed: int,
    enable_regional_reweighting: Optional[bool] = None,
    enable_regression: Optional[bool] = None,
    output_dir_override: Optional[str] = None,
):
    config = copy.deepcopy(
        config
    )

    set_seed(seed)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    if output_dir_override is None:
        output_dir = Path(
            config["experiment"]["output_dir"]
        ) / f"seed_{seed}"
    else:
        output_dir = Path(
            output_dir_override
        ) / f"seed_{seed}"

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    mean, std = get_normalization_statistics(
        config
    )

    train_dataset, eval_dataset = build_datasets(
        config,
        mean,
        std,
    )

    training_config = config[
        "training"
    ]

    train_loader = DataLoader(
        train_dataset,
        batch_size=training_config[
            "batch_size"
        ],
        shuffle=True,
        num_workers=training_config.get(
            "num_workers",
            8,
        ),
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_samples,
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=config.get(
            "evaluation",
            {},
        ).get(
            "batch_size",
            training_config["batch_size"],
        ),
        shuffle=False,
        num_workers=training_config.get(
            "num_workers",
            8,
        ),
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_samples,
    )

    model = build_model(
        config,
        enable_regional_reweighting=enable_regional_reweighting,
        enable_regression=enable_regression,
    ).to(device)

    actual_regression_enabled = (
        model.enable_regression
    )

    lambda_regression = config[
        "training"
    ]["loss"].get(
        "total",
        {},
    ).get(
        "lambda_regression",
        0.5,
    )

    criterion = MultiTaskLoss(
        lambda_regression=lambda_regression,
        enable_regression=actual_regression_enabled,
        regression_loss="mse",
    ).to(device)

    optimizer = build_optimizer(
        model,
        config,
    )

    scheduler = build_scheduler(
        optimizer,
        config,
    )

    use_amp = (
        training_config.get(
            "mixed_precision",
            True,
        )
        and device.type == "cuda"
    )

    scaler = torch.cuda.amp.GradScaler(
        enabled=use_amp
    )

    epochs = training_config[
        "epochs"
    ]

    best_f1 = -1.0
    best_metrics = None

    history = []

    for epoch in range(
        1,
        epochs + 1,
    ):
        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )

        eval_metrics = evaluate(
            model=model,
            loader=eval_loader,
            criterion=criterion,
            device=device,
        )

        scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "eval": eval_metrics,
        }

        history.append(
            epoch_record
        )

        print(
            f"Epoch {epoch:03d}/{epochs:03d} "
            f"Train Loss: {train_metrics['total_loss']:.4f} "
            f"Eval Acc: {eval_metrics['accuracy']:.4f} "
            f"Eval F1: {eval_metrics['macro_f1']:.4f}"
        )

        if eval_metrics[
            "macro_f1"
        ] > best_f1:
            best_f1 = eval_metrics[
                "macro_f1"
            ]

            best_metrics = copy.deepcopy(
                eval_metrics
            )

            save_checkpoint(
                output_dir / "best.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                eval_metrics,
                mean,
                std,
                config,
                seed,
            )

        save_checkpoint(
            output_dir / "last.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            eval_metrics,
            mean,
            std,
            config,
            seed,
        )

    with open(
        output_dir / "history.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            history,
            file,
            indent=2,
        )

    with open(
        output_dir / "best_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            best_metrics,
            file,
            indent=2,
        )

    return best_metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--all-seeds",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_config(
        args.config
    )

    configured_seeds = config.get(
        "evaluation",
        {},
    ).get(
        "multi_seed",
        {},
    ).get(
        "seeds",
        [0],
    )

    if args.all_seeds:
        seeds = configured_seeds

    elif args.seed is not None:
        seeds = [args.seed]

    else:
        seeds = [configured_seeds[0]]

    results = {}

    for seed in seeds:
        results[str(seed)] = run_experiment(
            config=config,
            seed=seed,
        )

    print(
        json.dumps(
            results,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()