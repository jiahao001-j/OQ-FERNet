import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import torch
import yaml

from train import build_model


def load_config(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def count_parameters(model):
    total = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    trainable = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    return total, trainable


def get_model_size_mb(
    model,
):
    with tempfile.NamedTemporaryFile(
        suffix=".pth",
        delete=False,
    ) as temporary_file:
        temp_path = temporary_file.name

    try:
        torch.save(
            model.state_dict(),
            temp_path,
        )

        size_bytes = os.path.getsize(
            temp_path
        )

    finally:
        if os.path.exists(
            temp_path
        ):
            os.remove(
                temp_path
            )

    return (
        size_bytes
        / (1024 ** 2)
    )


def compute_flops_with_thop(
    model,
    dummy_input,
):
    try:
        from thop import profile

        flops, _ = profile(
            model,
            inputs=(
                dummy_input,
            ),
            verbose=False,
        )

        return float(
            flops
        )

    except ImportError:
        return None


def compute_flops_with_profiler(
    model,
    dummy_input,
):
    activities = [
        torch.profiler.ProfilerActivity.CPU
    ]

    if dummy_input.device.type == "cuda":
        activities.append(
            torch.profiler.ProfilerActivity.CUDA
        )

    with torch.profiler.profile(
        activities=activities,
        with_flops=True,
    ) as profiler:
        with torch.no_grad():
            model(
                dummy_input
            )

    total_flops = 0

    for event in profiler.key_averages():
        if event.flops is not None:
            total_flops += event.flops

    if total_flops == 0:
        return None

    return float(
        total_flops
    )


@torch.no_grad()
def measure_latency(
    model,
    dummy_input,
    warmup_iterations=50,
    test_iterations=500,
):
    model.eval()

    for _ in range(
        warmup_iterations
    ):
        model(
            dummy_input
        )

    if dummy_input.device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    for _ in range(
        test_iterations
    ):
        model(
            dummy_input
        )

    if dummy_input.device.type == "cuda":
        torch.cuda.synchronize()

    end_time = time.perf_counter()

    elapsed = (
        end_time
        - start_time
    )

    average_seconds = (
        elapsed
        / test_iterations
    )

    latency_ms = (
        average_seconds
        * 1000.0
    )

    batch_size = dummy_input.shape[0]

    fps = (
        batch_size
        / average_seconds
    )

    return latency_ms, fps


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
        default=None,
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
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

    if args.device is None:
        device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    else:
        device = torch.device(
            args.device
        )

    model = build_model(
        config
    )

    if args.checkpoint is not None:
        checkpoint = torch.load(
            args.checkpoint,
            map_location="cpu",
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

    model.eval()

    image_size = config[
        "dataset"
    ].get(
        "image_size",
        224,
    )

    batch_size = config.get(
        "efficiency",
        {},
    ).get(
        "batch_size",
        1,
    )

    dummy_input = torch.randn(
        batch_size,
        3,
        image_size,
        image_size,
        device=device,
    )

    total_parameters, trainable_parameters = (
        count_parameters(
            model
        )
    )

    model_size_mb = (
        get_model_size_mb(
            model
        )
    )

    flops = compute_flops_with_thop(
        model,
        dummy_input,
    )

    flops_method = "thop"

    if flops is None:
        flops = compute_flops_with_profiler(
            model,
            dummy_input,
        )

        flops_method = "torch_profiler"

    efficiency_config = config.get(
        "efficiency",
        {},
    )

    warmup_iterations = efficiency_config.get(
        "warmup_iterations",
        50,
    )

    test_iterations = efficiency_config.get(
        "test_iterations",
        500,
    )

    latency_ms, fps = measure_latency(
        model=model,
        dummy_input=dummy_input,
        warmup_iterations=warmup_iterations,
        test_iterations=test_iterations,
    )

    results = {
        "parameters": total_parameters,
        "parameters_m": (
            total_parameters
            / 1e6
        ),
        "trainable_parameters": trainable_parameters,
        "trainable_parameters_m": (
            trainable_parameters
            / 1e6
        ),
        "flops": flops,
        "flops_g": (
            flops / 1e9
            if flops is not None
            else None
        ),
        "flops_method": flops_method,
        "model_size_mb": model_size_mb,
        "inference_time_ms": latency_ms,
        "fps": fps,
        "batch_size": batch_size,
        "input_size": image_size,
        "device": str(
            device
        ),
        "warmup_iterations": warmup_iterations,
        "test_iterations": test_iterations,
    }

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