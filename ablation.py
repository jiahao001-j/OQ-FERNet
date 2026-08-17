import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from train import run_experiment


ABLATION_VARIANTS = {
    "without_regional_and_quantitative": {
        "regional": False,
        "regression": False,
    },
    "without_regional": {
        "regional": False,
        "regression": True,
    },
    "without_quantitative": {
        "regional": True,
        "regression": False,
    },
    "full": {
        "regional": True,
        "regression": True,
    },
}


def load_config(path):
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def aggregate(values):
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(values)
    ]

    if len(values) == 0:
        return {
            "mean": None,
            "std": None,
        }

    return {
        "mean": float(
            np.mean(values)
        ),
        "std": float(
            np.std(
                values,
                ddof=0,
            )
        ),
    }


def run_ablation_for_config(
    config,
    output_root,
):
    dataset_name = config[
        "experiment"
    ]["dataset"]

    seeds = config.get(
        "evaluation",
        {},
    ).get(
        "multi_seed",
        {},
    ).get(
        "seeds",
        [0, 1, 2, 3, 4],
    )

    dataset_results = {}

    for variant_name, settings in ABLATION_VARIANTS.items():
        variant_results = []

        variant_output = (
            Path(output_root)
            / dataset_name
            / variant_name
        )

        print(
            f"Running {dataset_name} | {variant_name}"
        )

        for seed in seeds:
            metrics = run_experiment(
                config=copy.deepcopy(
                    config
                ),
                seed=seed,
                enable_regional_reweighting=settings[
                    "regional"
                ],
                enable_regression=settings[
                    "regression"
                ],
                output_dir_override=str(
                    variant_output
                ),
            )

            variant_results.append(
                metrics
            )

        metric_names = [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "mae",
            "mse",
            "rmse",
        ]

        aggregated = {}

        for metric_name in metric_names:
            values = [
                result.get(
                    metric_name,
                    float("nan"),
                )
                for result in variant_results
            ]

            aggregated[
                metric_name
            ] = aggregate(
                values
            )

        dataset_results[
            variant_name
        ] = {
            "individual_runs": variant_results,
            "aggregate": aggregated,
        }

    return dataset_results


def save_csv(
    results,
    path,
):
    path = Path(
        path
    )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fields = [
        "dataset",
        "variant",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
        "mae_mean",
        "mae_std",
        "mse_mean",
        "mse_std",
        "rmse_mean",
        "rmse_std",
    ]

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )

        writer.writeheader()

        for dataset_name, variants in results.items():
            for variant_name, data in variants.items():
                aggregate_data = data[
                    "aggregate"
                ]

                row = {
                    "dataset": dataset_name,
                    "variant": variant_name,
                }

                for metric in [
                    "accuracy",
                    "macro_f1",
                    "mae",
                    "mse",
                    "rmse",
                ]:
                    row[
                        f"{metric}_mean"
                    ] = aggregate_data[
                        metric
                    ]["mean"]

                    row[
                        f"{metric}_std"
                    ] = aggregate_data[
                        metric
                    ]["std"]

                writer.writerow(
                    row
                )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--configs",
        nargs="+",
        required=True,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/ablation",
    )

    args = parser.parse_args()

    all_results = {}

    for config_path in args.configs:
        config = load_config(
            config_path
        )

        dataset_name = config[
            "experiment"
        ]["dataset"]

        results = run_ablation_for_config(
            config=config,
            output_root=args.output_dir,
        )

        all_results[
            dataset_name
        ] = results

    output_root = Path(
        args.output_dir
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        output_root / "ablation_results.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            all_results,
            file,
            indent=2,
        )

    save_csv(
        all_results,
        output_root / "ablation_results.csv",
    )

    print(
        json.dumps(
            all_results,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()