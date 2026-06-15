from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.config_loader import load_yaml_config, resolve_project_path
from utils.data_loader import (
    DEFAULT_LONGITUDINAL_COLUMNS,
    load_hfb320_ascii,
    save_identification_dataset,
    save_preprocessed_dataset,
)
from utils.visualize import plot_paper_figure9_inputs, plot_paper_figure10_outputs


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    default_config = project_root / "configs" / "config_hfb320_paper_reproduction.yaml"

    parser = argparse.ArgumentParser(
        description="Load and preprocess the HFB-320 longitudinal identification dataset."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=default_config,
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--features",
        type=str,
        default="",
        help="Optional comma-separated feature list overriding the YAML config.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    config = load_yaml_config(args.config)

    data_cfg = config["data"]
    preprocess_cfg = config["preprocessing"]
    sequence_cfg = config["identification_dataset"]

    input_path = resolve_project_path(project_root, data_cfg["input_path"])
    output_dir = resolve_project_path(project_root, data_cfg["processed_dir"])
    feature_columns = [
        item.strip() for item in args.features.split(",") if item.strip()
    ] or preprocess_cfg.get("feature_columns", list(DEFAULT_LONGITUDINAL_COLUMNS))
    control_columns = sequence_cfg["control_columns"]
    observation_columns = sequence_cfg["observation_columns"]

    dataset = load_hfb320_ascii(input_path)
    feature_metadata = save_preprocessed_dataset(
        dataset=dataset,
        output_dir=output_dir,
        feature_columns=feature_columns,
    )
    identification_metadata = save_identification_dataset(
        dataset=dataset,
        output_dir=output_dir,
        control_columns=control_columns,
        observation_columns=observation_columns,
    )

    time = dataset.time
    elevator = dataset.values[:, dataset.index_map["DELV"]]
    thrust = dataset.values[:, dataset.index_map["THRUST"]]
    measured_outputs = dataset.values[
        :,
        [dataset.index_map[name] for name in observation_columns],
    ]
    plot_paper_figure9_inputs(
        time=time,
        elevator=elevator,
        thrust=thrust,
        output_path=output_dir / "figure9_hfb320_inputs.png",
    )
    plot_paper_figure10_outputs(
        time=time,
        measured_outputs=measured_outputs,
        observation_names=observation_columns,
        output_path=output_dir / "figure10_hfb320_outputs.png",
    )

    print("Preprocessing completed.")
    print(f"Config file: {args.config}")
    print(f"Input file: {input_path}")
    print(f"Selected features: {', '.join(feature_columns)}")
    print(f"Control vector u_k: {', '.join(control_columns)}")
    print(f"Observation vector y_k: {', '.join(observation_columns)}")
    print(f"Samples: {int(feature_metadata['time_summary']['num_samples'])}")
    print(
        "Time span: "
        f"{feature_metadata['time_summary']['time_start_s']:.2f}s -> "
        f"{feature_metadata['time_summary']['time_end_s']:.2f}s"
    )
    print(
        "Mean sampling interval: "
        f"{feature_metadata['time_summary']['dt_mean_s']:.4f}s"
    )
    print("Saved feature outputs:")
    for name, path in feature_metadata["outputs"].items():
        print(f"  - {name}: {path}")
    print("Saved identification outputs:")
    for name, path in identification_metadata["outputs"].items():
        print(f"  - {name}: {path}")
    print(f"Figure 9 saved to: {output_dir / 'figure9_hfb320_inputs.png'}")
    print(f"Figure 10 saved to: {output_dir / 'figure10_hfb320_outputs.png'}")
    print("Feature normalization summary:")
    print(json.dumps(feature_metadata["normalization"], indent=2))
    print("Identification normalization summary:")
    print(json.dumps(identification_metadata["normalization"], indent=2))


if __name__ == "__main__":
    main()
