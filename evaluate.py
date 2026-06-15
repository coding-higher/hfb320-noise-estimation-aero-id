from __future__ import annotations

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import numpy as np

from analyze_formula69_reference_gap import run_formula69_gap_analysis
from models.dynamics import (
    LongitudinalDynamicsContext,
    build_initial_augmented_state,
    compute_formula69_baseline_history,
    build_longitudinal_dynamics_context,
    build_longitudinal_model_definition,
    observation_function,
)
from utils.config_loader import load_yaml_config, resolve_project_path
from utils.metrics import (
    max_absolute_error,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from utils.visualize import (
    plot_coefficient_baseline_comparison,
    plot_coefficient_history,
    plot_observation_fit,
    plot_paper_figure13_comparison,
)


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Evaluate the HFB-320 identification outputs against measured observations."
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=project_root / "configs" / "config_hfb320_paper_reproduction.yaml",
        help="Path to the data and experiment YAML configuration.",
    )
    parser.add_argument(
        "--ukf-config",
        type=Path,
        default=project_root / "configs" / "ukf_params_hfb320_paper_reproduction_200.yaml",
        help="Path to the UKF and solver YAML configuration.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional directory containing training outputs. Defaults to the configured processed_dir.",
    )
    return parser.parse_args()


def load_npz_dict(file_path: Path) -> dict[str, np.ndarray]:
    with np.load(file_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def write_csv(file_path: Path, headers: list[str], values: np.ndarray) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(values.tolist())


def build_dynamics_context(
    sequence_data: dict[str, np.ndarray],
    feature_data: dict[str, np.ndarray],
    model_definition,
    data_config: dict[str, object],
    ukf_config: dict[str, object],
) -> tuple[np.ndarray, LongitudinalDynamicsContext]:
    sequence_data["observation_columns"] = sequence_data["observation_columns"].tolist()
    sequence_data["control_columns"] = sequence_data["control_columns"].tolist()
    sequence_data["raw_feature_columns"] = feature_data["feature_columns"].tolist()
    sequence_data["raw_feature_map"] = feature_data["raw_features"]
    x0 = build_initial_augmented_state(
        sequence_data=sequence_data,
        model_definition=model_definition,
        coefficient_init=ukf_config["initialization"]["coefficient_init"],
        data_config=data_config,
        initialization_config=ukf_config["initialization"],
    )
    context = build_longitudinal_dynamics_context(
        sequence_data=sequence_data,
        feature_data=feature_data,
        initial_state=x0,
        model_definition=model_definition,
        data_config=data_config,
    )
    return x0, context


def summarize_metrics(
    observation_names: list[str],
    observed: np.ndarray,
    reconstructed: np.ndarray,
) -> list[dict[str, float | str]]:
    mae = mean_absolute_error(observed, reconstructed)
    rmse = root_mean_squared_error(observed, reconstructed)
    r2 = r2_score(observed, reconstructed)
    max_abs = max_absolute_error(observed, reconstructed)
    summary = []
    for idx, name in enumerate(observation_names):
        summary.append(
            {
                "name": name,
                "mae": float(mae[idx]),
                "rmse": float(rmse[idx]),
                "r2": float(r2[idx]),
                "max_abs_error": float(max_abs[idx]),
            }
        )
    return summary


def extract_named_columns(
    values: np.ndarray,
    available_names: list[str],
    target_names: list[str],
) -> np.ndarray:
    index_map = {name: idx for idx, name in enumerate(available_names)}
    missing = [name for name in target_names if name not in index_map]
    if missing:
        raise KeyError(f"Requested columns are not available: {missing}")
    indices = [index_map[name] for name in target_names]
    return np.asarray(values, dtype=float)[:, indices]


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_config = load_yaml_config(args.data_config)
    ukf_config = load_yaml_config(args.ukf_config)

    processed_dir = resolve_project_path(project_root, data_config["data"]["processed_dir"])
    input_dir = (
        resolve_project_path(project_root, args.input_dir)
        if args.input_dir is not None
        else processed_dir
    )
    identification_npz = processed_dir / "hfb320_identification.npz"
    feature_npz = processed_dir / "hfb320_longitudinal.npz"
    smoothing_npz = input_dir / "urtss_smoothing.npz"
    training_setup_json = input_dir / "training_setup.json"

    for required_path in [identification_npz, feature_npz, smoothing_npz, training_setup_json]:
        if not required_path.exists():
            raise FileNotFoundError(
                f"Missing required file: {required_path}. Run preprocess/train before evaluate."
            )

    sequence_data = load_npz_dict(identification_npz)
    feature_data = load_npz_dict(feature_npz)
    smoothing_data = load_npz_dict(smoothing_npz)
    training_setup = json.loads(training_setup_json.read_text(encoding="utf-8"))
    effective_ukf_config = deepcopy(ukf_config)
    initialization_summary = training_setup.get("initialization", {})
    effective_ukf_config.setdefault("initialization", {})["coefficient_seed_mode"] = (
        initialization_summary.get("coefficient_seed_mode", "zero")
    )

    model_definition = build_longitudinal_model_definition(data_config, effective_ukf_config)
    sequence_data["observation_columns"] = sequence_data["observation_columns"].tolist()
    sequence_data["control_columns"] = sequence_data["control_columns"].tolist()
    sequence_data["raw_feature_columns"] = feature_data["feature_columns"].tolist()
    sequence_data["raw_feature_map"] = feature_data["raw_features"]
    initial_state_values = training_setup.get("initial_augmented_state")
    if initial_state_values is None:
        _, dynamics_context = build_dynamics_context(
            sequence_data=sequence_data,
            feature_data=feature_data,
            model_definition=model_definition,
            data_config=data_config,
            ukf_config=effective_ukf_config,
        )
    else:
        dynamics_context = build_longitudinal_dynamics_context(
            sequence_data=sequence_data,
            feature_data=feature_data,
            initial_state=np.asarray(initial_state_values, dtype=float),
            model_definition=model_definition,
            data_config=data_config,
        )

    time = np.asarray(sequence_data["time"], dtype=float)
    controls = np.asarray(sequence_data["u_raw"], dtype=float)
    observations = np.asarray(sequence_data["y_raw"], dtype=float)
    smoothed_means = np.asarray(smoothing_data["smoothed_means"], dtype=float)
    coefficient_history = smoothed_means[:, model_definition.state_dim :]
    raw_features = np.asarray(feature_data["raw_features"], dtype=float)
    feature_columns = feature_data["feature_columns"].tolist()

    reconstructed_observations = np.asarray(
        [
            observation_function(
                smoothed_means[k],
                controls[k],
                model_definition=model_definition,
                context=dynamics_context,
            )
            for k in range(smoothed_means.shape[0])
        ],
        dtype=float,
    )

    observation_summary = summarize_metrics(
        observation_names=model_definition.observation_columns,
        observed=observations,
        reconstructed=reconstructed_observations,
    )

    coefficient_headers = ["T"] + model_definition.coefficient_names
    coefficient_matrix = np.column_stack([time, coefficient_history])
    coefficient_csv_path = input_dir / "identified_coefficients.csv"
    write_csv(coefficient_csv_path, coefficient_headers, coefficient_matrix)

    baseline_coefficient_names, baseline_coefficient_history = compute_formula69_baseline_history(
        raw_features=raw_features,
        feature_columns=feature_columns,
        observations=observations,
        observation_columns=model_definition.observation_columns,
        data_config=data_config,
    )
    identified_baseline_coefficients = extract_named_columns(
        values=coefficient_history,
        available_names=model_definition.coefficient_names,
        target_names=baseline_coefficient_names,
    )
    baseline_metric_summary = summarize_metrics(
        observation_names=baseline_coefficient_names,
        observed=baseline_coefficient_history,
        reconstructed=identified_baseline_coefficients,
    )
    baseline_comparison_headers = (
        ["T"]
        + [f"identified:{name}" for name in baseline_coefficient_names]
        + [f"baseline:{name}" for name in baseline_coefficient_names]
    )
    baseline_comparison_matrix = np.column_stack(
        [time, identified_baseline_coefficients, baseline_coefficient_history]
    )
    baseline_comparison_csv_path = input_dir / "formula69_baseline_comparison.csv"
    write_csv(
        baseline_comparison_csv_path,
        baseline_comparison_headers,
        baseline_comparison_matrix,
    )
    cm_gap_analysis = run_formula69_gap_analysis(
        time=time,
        baseline_names=baseline_coefficient_names,
        identified_baseline_coefficients=identified_baseline_coefficients,
        baseline_coefficient_history=baseline_coefficient_history,
        raw_feature_map={
            name: raw_features[:, idx]
            for idx, name in enumerate(feature_columns)
        },
        coefficient_history=coefficient_history,
        coefficient_names=model_definition.coefficient_names,
        control_history=controls,
        control_columns=model_definition.control_columns,
        dt=float(sequence_data["dt"][0]),
        output_dir=input_dir,
    )

    reconstruction_headers = (
        ["T"]
        + [f"measured:{name}" for name in model_definition.observation_columns]
        + [f"reconstructed:{name}" for name in model_definition.observation_columns]
    )
    reconstruction_matrix = np.column_stack([time, observations, reconstructed_observations])
    reconstruction_csv_path = input_dir / "observation_reconstruction.csv"
    write_csv(reconstruction_csv_path, reconstruction_headers, reconstruction_matrix)

    figure_outputs: dict[str, str] = {}
    plot_errors: list[str] = []
    coefficient_plot_path = input_dir / "identified_coefficients.png"
    observation_plot_path = input_dir / "observation_fit.png"
    baseline_plot_path = input_dir / "formula69_baseline_comparison.png"
    figure13_plot_path = input_dir / "figure13_paper_style.png"
    figure13_caption_path = input_dir / "figure13_caption.md"
    try:
        plot_coefficient_history(
            time=time,
            coefficient_history=coefficient_history,
            coefficient_names=model_definition.coefficient_names,
            output_path=coefficient_plot_path,
        )
        plot_observation_fit(
            time=time,
            observed=observations,
            reconstructed=reconstructed_observations,
            observation_names=model_definition.observation_columns,
            output_path=observation_plot_path,
        )
        plot_coefficient_baseline_comparison(
            time=time,
            identified=identified_baseline_coefficients,
            baseline=baseline_coefficient_history,
            coefficient_names=baseline_coefficient_names,
            output_path=baseline_plot_path,
        )
        plot_paper_figure13_comparison(
            time=time,
            identified=identified_baseline_coefficients,
            baseline=baseline_coefficient_history,
            coefficient_names=baseline_coefficient_names,
            metrics=baseline_metric_summary,
            output_path=figure13_plot_path,
        )
        figure13_lines = [
            "# Figure 13 Caption",
            "",
            (
                "Figure 13 compares the HFB-320 identified aerodynamic coefficients "
                "`CA`, `CN`, and `CM` against the direct-calculation Formula (69) baseline "
                f"using the completed {training_setup.get('noise_iteration', {}).get('iterations_completed', 0)}-iteration run."
            ),
            "",
            "Channel-level agreement for this run:",
        ]
        for metric in baseline_metric_summary:
            figure13_lines.append(
                f"- `{metric['name']}`: RMSE={metric['rmse']:.4f}, R2={metric['r2']:.3f}"
            )
        figure13_lines.extend(
            [
                "",
                "The plot uses the 0-60 s paper-style time window and compares the",
                "directly calculated coefficient history against the SRUKF/URTSS",
                "identified result to assess reconstruction accuracy and denoising quality.",
            ]
        )
        figure13_caption_path.write_text("\n".join(figure13_lines), encoding="utf-8")
        figure_outputs = {
            "coefficient_plot": str(coefficient_plot_path),
            "observation_fit_plot": str(observation_plot_path),
            "formula69_baseline_plot": str(baseline_plot_path),
            "figure13_plot": str(figure13_plot_path),
            "figure13_caption": str(figure13_caption_path),
        }
    except RuntimeError as exc:
        plot_errors.append(str(exc))

    evaluation_summary = {
        "experiment": training_setup["experiment"],
        "time_steps": int(time.shape[0]),
        "sample_time_s": float(sequence_data["dt"][0]),
        "noise_iteration": training_setup.get("noise_iteration", {}),
        "model_alignment": training_setup.get("model_alignment", {}),
        "observation_metrics": observation_summary,
        "coefficient_summary": {
            name: {
                "initial": float(coefficient_history[0, idx]),
                "final": float(coefficient_history[-1, idx]),
                "mean": float(np.mean(coefficient_history[:, idx])),
                "std": float(np.std(coefficient_history[:, idx])),
                "min": float(np.min(coefficient_history[:, idx])),
                "max": float(np.max(coefficient_history[:, idx])),
            }
            for idx, name in enumerate(model_definition.coefficient_names)
        },
        "formula69_baseline_validation": {
            "available": True,
            "baseline_name": "formula69_reference_with_measured_qdot",
            "qdot_used_as_observation": False,
            "qdot_used_only_for_reference_validation": True,
            "coefficient_metrics": baseline_metric_summary,
            "cm_gap_analysis": cm_gap_analysis,
        },
        "outputs": {
            "coefficient_csv": str(coefficient_csv_path),
            "reconstruction_csv": str(reconstruction_csv_path),
            "formula69_baseline_csv": str(baseline_comparison_csv_path),
            **cm_gap_analysis.get("outputs", {}),
            **figure_outputs,
        },
        "notes": (
            "True aerodynamic coefficients are not available in the current HFB-320 dataset. "
            "Evaluation therefore includes both measured-vs-reconstructed observation fit and "
            "a formula69 reference coefficient history built from the available angular-acceleration "
            "and acceleration measurements. This measured QDOT channel is used only for reference "
            "validation and is not part of the six-channel observation vector used by SRUKF/URTSS. "
            "The estimated dynamic states now use the paper-style body-axis coordinates [u, w, q, theta], "
            "while the reported observation fit remains in the paper-style six-channel measurement space. "
            f"Coefficient initialization mode: {training_setup.get('initialization', {}).get('coefficient_seed_mode', 'zero')}. "
            "The estimated coefficient states follow "
            "the paper-style augmented ordering [CA1, CN1, CM1, CA2, CN2, CM2, CA, CN, CM], "
            "so the full augmented state is arranged as [x, c1, c2, c]. "
            "CA/CN/CM are body-axis aerodynamic coefficients and the suffix states denote "
            "their first and second time derivatives."
        ),
        "plot_warnings": plot_errors,
    }

    summary_path = input_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(evaluation_summary, indent=2), encoding="utf-8")

    print("Evaluation completed.")
    print(f"Input dir: {input_dir}")
    print(f"Time steps: {time.shape[0]}")
    for metric in observation_summary:
        print(
            f"{metric['name']}: "
            f"MAE={metric['mae']:.6f}, "
            f"RMSE={metric['rmse']:.6f}, "
            f"R2={metric['r2']:.6f}, "
            f"MAX={metric['max_abs_error']:.6f}"
        )
    print(f"Coefficient states: {', '.join(model_definition.coefficient_names)}")
    print(f"Coefficient history saved to: {coefficient_csv_path}")
    print(f"Observation reconstruction saved to: {reconstruction_csv_path}")
    for metric in baseline_metric_summary:
        print(
            f"Formula69 baseline {metric['name']}: "
            f"MAE={metric['mae']:.6f}, "
            f"RMSE={metric['rmse']:.6f}, "
            f"R2={metric['r2']:.6f}, "
            f"MAX={metric['max_abs_error']:.6f}"
        )
    print(f"Formula69 baseline comparison saved to: {baseline_comparison_csv_path}")
    print(f"Evaluation summary saved to: {summary_path}")
    for key, output_path in cm_gap_analysis.get("outputs", {}).items():
        print(f"Formula69 gap analysis {key} saved to: {output_path}")
    if figure_outputs:
        print(f"Coefficient plot saved to: {coefficient_plot_path}")
        print(f"Observation fit plot saved to: {observation_plot_path}")
        print(f"Formula69 baseline plot saved to: {baseline_plot_path}")
        print(f"Figure 13 saved to: {figure13_plot_path}")
        print(f"Figure 13 caption saved to: {figure13_caption_path}")
    for warning in plot_errors:
        print(f"Plot warning: {warning}")


if __name__ == "__main__":
    main()
