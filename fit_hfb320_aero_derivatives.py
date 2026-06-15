from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils.config_loader import load_yaml_config, resolve_project_path
from utils.visualize import plot_noise_std_convergence

try:
    import matplotlib.pyplot as plt
except RuntimeError:
    plt = None


PAPER_TABLE4_REFERENCE = {
    "CD0": {"estimate": 0.1225, "sigma_percent": 1.30},
    "CDalpha": {"estimate": 0.3249, "sigma_percent": 1.17},
    "CDV": {"estimate": -0.0648, "sigma_percent": 2.08},
    "CL0": {"estimate": -0.0685, "sigma_percent": 29.51},
    "CLalpha": {"estimate": 4.2573, "sigma_percent": 1.13},
    "CLV": {"estimate": 0.1324, "sigma_percent": 12.94},
    "Cm0": {"estimate": 0.0977, "sigma_percent": 4.18},
    "Cmalpha": {"estimate": -0.9656, "sigma_percent": 1.36},
    "Cm_delta_e": {"estimate": -1.5497, "sigma_percent": 1.62},
    "Cmq": {"estimate": -37.3351, "sigma_percent": 2.48},
    "CmV": {"estimate": 0.0174, "sigma_percent": 21.44},
}


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Fit the HFB-320 aerodynamic derivatives in paper Eq. (70) and "
            "export coefficient uncertainty time histories from the URTSS outputs."
        )
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=project_root / "configs" / "config_hfb320_paper_reproduction.yaml",
        help="Path to the data and experiment YAML configuration.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional directory containing identified outputs. Defaults to processed_dir.",
    )
    parser.add_argument(
        "--cm-fit-mode",
        type=str,
        default="ols",
        choices=["ols", "hybrid_prior_regularized"],
        help=(
            "Regression mode for the Eq. (70) Cm fit. 'ols' preserves the current "
            "paper-style full-history least-squares behavior. "
            "'hybrid_prior_regularized' uses a weak data-derived prior built from "
            "the 28-48 s identified fit and the 38-43 s baseline static fit."
        ),
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default="",
        help="Optional suffix appended to all postprocess output filenames.",
    )
    return parser.parse_args()


def load_npz_dict(file_path: Path) -> dict[str, np.ndarray]:
    with np.load(file_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def load_csv_columns(file_path: Path) -> dict[str, np.ndarray]:
    with file_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"No rows found in {file_path}")
    headers = reader.fieldnames or []
    column_map: dict[str, list[float]] = {header: [] for header in headers}
    for row in rows:
        for header in headers:
            column_map[header].append(float(row[header]))
    return {header: np.asarray(values, dtype=float) for header, values in column_map.items()}


def write_csv(file_path: Path, headers: list[str], rows: list[list[object]]) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def load_training_setup(file_path: Path) -> dict[str, object]:
    return json.loads(file_path.read_text(encoding="utf-8"))


def relative_std_percent(estimate: float, std: float) -> float | None:
    if abs(estimate) < 1e-12:
        return None
    return abs(std / estimate) * 100.0


def solve_ols(
    response: np.ndarray,
    design_matrix: np.ndarray,
    parameter_names: list[str],
) -> dict[str, object]:
    y = np.asarray(response, dtype=float).reshape(-1)
    x = np.asarray(design_matrix, dtype=float)
    if x.ndim != 2:
        raise ValueError("Design matrix must be two-dimensional.")
    if y.shape[0] != x.shape[0]:
        raise ValueError("Response length and design matrix row count must match.")

    estimate, _, rank, singular_values = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ estimate
    residual = y - fitted
    num_samples, num_parameters = x.shape
    dof = max(num_samples - num_parameters, 1)
    residual_variance = float(np.dot(residual, residual) / dof)
    xtx_inv = np.linalg.pinv(x.T @ x)
    covariance = residual_variance * xtx_inv
    std = np.sqrt(np.clip(np.diag(covariance), a_min=0.0, a_max=None))

    return {
        "parameter_names": parameter_names,
        "estimate": estimate,
        "std": std,
        "covariance": covariance,
        "fitted": fitted,
        "residual": residual,
        "num_samples": int(num_samples),
        "rank": int(rank),
        "condition_number": float(
            singular_values[0] / singular_values[-1] if singular_values[-1] > 0.0 else np.inf
        ),
        "residual_variance": residual_variance,
    }


def solve_regularized_prior(
    response: np.ndarray,
    design_matrix: np.ndarray,
    parameter_names: list[str],
    *,
    prior_estimate: np.ndarray,
    regularization_lambda: float,
    regularization_weights: np.ndarray,
) -> dict[str, object]:
    y = np.asarray(response, dtype=float).reshape(-1)
    x = np.asarray(design_matrix, dtype=float)
    prior = np.asarray(prior_estimate, dtype=float).reshape(-1)
    weights = np.asarray(regularization_weights, dtype=float).reshape(-1)
    if x.ndim != 2:
        raise ValueError("Design matrix must be two-dimensional.")
    if y.shape[0] != x.shape[0]:
        raise ValueError("Response length and design matrix row count must match.")
    if prior.shape[0] != x.shape[1]:
        raise ValueError("Prior length must equal the number of design columns.")
    if weights.shape[0] != x.shape[1]:
        raise ValueError("Regularization weights length must equal the number of design columns.")

    regularization_matrix = np.diag(weights)
    lhs = x.T @ x + regularization_lambda * regularization_matrix
    rhs = x.T @ y + regularization_lambda * (regularization_matrix @ prior)
    estimate = np.linalg.solve(lhs, rhs)
    fitted = x @ estimate
    residual = y - fitted
    num_samples, num_parameters = x.shape
    dof = max(num_samples - num_parameters, 1)
    residual_variance = float(np.dot(residual, residual) / dof)
    covariance = residual_variance * np.linalg.pinv(lhs)
    std = np.sqrt(np.clip(np.diag(covariance), a_min=0.0, a_max=None))
    singular_values = np.linalg.svd(x, compute_uv=False)

    return {
        "parameter_names": parameter_names,
        "estimate": estimate,
        "std": std,
        "covariance": covariance,
        "fitted": fitted,
        "residual": residual,
        "num_samples": int(num_samples),
        "rank": int(np.linalg.matrix_rank(x)),
        "condition_number": float(
            singular_values[0] / singular_values[-1] if singular_values[-1] > 0.0 else np.inf
        ),
        "residual_variance": residual_variance,
        "prior_estimate": prior.tolist(),
        "regularization_lambda": float(regularization_lambda),
        "regularization_weights": weights.tolist(),
    }


def build_output_path(base_dir: Path, stem: str, suffix: str, extension: str) -> Path:
    if suffix:
        return base_dir / f"{stem}_{suffix}.{extension}"
    return base_dir / f"{stem}.{extension}"


def build_hybrid_cm_prior(
    *,
    time: np.ndarray,
    alpha: np.ndarray,
    tas: np.ndarray,
    elevator: np.ndarray,
    pitch_rate: np.ndarray,
    identified_cm: np.ndarray,
    input_dir: Path,
    reference_speed: float,
    reference_chord: float,
) -> dict[str, object]:
    comparison_csv = input_dir / "formula69_baseline_comparison.csv"
    if not comparison_csv.exists():
        raise FileNotFoundError(
            "hybrid_prior_regularized mode requires formula69_baseline_comparison.csv. "
            f"Missing file: {comparison_csv}"
        )
    baseline_columns = load_csv_columns(comparison_csv)
    if "baseline:CM" in baseline_columns:
        baseline_cm = baseline_columns["baseline:CM"]
    else:
        baseline_cm = baseline_columns["baselineCM"]

    speed_ratio = tas / reference_speed
    reduced_pitch_rate = pitch_rate * reference_chord / (2.0 * reference_speed)
    cm_design = np.column_stack(
        [np.ones_like(time), alpha, elevator, reduced_pitch_rate, speed_ratio]
    )
    focus_mask = (time >= 28.0 - 1e-6) & (time <= 48.0 + 1e-6)
    static_mask = (time >= 38.0 - 1e-6) & (time <= 43.0 + 1e-6)
    identified_focus_fit = solve_ols(
        identified_cm[focus_mask],
        cm_design[focus_mask],
        ["Cm0", "Cmalpha", "Cm_delta_e", "Cmq", "CmV"],
    )
    baseline_static_fit = solve_ols(
        baseline_cm[static_mask],
        cm_design[static_mask],
        ["Cm0", "Cmalpha", "Cm_delta_e", "Cmq", "CmV"],
    )
    prior_estimate = np.asarray(
        [
            identified_focus_fit["estimate"][0],
            baseline_static_fit["estimate"][1],
            baseline_static_fit["estimate"][2],
            identified_focus_fit["estimate"][3],
            identified_focus_fit["estimate"][4],
        ],
        dtype=float,
    )
    return {
        "prior_estimate": prior_estimate.tolist(),
        "regularization_lambda": 0.03,
        "regularization_weights": np.asarray([0.4, 1.2, 1.4, 0.2, 0.1], dtype=float).tolist(),
        "focus_window_s": [28.0, 48.0],
        "static_window_s": [38.0, 43.0],
        "identified_focus_fit": {
            "estimate": identified_focus_fit["estimate"].tolist(),
            "std": identified_focus_fit["std"].tolist(),
        },
        "baseline_static_fit": {
            "estimate": baseline_static_fit["estimate"].tolist(),
            "std": baseline_static_fit["std"].tolist(),
        },
    }


def export_markdown_table(
    file_path: Path,
    parameter_rows: list[dict[str, object]],
) -> None:
    lines = [
        "# HFB-320 Table 4 Style Regression Results",
        "",
        "| parameter | estimate | std | rel_std_percent | paper_reference | paper_sigma_percent | delta_vs_paper |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in parameter_rows:
        relative_std = row["relative_std_percent"]
        relative_text = f"{relative_std:.4f}" if relative_std is not None else "NA"
        paper_sigma = row["paper_sigma_percent"]
        paper_sigma_text = f"{paper_sigma:.2f}" if paper_sigma is not None else "NA"
        lines.append(
            "| "
            f"{row['parameter']} | "
            f"{row['estimate']:.6f} | "
            f"{row['std']:.6f} | "
            f"{relative_text} | "
            f"{row['paper_reference']:.6f} | "
            f"{paper_sigma_text} | "
            f"{row['delta_vs_paper']:.6f} |"
        )
    file_path.write_text("\n".join(lines), encoding="utf-8")


def build_noise_sigma_history(
    iteration_history: list[dict[str, object]],
    key: str,
    expected_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    iterations = np.asarray([entry["iteration"] for entry in iteration_history], dtype=float)
    sigma_rows: list[np.ndarray] = []
    for entry in iteration_history:
        diagonal = np.asarray(entry[key], dtype=float)[:expected_dim]
        sigma_rows.append(np.sqrt(np.clip(diagonal, a_min=1.0e-16, a_max=None)))
    sigma_matrix = np.vstack(sigma_rows)
    return iterations, sigma_matrix


def plot_coefficient_sigma(
    file_path: Path,
    time: np.ndarray,
    sigma_matrix: np.ndarray,
    names: list[str],
) -> str | None:
    if plt is None:
        return "matplotlib backend is unavailable in the current environment."
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 7), sharex=True)
    if len(names) == 1:
        axes = [axes]
    for idx, name in enumerate(names):
        axes[idx].plot(time, sigma_matrix[:, idx], linewidth=1.5)
        axes[idx].set_ylabel(name)
        axes[idx].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Smoothed Coefficient Standard Deviations")
    fig.tight_layout()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=180)
    plt.close(fig)
    return None


def plot_cm_regression_residual_timeseries(
    file_path: Path,
    time: np.ndarray,
    residual: np.ndarray,
    pitch_rate: np.ndarray,
    elevator: np.ndarray,
) -> str | None:
    if plt is None:
        return "matplotlib backend is unavailable in the current environment."
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.8), sharex=True)
    axes[0].plot(time, residual, color="tab:red", linewidth=1.4, label=r"$C_M - \hat{C}_M$")
    axes[0].axhline(0.0, color="black", linewidth=0.8, linestyle="--")
    axes[0].set_ylabel("Residual")
    axes[0].set_title("Cm Regression Residual Time History")
    axes[0].legend(loc="best")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim(0.0, 60.0)

    axes[1].plot(time, pitch_rate, color="tab:blue", linewidth=1.2)
    axes[1].set_ylabel("q")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_xlim(0.0, 60.0)

    axes[2].plot(time, elevator, color="tab:orange", linewidth=1.2)
    axes[2].set_ylabel(r"$\delta_e$")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True, alpha=0.3)
    axes[2].set_xlim(0.0, 60.0)

    fig.tight_layout()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=180)
    plt.close(fig)
    return None


def plot_design_correlation_heatmap(
    file_path: Path,
    design_matrix: np.ndarray,
    labels: list[str],
    *,
    title: str,
) -> str | None:
    if plt is None:
        return "matplotlib backend is unavailable in the current environment."
    matrix = np.asarray(design_matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("Design matrix for heatmap must be two-dimensional.")
    correlation = np.corrcoef(matrix, rowvar=False)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(correlation, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    ax.set_xticks(np.arange(len(labels)), labels=labels)
    ax.set_yticks(np.arange(len(labels)), labels=labels)
    ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for row in range(correlation.shape[0]):
        for col in range(correlation.shape[1]):
            ax.text(
                col,
                row,
                f"{correlation[row, col]:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=9,
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Correlation")
    fig.tight_layout()
    file_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(file_path, dpi=180)
    plt.close(fig)
    return None


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_config = load_yaml_config(args.data_config)
    processed_dir = resolve_project_path(project_root, data_config["data"]["processed_dir"])
    input_dir = (
        resolve_project_path(project_root, args.input_dir)
        if args.input_dir is not None
        else processed_dir
    )

    coefficient_csv = input_dir / "identified_coefficients.csv"
    smoothing_npz = input_dir / "urtss_smoothing.npz"
    training_setup_json = input_dir / "training_setup.json"
    iteration_history_json = input_dir / "qr_iteration_history.json"
    feature_npz = processed_dir / "hfb320_longitudinal.npz"

    required_paths = [
        coefficient_csv,
        smoothing_npz,
        training_setup_json,
        iteration_history_json,
        feature_npz,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(
                f"Missing required file: {path}. Run preprocess/train/evaluate before postprocess."
            )

    coefficient_columns = load_csv_columns(coefficient_csv)
    smoothing_data = load_npz_dict(smoothing_npz)
    feature_data = load_npz_dict(feature_npz)
    training_setup = load_training_setup(training_setup_json)
    iteration_history = json.loads(iteration_history_json.read_text(encoding="utf-8"))

    time = coefficient_columns["T"]
    coefficient_names = list(training_setup.get("coefficient_names", []))
    if not coefficient_names:
        coefficient_names = [name for name in coefficient_columns.keys() if name != "T"]

    missing_coefficients = [name for name in ["CA", "CN", "CM"] if name not in coefficient_columns]
    if missing_coefficients:
        raise KeyError(
            f"Missing required identified coefficient columns: {missing_coefficients} in {coefficient_csv}"
        )

    feature_columns = feature_data["feature_columns"].tolist()
    feature_map = {
        name: np.asarray(feature_data["raw_features"], dtype=float)[:, idx]
        for idx, name in enumerate(feature_columns)
    }

    tas = np.asarray(feature_map["TASCG"], dtype=float)
    alpha = np.asarray(feature_map["ALFCG"], dtype=float)
    pitch_rate = np.asarray(feature_map["Q"], dtype=float)
    elevator = np.asarray(feature_map["DELV"], dtype=float)
    reference_speed = float(data_config["dynamics"]["physical_constants"]["reference_speed"])
    reference_chord = float(data_config["dynamics"]["physical_constants"]["reference_chord"])

    speed_ratio = tas / reference_speed
    reduced_pitch_rate = pitch_rate * reference_chord / (2.0 * reference_speed)

    ca = coefficient_columns["CA"]
    cn = coefficient_columns["CN"]
    cm = coefficient_columns["CM"]
    # Body-axis coefficients to speed-axis coefficients.
    cd = ca * np.cos(alpha) + cn * np.sin(alpha)
    cl = cn * np.cos(alpha) - ca * np.sin(alpha)

    cd_design = np.column_stack([np.ones_like(time), alpha, speed_ratio])
    cl_design = np.column_stack([np.ones_like(time), alpha, speed_ratio])
    cm_design = np.column_stack(
        [np.ones_like(time), alpha, elevator, reduced_pitch_rate, speed_ratio]
    )

    cd_fit = solve_ols(cd, cd_design, ["CD0", "CDalpha", "CDV"])
    cl_fit = solve_ols(cl, cl_design, ["CL0", "CLalpha", "CLV"])
    cm_fit_mode_metadata: dict[str, object] | None = None
    if args.cm_fit_mode == "hybrid_prior_regularized":
        cm_fit_mode_metadata = build_hybrid_cm_prior(
            time=time,
            alpha=alpha,
            tas=tas,
            elevator=elevator,
            pitch_rate=pitch_rate,
            identified_cm=cm,
            input_dir=input_dir,
            reference_speed=reference_speed,
            reference_chord=reference_chord,
        )
        cm_fit = solve_regularized_prior(
            cm,
            cm_design,
            ["Cm0", "Cmalpha", "Cm_delta_e", "Cmq", "CmV"],
            prior_estimate=np.asarray(cm_fit_mode_metadata["prior_estimate"], dtype=float),
            regularization_lambda=float(cm_fit_mode_metadata["regularization_lambda"]),
            regularization_weights=np.asarray(
                cm_fit_mode_metadata["regularization_weights"], dtype=float
            ),
        )
    else:
        cm_fit = solve_ols(cm, cm_design, ["Cm0", "Cmalpha", "Cm_delta_e", "Cmq", "CmV"])

    parameter_rows: list[dict[str, object]] = []
    for fit_result in [cd_fit, cl_fit, cm_fit]:
        for idx, parameter_name in enumerate(fit_result["parameter_names"]):
            estimate = float(fit_result["estimate"][idx])
            std = float(fit_result["std"][idx])
            reference_entry = PAPER_TABLE4_REFERENCE.get(parameter_name, {})
            paper_reference = float(reference_entry.get("estimate", np.nan))
            delta_vs_paper = estimate - paper_reference
            parameter_rows.append(
                {
                    "parameter": parameter_name,
                    "estimate": estimate,
                    "std": std,
                    "relative_std_percent": relative_std_percent(estimate, std),
                    "paper_reference": paper_reference,
                    "paper_sigma_percent": reference_entry.get("sigma_percent"),
                    "delta_vs_paper": delta_vs_paper,
                }
            )

    table_csv_path = build_output_path(
        input_dir, "table4_aero_parameter_estimates", args.output_tag, "csv"
    )
    table_json_path = build_output_path(
        input_dir, "table4_aero_parameter_estimates", args.output_tag, "json"
    )
    table_md_path = build_output_path(
        input_dir, "table4_aero_parameter_estimates", args.output_tag, "md"
    )
    write_csv(
        table_csv_path,
        [
            "parameter",
            "estimate",
            "std",
            "relative_std_percent",
            "paper_reference",
            "paper_sigma_percent",
            "delta_vs_paper",
        ],
        [
            [
                row["parameter"],
                row["estimate"],
                row["std"],
                row["relative_std_percent"] if row["relative_std_percent"] is not None else "",
                row["paper_reference"],
                row["paper_sigma_percent"] if row["paper_sigma_percent"] is not None else "",
                row["delta_vs_paper"],
            ]
            for row in parameter_rows
        ],
    )
    table_json_path.write_text(json.dumps(parameter_rows, indent=2), encoding="utf-8")
    export_markdown_table(table_md_path, parameter_rows)

    regression_series_csv = build_output_path(
        input_dir, "equation70_regression_series", args.output_tag, "csv"
    )
    write_csv(
        regression_series_csv,
        [
            "T",
            "alpha",
            "V",
            "V_over_Vref",
            "delta_e",
            "q",
            "qbar",
            "CA",
            "CN",
            "CM",
            "CD",
            "CD_fit",
            "CL",
            "CL_fit",
            "CM_fit",
        ],
        np.column_stack(
            [
                time,
                alpha,
                tas,
                speed_ratio,
                elevator,
                pitch_rate,
                reduced_pitch_rate,
                ca,
                cn,
                cm,
                cd,
                cd_fit["fitted"],
                cl,
                cl_fit["fitted"],
                cm_fit["fitted"],
            ]
        ).tolist(),
    )

    smoothed_covariances = np.asarray(smoothing_data["smoothed_covariances"], dtype=float)
    state_columns = list(training_setup.get("state_columns", data_config["identification_dataset"]["state_columns"]))
    state_dim = len(state_columns)
    coefficient_index_map = {name: idx for idx, name in enumerate(coefficient_names)}
    covariance_indices = [
        state_dim + coefficient_index_map[name]
        for name in ["CA", "CN", "CM"]
    ]
    coefficient_covariance = smoothed_covariances[:, covariance_indices][:, :, covariance_indices]
    coefficient_sigma = np.sqrt(
        np.clip(
            np.diagonal(coefficient_covariance, axis1=1, axis2=2),
            a_min=0.0,
            a_max=None,
        )
    )

    coefficient_sigma_csv = build_output_path(
        input_dir, "coefficient_uncertainty_timeseries", args.output_tag, "csv"
    )
    write_csv(
        coefficient_sigma_csv,
        ["T", "sigma_CA", "sigma_CN", "sigma_CM"],
        np.column_stack([time, coefficient_sigma]).tolist(),
    )

    coefficient_sigma_plot = build_output_path(
        input_dir, "coefficient_uncertainty_timeseries", args.output_tag, "png"
    )
    plot_warning = plot_coefficient_sigma(
        coefficient_sigma_plot,
        time=time,
        sigma_matrix=coefficient_sigma,
        names=["sigma_CA", "sigma_CN", "sigma_CM"],
    )
    cm_residual_plot_warning = None
    design_heatmap_warning = None

    cm_residual_plot = build_output_path(
        input_dir, "cm_regression_residual_timeseries", args.output_tag, "png"
    )
    cm_design_heatmap = build_output_path(
        input_dir, "cm_eq70_design_correlation_heatmap", args.output_tag, "png"
    )
    cm_residual_plot_warning = plot_cm_regression_residual_timeseries(
        cm_residual_plot,
        time=time,
        residual=np.asarray(cm_fit["residual"], dtype=float),
        pitch_rate=pitch_rate,
        elevator=elevator,
    )
    # The intercept column is constant, so it is excluded from the correlation heatmap.
    design_heatmap_warning = plot_design_correlation_heatmap(
        cm_design_heatmap,
        design_matrix=cm_design[:, 1:],
        labels=["alpha", "delta_e", "qbar", "V/Vref"],
        title="Eq. (70) Cm Design Correlation Heatmap",
    )

    figure11_process_noise_plot = build_output_path(
        input_dir, "figure11_process_noise_convergence", args.output_tag, "png"
    )
    figure12_measurement_noise_plot = build_output_path(
        input_dir, "figure12_measurement_noise_convergence", args.output_tag, "png"
    )
    process_noise_iterations, process_noise_sigma = build_noise_sigma_history(
        iteration_history,
        key="updated_process_noise_diag",
        expected_dim=10,
    )
    measurement_noise_iterations, measurement_noise_sigma = build_noise_sigma_history(
        iteration_history,
        key="updated_measurement_noise_diag",
        expected_dim=6,
    )
    plot_noise_std_convergence(
        iterations=process_noise_iterations,
        sigma_matrix=process_noise_sigma,
        output_path=figure11_process_noise_plot,
        title="Figure 11. HFB-320 Process Noise Std Convergence",
        ylabel=r"$q_i$",
        labels=[f"q{idx + 1}" for idx in range(process_noise_sigma.shape[1])],
        y_limits=(1.0e-4, 1.0e2),
    )
    plot_noise_std_convergence(
        iterations=measurement_noise_iterations,
        sigma_matrix=measurement_noise_sigma,
        output_path=figure12_measurement_noise_plot,
        title="Figure 12. HFB-320 Measurement Noise Std Convergence",
        ylabel=r"$r_i$",
        labels=[f"r{idx + 1}" for idx in range(measurement_noise_sigma.shape[1])],
        y_limits=(1.0e-4, 1.0e1),
    )

    summary = {
        "input_dir": str(input_dir),
        "processed_dir": str(processed_dir),
        "regression": {
            "CD": {
                "parameter_names": cd_fit["parameter_names"],
                "estimate": cd_fit["estimate"].tolist(),
                "std": cd_fit["std"].tolist(),
                "rank": cd_fit["rank"],
                "condition_number": cd_fit["condition_number"],
                "residual_variance": cd_fit["residual_variance"],
            },
            "CL": {
                "parameter_names": cl_fit["parameter_names"],
                "estimate": cl_fit["estimate"].tolist(),
                "std": cl_fit["std"].tolist(),
                "rank": cl_fit["rank"],
                "condition_number": cl_fit["condition_number"],
                "residual_variance": cl_fit["residual_variance"],
            },
            "Cm": {
                "parameter_names": cm_fit["parameter_names"],
                "estimate": cm_fit["estimate"].tolist(),
                "std": cm_fit["std"].tolist(),
                "rank": cm_fit["rank"],
                "condition_number": cm_fit["condition_number"],
                "residual_variance": cm_fit["residual_variance"],
                "fit_mode": args.cm_fit_mode,
                "fit_mode_metadata": cm_fit_mode_metadata,
            },
        },
        "outputs": {
            "table4_csv": str(table_csv_path),
            "table4_json": str(table_json_path),
            "table4_markdown": str(table_md_path),
            "equation70_regression_series_csv": str(regression_series_csv),
            "coefficient_sigma_csv": str(coefficient_sigma_csv),
            "coefficient_sigma_plot": str(coefficient_sigma_plot),
            "cm_residual_plot": str(cm_residual_plot),
            "cm_design_correlation_heatmap": str(cm_design_heatmap),
            "figure11_process_noise_plot": str(figure11_process_noise_plot),
            "figure12_measurement_noise_plot": str(figure12_measurement_noise_plot),
        },
        "output_tag": args.output_tag,
        "plot_warning": plot_warning,
        "cm_residual_plot_warning": cm_residual_plot_warning,
        "cm_design_heatmap_warning": design_heatmap_warning,
    }
    summary_path = build_output_path(
        input_dir, "paper_reproduction_postprocess_summary", args.output_tag, "json"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Postprocess completed.")
    print(f"Input dir: {input_dir}")
    print(f"Eq. (70) parameter table saved to: {table_md_path}")
    print(f"Regression series saved to: {regression_series_csv}")
    print(f"Coefficient uncertainty saved to: {coefficient_sigma_csv}")
    print(f"Cm residual plot saved to: {cm_residual_plot}")
    print(f"Cm design heatmap saved to: {cm_design_heatmap}")
    print(f"Figure 11 saved to: {figure11_process_noise_plot}")
    print(f"Figure 12 saved to: {figure12_measurement_noise_plot}")
    print(f"Postprocess summary saved to: {summary_path}")
    if plot_warning:
        print(f"Plot warning: {plot_warning}")
    if cm_residual_plot_warning:
        print(f"Cm residual plot warning: {cm_residual_plot_warning}")
    if design_heatmap_warning:
        print(f"Cm design heatmap warning: {design_heatmap_warning}")


if __name__ == "__main__":
    main()
