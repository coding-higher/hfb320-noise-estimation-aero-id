from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from models.dynamics import (
    LongitudinalDynamicsContext,
    build_initial_augmented_state,
    build_initial_covariances,
    build_longitudinal_dynamics_context,
    build_longitudinal_model_definition,
)
from models.filters import (
    compute_smoothed_residuals,
    estimate_noise_covariance_from_residuals,
    run_srukf_forward_pass,
    run_urtss_backward_smoothing,
)
from utils.config_loader import load_yaml_config, resolve_project_path


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="Initialize the HFB-320 aerodynamic coefficient identification pipeline."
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
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory for training outputs. Defaults to the configured processed_dir.",
    )
    parser.add_argument(
        "--coefficient-seed-mode",
        type=str,
        default=None,
        help="Optional override for initialization.coefficient_seed_mode, such as zero or formula69.",
    )
    parser.add_argument(
        "--experiment-tag",
        type=str,
        default=None,
        help="Optional tag appended to the experiment name in the saved training summary.",
    )
    return parser.parse_args()


def load_npz_dict(file_path: Path) -> dict[str, np.ndarray]:
    with np.load(file_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def run_single_identification_pass(
    sequence_data: dict[str, np.ndarray],
    model_definition,
    initial_mean: np.ndarray,
    initial_covariance: np.ndarray,
    process_noise: np.ndarray,
    measurement_noise: np.ndarray,
    ukf_params: dict[str, float],
    context: LongitudinalDynamicsContext,
):
    filter_result = run_srukf_forward_pass(
        sequence_data=sequence_data,
        model_definition=model_definition,
        initial_mean=initial_mean,
        initial_covariance=initial_covariance,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
        ukf_params=ukf_params,
        context=context,
    )
    smoothing_result = run_urtss_backward_smoothing(
        sequence_data=sequence_data,
        model_definition=model_definition,
        forward_pass=filter_result,
        process_noise=process_noise,
        ukf_params=ukf_params,
        context=context,
    )
    residual_result = compute_smoothed_residuals(
        sequence_data=sequence_data,
        model_definition=model_definition,
        smoothing_result=smoothing_result,
        context=context,
    )
    return filter_result, smoothing_result, residual_result


def frobenius_norm_delta(current: np.ndarray, previous: np.ndarray) -> float:
    delta = np.asarray(current, dtype=float) - np.asarray(previous, dtype=float)
    if delta.ndim <= 1:
        return float(np.linalg.norm(delta))
    return float(np.linalg.norm(delta, ord="fro"))


def mean_abs_residual(residuals: np.ndarray) -> list[float]:
    return np.mean(np.abs(residuals), axis=0).tolist()


def format_iteration_progress(
    iteration: int,
    max_iterations: int,
    log_likelihood: float,
    process_residual_mean: float,
    measurement_residual_mean: float,
    x0_delta_norm: float,
    p0_delta_norm: float,
    q_delta_norm: float,
    r_delta_norm: float,
    converged: bool,
) -> str:
    progress = iteration + 1
    status = "converged" if converged else "running"
    return (
        f"[train] iteration {progress}/{max_iterations} | "
        f"logL={log_likelihood:.6f} | "
        f"proc_res={process_residual_mean:.6e} | "
        f"meas_res={measurement_residual_mean:.6e} | "
        f"dx0={x0_delta_norm:.6e} | "
        f"dP0={p0_delta_norm:.6e} | "
        f"dQ={q_delta_norm:.6e} | "
        f"dR={r_delta_norm:.6e} | "
        f"status={status}"
    )


def mean_covariance(covariances: np.ndarray) -> np.ndarray:
    covariance_array = np.asarray(covariances, dtype=float)
    if covariance_array.ndim != 3:
        raise ValueError("Covariance history must be a three-dimensional array.")
    return np.mean(covariance_array, axis=0)


def regularize_covariance(
    covariance: np.ndarray,
    variance_floor: float,
    force_diagonal: bool,
) -> np.ndarray:
    covariance_array = 0.5 * (np.asarray(covariance, dtype=float) + np.asarray(covariance, dtype=float).T)
    if force_diagonal:
        return np.diag(np.maximum(np.diag(covariance_array), variance_floor))
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_array)
    clipped_eigenvalues = np.maximum(eigenvalues, variance_floor)
    regularized = eigenvectors @ np.diag(clipped_eigenvalues) @ eigenvectors.T
    return 0.5 * (regularized + regularized.T)


def lock_covariance_indices_to_zero(
    covariance: np.ndarray,
    locked_zero_indices: list[int] | None = None,
) -> np.ndarray:
    covariance_array = np.array(covariance, dtype=float, copy=True)
    if locked_zero_indices:
        zero_indices = np.asarray(locked_zero_indices, dtype=int)
        covariance_array[zero_indices, :] = 0.0
        covariance_array[:, zero_indices] = 0.0
    return covariance_array


def embed_subcovariance(
    matrix_dim: int,
    indices: np.ndarray,
    subcovariance: np.ndarray,
) -> np.ndarray:
    full_covariance = np.zeros((matrix_dim, matrix_dim), dtype=float)
    full_covariance[np.ix_(indices, indices)] = np.asarray(subcovariance, dtype=float)
    return full_covariance


def estimate_paper_process_noise_covariance(
    model_definition,
    smoothed_covariances: np.ndarray,
    variance_floor: float,
    force_diagonal: bool,
) -> np.ndarray:
    covariance_array = np.asarray(smoothed_covariances, dtype=float)
    if covariance_array.ndim != 3:
        raise ValueError("Smoothed covariance history must be a three-dimensional array.")
    if covariance_array.shape[0] < 2:
        raise ValueError(
            "Paper-style Q update requires at least two smoothed covariance samples "
            "so that the average can be formed over k=1..N."
        )
    paper_indices = np.asarray(model_definition.paper_process_noise_indices, dtype=int)
    # Paper Eq. (59) averages P_{k|N}^{x1x1} over k=1..N, so the k=0 term is excluded.
    x1_covariances = covariance_array[1:, paper_indices][:, :, paper_indices]
    averaged_x1_covariance = mean_covariance(x1_covariances)
    regularized_x1_covariance = regularize_covariance(
        covariance=averaged_x1_covariance,
        variance_floor=variance_floor,
        force_diagonal=force_diagonal,
    )
    return embed_subcovariance(
        matrix_dim=model_definition.augmented_dim,
        indices=paper_indices,
        subcovariance=regularized_x1_covariance,
    )


def estimate_paper_measurement_noise_covariance(
    measurement_residuals: np.ndarray,
    variance_floor: float,
    force_diagonal: bool,
) -> np.ndarray:
    residual_array = np.asarray(measurement_residuals, dtype=float)
    if residual_array.ndim != 2:
        raise ValueError("Measurement residuals must be a two-dimensional array.")
    if residual_array.shape[0] == 0:
        raise ValueError("Measurement residuals must contain at least one sample.")
    second_moment = residual_array.T @ residual_array / float(residual_array.shape[0])
    return regularize_covariance(
        covariance=second_moment,
        variance_floor=variance_floor,
        force_diagonal=force_diagonal,
    )


def named_diagonal_values(diagonal: np.ndarray, names: list[str], index_map: dict[str, int]) -> list[float]:
    return [float(diagonal[index_map[name]]) for name in names]


def estimate_paper_initial_state(
    smoothed_means: np.ndarray,
) -> np.ndarray:
    mean_array = np.asarray(smoothed_means, dtype=float)
    if mean_array.ndim != 2:
        raise ValueError("Smoothed state history must be a two-dimensional array.")
    if mean_array.shape[0] == 0:
        raise ValueError("Smoothed state history must contain at least one sample.")
    return np.array(mean_array[0], dtype=float, copy=True)


def estimate_paper_initial_covariance(
    smoothed_covariances: np.ndarray,
    variance_floor: float,
    force_diagonal: bool,
) -> np.ndarray:
    covariance_array = np.asarray(smoothed_covariances, dtype=float)
    if covariance_array.ndim != 3:
        raise ValueError("Smoothed covariance history must be a three-dimensional array.")
    if covariance_array.shape[0] == 0:
        raise ValueError("Smoothed covariance history must contain at least one sample.")
    return regularize_covariance(
        covariance=covariance_array[0],
        variance_floor=variance_floor,
        force_diagonal=force_diagonal,
    )


def relax_mean(
    previous_mean: np.ndarray,
    target_mean: np.ndarray,
    relaxation: float,
) -> np.ndarray:
    alpha = float(np.clip(relaxation, 0.0, 1.0))
    return (1.0 - alpha) * np.asarray(previous_mean, dtype=float) + alpha * np.asarray(
        target_mean,
        dtype=float,
    )


def max_relative_vector_delta(
    current: np.ndarray,
    previous: np.ndarray,
    eps: float = 1e-12,
) -> float:
    current_array = np.asarray(current, dtype=float).reshape(-1)
    previous_array = np.asarray(previous, dtype=float).reshape(-1)
    scale = np.maximum(np.maximum(np.abs(current_array), np.abs(previous_array)), eps)
    return float(np.max(np.abs(current_array - previous_array) / scale))


def relax_covariance(
    previous_covariance: np.ndarray,
    target_covariance: np.ndarray,
    relaxation: float,
    variance_floor: float,
    force_diagonal: bool,
    locked_zero_indices: list[int] | None = None,
) -> np.ndarray:
    alpha = float(np.clip(relaxation, 0.0, 1.0))
    blended_covariance = (1.0 - alpha) * np.asarray(previous_covariance, dtype=float) + alpha * np.asarray(
        target_covariance,
        dtype=float,
    )
    blended_covariance = lock_covariance_indices_to_zero(
        covariance=blended_covariance,
        locked_zero_indices=locked_zero_indices,
    )
    regularized_covariance = regularize_covariance(
        covariance=blended_covariance,
        variance_floor=variance_floor,
        force_diagonal=force_diagonal,
    )
    return lock_covariance_indices_to_zero(
        covariance=regularized_covariance,
        locked_zero_indices=locked_zero_indices,
    )


def max_relative_diagonal_delta(
    current: np.ndarray,
    previous: np.ndarray,
    eps: float = 1e-12,
) -> float:
    current_diagonal = np.diag(np.asarray(current, dtype=float))
    previous_diagonal = np.diag(np.asarray(previous, dtype=float))
    scale = np.maximum(np.maximum(np.abs(current_diagonal), np.abs(previous_diagonal)), eps)
    return float(np.max(np.abs(current_diagonal - previous_diagonal) / scale))


def resolve_noise_update_mode(
    solver_cfg: dict[str, object],
    force_diagonal_noise: bool,
) -> str:
    default_mode = "stable_diagonal" if force_diagonal_noise else "full_covariance"
    mode = str(solver_cfg.get("noise_update_mode", default_mode)).strip().lower()
    valid_modes = {"stable_diagonal", "paper_like", "full_covariance"}
    if mode not in valid_modes:
        raise ValueError(
            f"Unsupported solver.noise_update_mode: {mode}. "
            f"Expected one of {sorted(valid_modes)}."
        )
    if mode == "stable_diagonal" and not force_diagonal_noise:
        raise ValueError(
            "solver.noise_update_mode='stable_diagonal' requires "
            "solver.force_diagonal_noise=true."
        )
    if mode == "full_covariance" and force_diagonal_noise:
        raise ValueError(
            "solver.noise_update_mode='full_covariance' requires "
            "solver.force_diagonal_noise=false."
        )
    return mode


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent

    data_config = load_yaml_config(args.data_config)
    ukf_config = load_yaml_config(args.ukf_config)
    effective_ukf_config = copy.deepcopy(ukf_config)
    if args.coefficient_seed_mode:
        effective_ukf_config.setdefault("initialization", {})[
            "coefficient_seed_mode"
        ] = args.coefficient_seed_mode

    processed_dir = resolve_project_path(project_root, data_config["data"]["processed_dir"])
    output_dir = (
        resolve_project_path(project_root, args.output_dir)
        if args.output_dir is not None
        else processed_dir
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    identification_npz = processed_dir / "hfb320_identification.npz"
    feature_npz = processed_dir / "hfb320_longitudinal.npz"

    if not identification_npz.exists() or not feature_npz.exists():
        raise FileNotFoundError(
            "Processed data not found. Run `python preprocess.py` before `python train.py`."
        )

    sequence_data = load_npz_dict(identification_npz)
    feature_data = load_npz_dict(feature_npz)
    sequence_data["observation_columns"] = sequence_data["observation_columns"].tolist()
    sequence_data["control_columns"] = sequence_data["control_columns"].tolist()
    sequence_data["raw_feature_columns"] = feature_data["feature_columns"].tolist()
    sequence_data["raw_feature_map"] = feature_data["raw_features"]

    model_definition = build_longitudinal_model_definition(data_config, effective_ukf_config)
    x0 = build_initial_augmented_state(
        sequence_data=sequence_data,
        model_definition=model_definition,
        coefficient_init=effective_ukf_config["initialization"]["coefficient_init"],
        data_config=data_config,
        initialization_config=effective_ukf_config["initialization"],
    )
    p0, q0, r0 = build_initial_covariances(model_definition, effective_ukf_config)
    dynamics_context = build_longitudinal_dynamics_context(
        sequence_data=sequence_data,
        feature_data=feature_data,
        initial_state=x0,
        model_definition=model_definition,
        data_config=data_config,
    )
    solver_cfg = effective_ukf_config.get("solver", {})
    max_iterations = int(solver_cfg.get("max_em_iterations", solver_cfg.get("max_iterations", 10)))
    tol_q = float(solver_cfg.get("tol_q", solver_cfg.get("convergence_epsilon", 1e-3)))
    tol_r = float(solver_cfg.get("tol_r", solver_cfg.get("convergence_epsilon", 1e-3)))
    tol_x0 = float(solver_cfg.get("tol_x0", solver_cfg.get("convergence_epsilon", 1e-3)))
    tol_p0 = float(solver_cfg.get("tol_p0", solver_cfg.get("convergence_epsilon", 1e-3)))
    tol_q_relative = float(solver_cfg.get("tol_q_relative", 0.0))
    tol_r_relative = float(solver_cfg.get("tol_r_relative", 0.0))
    tol_x0_relative = float(solver_cfg.get("tol_x0_relative", 0.0))
    tol_p0_relative = float(solver_cfg.get("tol_p0_relative", 0.0))
    variance_floor = float(solver_cfg.get("min_variance_floor", 1e-6))
    force_diagonal_noise = bool(solver_cfg.get("force_diagonal_noise", True))
    noise_update_mode = resolve_noise_update_mode(solver_cfg, force_diagonal_noise)
    x0_update_relaxation = float(solver_cfg.get("x0_update_relaxation", 1.0))
    p0_update_relaxation = float(solver_cfg.get("p0_update_relaxation", 1.0))
    q_update_relaxation = float(solver_cfg.get("q_update_relaxation", 1.0))
    r_update_relaxation = float(solver_cfg.get("r_update_relaxation", 1.0))
    save_iteration_history = bool(solver_cfg.get("save_iteration_history", True))
    deterministic_coefficient_indices = [
        model_definition.augmented_index_map[name]
        for name in model_definition.deterministic_coefficient_names
    ]

    initial_mean = np.array(x0, dtype=float, copy=True)
    initial_covariance = np.array(p0, dtype=float, copy=True)
    process_noise = np.array(q0, dtype=float, copy=True)
    measurement_noise = np.array(r0, dtype=float, copy=True)
    iteration_history: list[dict[str, object]] = []
    last_applied_initial_mean = np.array(initial_mean, dtype=float, copy=True)
    last_applied_initial_covariance = np.array(initial_covariance, dtype=float, copy=True)
    last_applied_process_noise = np.array(process_noise, dtype=float, copy=True)
    last_applied_measurement_noise = np.array(measurement_noise, dtype=float, copy=True)
    filter_result = None
    smoothing_result = None
    residual_result = None

    print(
        "[train] Starting joint x0/P0/Q/R iteration "
        f"with max_iterations={max_iterations}, noise_update_mode={noise_update_mode}",
        flush=True,
    )
    for iteration in range(max_iterations):
        last_applied_initial_mean = np.array(initial_mean, dtype=float, copy=True)
        last_applied_initial_covariance = np.array(initial_covariance, dtype=float, copy=True)
        last_applied_process_noise = np.array(process_noise, dtype=float, copy=True)
        last_applied_measurement_noise = np.array(measurement_noise, dtype=float, copy=True)
        filter_result, smoothing_result, residual_result = run_single_identification_pass(
            sequence_data=sequence_data,
            model_definition=model_definition,
            initial_mean=last_applied_initial_mean,
            initial_covariance=last_applied_initial_covariance,
            process_noise=last_applied_process_noise,
            measurement_noise=last_applied_measurement_noise,
            ukf_params=effective_ukf_config["ukf"],
            context=dynamics_context,
        )

        target_initial_mean = estimate_paper_initial_state(
            smoothing_result.smoothed_means
        )
        target_initial_covariance = estimate_paper_initial_covariance(
            smoothed_covariances=smoothing_result.smoothed_covariances,
            variance_floor=variance_floor,
            force_diagonal=False,
        )
        updated_initial_mean = relax_mean(
            previous_mean=last_applied_initial_mean,
            target_mean=target_initial_mean,
            relaxation=x0_update_relaxation,
        )
        updated_initial_covariance = relax_covariance(
            previous_covariance=last_applied_initial_covariance,
            target_covariance=target_initial_covariance,
            relaxation=p0_update_relaxation,
            variance_floor=variance_floor,
            force_diagonal=False,
        )

        if noise_update_mode == "stable_diagonal":
            target_process_noise = estimate_paper_process_noise_covariance(
                model_definition=model_definition,
                smoothed_covariances=smoothing_result.smoothed_covariances,
                variance_floor=variance_floor,
                force_diagonal=True,
            )
            target_measurement_noise = estimate_paper_measurement_noise_covariance(
                measurement_residuals=residual_result.measurement_residuals,
                variance_floor=variance_floor,
                force_diagonal=True,
            )
            updated_process_noise = relax_covariance(
                previous_covariance=last_applied_process_noise,
                target_covariance=target_process_noise,
                relaxation=q_update_relaxation,
                variance_floor=variance_floor,
                force_diagonal=True,
                locked_zero_indices=deterministic_coefficient_indices,
            )
            updated_measurement_noise = relax_covariance(
                previous_covariance=last_applied_measurement_noise,
                target_covariance=target_measurement_noise,
                relaxation=r_update_relaxation,
                variance_floor=variance_floor,
                force_diagonal=True,
            )
        elif noise_update_mode == "paper_like":
            target_process_noise = estimate_paper_process_noise_covariance(
                model_definition=model_definition,
                smoothed_covariances=smoothing_result.smoothed_covariances,
                variance_floor=variance_floor,
                force_diagonal=force_diagonal_noise,
            )
            target_measurement_noise = estimate_paper_measurement_noise_covariance(
                measurement_residuals=residual_result.measurement_residuals,
                variance_floor=variance_floor,
                force_diagonal=force_diagonal_noise,
            )
            updated_process_noise = relax_covariance(
                previous_covariance=last_applied_process_noise,
                target_covariance=target_process_noise,
                relaxation=q_update_relaxation,
                variance_floor=variance_floor,
                force_diagonal=force_diagonal_noise,
                locked_zero_indices=deterministic_coefficient_indices,
            )
            updated_measurement_noise = relax_covariance(
                previous_covariance=last_applied_measurement_noise,
                target_covariance=target_measurement_noise,
                relaxation=r_update_relaxation,
                variance_floor=variance_floor,
                force_diagonal=force_diagonal_noise,
            )
        else:
            target_process_noise = estimate_noise_covariance_from_residuals(
                residual_result.process_residuals,
                variance_floor=variance_floor,
                force_diagonal=False,
            )
            target_measurement_noise = estimate_noise_covariance_from_residuals(
                residual_result.measurement_residuals,
                variance_floor=variance_floor,
                force_diagonal=False,
            )
            updated_process_noise = estimate_noise_covariance_from_residuals(
                residual_result.process_residuals,
                variance_floor=variance_floor,
                force_diagonal=False,
            )
            updated_measurement_noise = target_measurement_noise
        x0_delta_norm = frobenius_norm_delta(updated_initial_mean, last_applied_initial_mean)
        p0_delta_norm = frobenius_norm_delta(updated_initial_covariance, last_applied_initial_covariance)
        q_delta_norm = frobenius_norm_delta(updated_process_noise, last_applied_process_noise)
        r_delta_norm = frobenius_norm_delta(updated_measurement_noise, last_applied_measurement_noise)
        x0_delta_relative = max_relative_vector_delta(
            updated_initial_mean, last_applied_initial_mean
        )
        p0_delta_relative = max_relative_diagonal_delta(
            updated_initial_covariance, last_applied_initial_covariance
        )
        q_delta_relative = max_relative_diagonal_delta(
            updated_process_noise, last_applied_process_noise
        )
        r_delta_relative = max_relative_diagonal_delta(
            updated_measurement_noise, last_applied_measurement_noise
        )
        x0_converged = x0_delta_norm < tol_x0 or (
            tol_x0_relative > 0.0 and x0_delta_relative < tol_x0_relative
        )
        p0_converged = p0_delta_norm < tol_p0 or (
            tol_p0_relative > 0.0 and p0_delta_relative < tol_p0_relative
        )
        q_converged = q_delta_norm < tol_q or (
            tol_q_relative > 0.0 and q_delta_relative < tol_q_relative
        )
        r_converged = r_delta_norm < tol_r or (
            tol_r_relative > 0.0 and r_delta_relative < tol_r_relative
        )
        converged = x0_converged and p0_converged and q_converged and r_converged
        process_residual_mean = float(np.mean(np.abs(residual_result.process_residuals)))
        measurement_residual_mean = float(np.mean(np.abs(residual_result.measurement_residuals)))

        print(
            format_iteration_progress(
                iteration=iteration,
                max_iterations=max_iterations,
                log_likelihood=float(filter_result.log_likelihood),
                process_residual_mean=process_residual_mean,
                measurement_residual_mean=measurement_residual_mean,
                x0_delta_norm=x0_delta_norm,
                p0_delta_norm=p0_delta_norm,
                q_delta_norm=q_delta_norm,
                r_delta_norm=r_delta_norm,
                converged=converged,
            ),
            flush=True,
        )

        iteration_history.append(
            {
                "iteration": iteration,
                "log_likelihood": float(filter_result.log_likelihood),
                "mean_abs_process_residual": process_residual_mean,
                "mean_abs_measurement_residual": measurement_residual_mean,
                "x0_delta_fro": x0_delta_norm,
                "p0_delta_fro": p0_delta_norm,
                "q_delta_fro": q_delta_norm,
                "r_delta_fro": r_delta_norm,
                "x0_delta_relative_max": x0_delta_relative,
                "p0_delta_relative_max": p0_delta_relative,
                "q_delta_relative_max": q_delta_relative,
                "r_delta_relative_max": r_delta_relative,
                "converged": converged,
                "noise_update_mode": noise_update_mode,
                "applied_initial_mean": last_applied_initial_mean.tolist(),
                "target_initial_mean": target_initial_mean.tolist(),
                "updated_initial_mean": updated_initial_mean.tolist(),
                "applied_initial_covariance_diag": np.diag(last_applied_initial_covariance).tolist(),
                "target_initial_covariance_diag": np.diag(target_initial_covariance).tolist(),
                "updated_initial_covariance_diag": np.diag(updated_initial_covariance).tolist(),
                "applied_process_noise_diag": np.diag(last_applied_process_noise).tolist(),
                "applied_measurement_noise_diag": np.diag(last_applied_measurement_noise).tolist(),
                "target_process_noise_diag": np.diag(target_process_noise).tolist(),
                "target_measurement_noise_diag": np.diag(target_measurement_noise).tolist(),
                "updated_process_noise_diag": np.diag(updated_process_noise).tolist(),
                "updated_measurement_noise_diag": np.diag(updated_measurement_noise).tolist(),
            }
        )

        initial_mean = updated_initial_mean
        initial_covariance = updated_initial_covariance
        process_noise = updated_process_noise
        measurement_noise = updated_measurement_noise
        if converged:
            break

    if filter_result is None or smoothing_result is None or residual_result is None:
        raise RuntimeError("Identification loop did not execute any iteration.")

    final_consistency_rerun = not (
        np.allclose(initial_mean, last_applied_initial_mean)
        and np.allclose(initial_covariance, last_applied_initial_covariance)
        and
        np.allclose(process_noise, last_applied_process_noise)
        and np.allclose(measurement_noise, last_applied_measurement_noise)
    )
    if final_consistency_rerun:
        filter_result, smoothing_result, residual_result = run_single_identification_pass(
            sequence_data=sequence_data,
            model_definition=model_definition,
            initial_mean=initial_mean,
            initial_covariance=initial_covariance,
            process_noise=process_noise,
            measurement_noise=measurement_noise,
            ukf_params=effective_ukf_config["ukf"],
            context=dynamics_context,
        )

    final_iteration_summary = iteration_history[-1]
    converged = bool(final_iteration_summary["converged"])
    state_dim = model_definition.state_dim
    coefficient_dim = model_definition.coefficient_dim
    final_process_noise_diag = np.diag(process_noise)
    final_measurement_noise_diag = np.diag(measurement_noise)
    augmented_index_map = model_definition.augmented_index_map
    final_q_dyn_diag = final_process_noise_diag[:state_dim].tolist()
    final_q_eta1_diag = named_diagonal_values(
        final_process_noise_diag,
        model_definition.markov_1_coefficient_names,
        augmented_index_map,
    )
    final_q_eta2_diag = named_diagonal_values(
        final_process_noise_diag,
        model_definition.markov_2_coefficient_names,
        augmented_index_map,
    )
    final_q_integral_diag = named_diagonal_values(
        final_process_noise_diag,
        model_definition.deterministic_coefficient_names,
        augmented_index_map,
    )

    experiment_summary = copy.deepcopy(data_config["experiment"])
    if args.experiment_tag:
        experiment_summary["tag"] = args.experiment_tag
        experiment_summary["name"] = (
            f"{experiment_summary.get('name', 'hfb320_identification')}_{args.experiment_tag}"
        )

    setup_summary = {
        "experiment": experiment_summary,
        "time_steps": int(sequence_data["time"].shape[0]),
        "sample_time_s": float(sequence_data["dt"][0]),
        "control_columns": model_definition.control_columns,
        "observation_columns": model_definition.observation_columns,
        "state_columns": model_definition.state_columns,
        "coefficient_names": model_definition.coefficient_names,
        "augmented_state_dimension": int(model_definition.augmented_dim),
        "model_alignment": {
            "paper_state_equations": "Estimated state coordinates now use the paper-style body-axis longitudinal state [u, w, q, theta], and the continuous dynamics are integrated with RK4.",
            "coefficient_interpretation": "Estimated coefficient states follow the paper-style augmented ordering [CA1, CN1, CM1, CA2, CN2, CM2, CA, CN, CM], so the full augmented state is arranged as [x, c1, c2, c]. CA/CN/CM are the body-axis aerodynamic coefficients and the suffix states denote their first and second time derivatives.",
            "observation_interpretation": "Observation model follows the paper-style six-channel vector [V, alpha, q, ax, az, theta]. QDOT is intentionally excluded from the observation vector and is not used in the SRUKF measurement update.",
            "noise_interpretation": "When diagonal-noise mode is enabled, Q is constrained to the paper-style diagonal block structure diag(Q_dyn, Q_eta1, Q_eta2) over the left-upper x1 block [u, w, q, theta, CA1, CN1, CM1, CA2, CN2, CM2], while the trailing integral coefficient block [CA, CN, CM] remains deterministic in the process model.",
            "noise_update_interpretation": "The training loop now follows the paper-style joint unknown-statistics iteration over x0^a, P0, Q, and R, where x0^a=xhat_{0|N}^a, P0=P_{0|N}^{x^ax^a}, Q=(1/N)sum P_{k|N}^{x1x1}, and R=(1/(N+1))sum(y_k-yhat_{k|N})(y_k-yhat_{k|N})^T. The default stable_diagonal mode remains an engineering diagonal-projected variant for Q/R robustness.",
        },
        "initial_augmented_state": x0.tolist(),
        "final_initial_augmented_state": initial_mean.tolist(),
        "initial_covariance_shape": list(p0.shape),
        "final_initial_covariance_diag": np.diag(initial_covariance).tolist(),
        "process_noise_shape": list(q0.shape),
        "measurement_noise_shape": list(r0.shape),
        "initialization": {
            "coefficient_seed_mode": effective_ukf_config["initialization"].get(
                "coefficient_seed_mode", "zero"
            )
        },
        "ukf": effective_ukf_config["ukf"],
        "solver": solver_cfg,
        "noise_iteration": {
            "iterations_completed": len(iteration_history),
            "max_iterations": max_iterations,
            "converged": converged,
            "tol_x0": tol_x0,
            "tol_p0": tol_p0,
            "tol_q": tol_q,
            "tol_r": tol_r,
            "tol_x0_relative": tol_x0_relative,
            "tol_p0_relative": tol_p0_relative,
            "tol_q_relative": tol_q_relative,
            "tol_r_relative": tol_r_relative,
            "min_variance_floor": variance_floor,
            "force_diagonal_noise": force_diagonal_noise,
            "noise_update_mode": noise_update_mode,
            "x0_update_relaxation": x0_update_relaxation,
            "p0_update_relaxation": p0_update_relaxation,
            "q_update_relaxation": q_update_relaxation,
            "r_update_relaxation": r_update_relaxation,
            "final_consistency_rerun": final_consistency_rerun,
            "final_initial_state": initial_mean.tolist(),
            "final_initial_covariance_diag": np.diag(initial_covariance).tolist(),
            "final_process_noise_diag": final_process_noise_diag.tolist(),
            "final_measurement_noise_diag": final_measurement_noise_diag.tolist(),
            "final_q1_state_diag": final_q_dyn_diag,
            "final_q2_coefficient_diag": final_process_noise_diag[state_dim : state_dim + coefficient_dim].tolist(),
            "final_q_dyn_diag": final_q_dyn_diag,
            "final_q_eta1_diag": final_q_eta1_diag,
            "final_q_eta2_diag": final_q_eta2_diag,
            "final_q_integral_diag": final_q_integral_diag,
            "last_x0_delta_fro": float(final_iteration_summary["x0_delta_fro"]),
            "last_p0_delta_fro": float(final_iteration_summary["p0_delta_fro"]),
            "last_q_delta_fro": float(final_iteration_summary["q_delta_fro"]),
            "last_r_delta_fro": float(final_iteration_summary["r_delta_fro"]),
            "last_x0_delta_relative_max": float(final_iteration_summary["x0_delta_relative_max"]),
            "last_p0_delta_relative_max": float(final_iteration_summary["p0_delta_relative_max"]),
            "last_q_delta_relative_max": float(final_iteration_summary["q_delta_relative_max"]),
            "last_r_delta_relative_max": float(final_iteration_summary["r_delta_relative_max"]),
        },
        "forward_filter": {
            "log_likelihood": float(filter_result.log_likelihood),
            "initial_filtered_state": filter_result.filtered_means[0].tolist(),
            "final_filtered_state": filter_result.filtered_means[-1].tolist(),
            "mean_abs_innovation": np.mean(np.abs(filter_result.innovations), axis=0).tolist(),
        },
        "urtss_smoother": {
            "initial_smoothed_state": smoothing_result.smoothed_means[0].tolist(),
            "final_smoothed_state": smoothing_result.smoothed_means[-1].tolist(),
            "mean_abs_process_residual": mean_abs_residual(residual_result.process_residuals),
            "mean_abs_measurement_residual": mean_abs_residual(
                residual_result.measurement_residuals
            ),
        },
        "iteration_history": iteration_history if save_iteration_history else [],
    }

    output_path = output_dir / "training_setup.json"
    output_path.write_text(json.dumps(setup_summary, indent=2), encoding="utf-8")
    iteration_history_path = output_dir / "qr_iteration_history.json"
    if save_iteration_history:
        iteration_history_path.write_text(
            json.dumps(iteration_history, indent=2),
            encoding="utf-8",
        )
    forward_pass_npz = output_dir / "srukf_forward_pass.npz"
    np.savez(
        forward_pass_npz,
        filtered_means=filter_result.filtered_means,
        filtered_covariances=filter_result.filtered_covariances,
        predicted_means=filter_result.predicted_means,
        predicted_covariances=filter_result.predicted_covariances,
        predicted_measurements=filter_result.predicted_measurements,
        innovations=filter_result.innovations,
        innovation_covariances=filter_result.innovation_covariances,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    )
    smoothing_npz = output_dir / "urtss_smoothing.npz"
    np.savez(
        smoothing_npz,
        smoothed_means=smoothing_result.smoothed_means,
        smoothed_covariances=smoothing_result.smoothed_covariances,
        smoother_gains=smoothing_result.smoother_gains,
        process_residuals=residual_result.process_residuals,
        measurement_residuals=residual_result.measurement_residuals,
        process_noise=process_noise,
        measurement_noise=measurement_noise,
    )

    print("Training loop completed with SRUKF forward pass, URTSS smoothing, and iterative x0/P0/Q/R updates.")
    print(f"Data config: {args.data_config}")
    print(f"UKF config: {args.ukf_config}")
    print(f"Output dir: {output_dir}")
    print(f"Time steps: {setup_summary['time_steps']}")
    print(f"Sample time: {setup_summary['sample_time_s']:.4f}s")
    print(f"Control vector u_k: {', '.join(model_definition.control_columns)}")
    print(f"Observation vector y_k: {', '.join(model_definition.observation_columns)}")
    print(f"Estimated state vector x_k: {', '.join(model_definition.state_columns)}")
    print(f"Coefficient states: {', '.join(model_definition.coefficient_names)}")
    print(f"Augmented state dimension: {setup_summary['augmented_state_dimension']}")
    print(f"Noise-update iterations: {len(iteration_history)}/{max_iterations}")
    print(f"Noise update mode: {noise_update_mode}")
    print(f"Converged: {converged}")
    print(f"Forward-pass log likelihood: {filter_result.log_likelihood:.4f}")
    print(f"x0 delta Frobenius norm: {float(final_iteration_summary['x0_delta_fro']):.6e}")
    print(f"P0 delta Frobenius norm: {float(final_iteration_summary['p0_delta_fro']):.6e}")
    print(f"Q delta Frobenius norm: {float(final_iteration_summary['q_delta_fro']):.6e}")
    print(f"R delta Frobenius norm: {float(final_iteration_summary['r_delta_fro']):.6e}")
    print(
        "x0 max relative delta: "
        f"{float(final_iteration_summary['x0_delta_relative_max']):.6e}"
    )
    print(
        "P0 max relative diagonal delta: "
        f"{float(final_iteration_summary['p0_delta_relative_max']):.6e}"
    )
    print(
        "Q max relative diagonal delta: "
        f"{float(final_iteration_summary['q_delta_relative_max']):.6e}"
    )
    print(
        "R max relative diagonal delta: "
        f"{float(final_iteration_summary['r_delta_relative_max']):.6e}"
    )
    print(
        "Final Q split (Q_dyn / Q_eta1 / Q_eta2 / deterministic coeff): "
        f"{setup_summary['noise_iteration']['final_q_dyn_diag']} / "
        f"{setup_summary['noise_iteration']['final_q_eta1_diag']} / "
        f"{setup_summary['noise_iteration']['final_q_eta2_diag']} / "
        f"{setup_summary['noise_iteration']['final_q_integral_diag']}"
    )
    print(
        "Mean abs process residual: "
        f"{np.mean(np.abs(residual_result.process_residuals)):.6f}"
    )
    print(
        "Mean abs measurement residual: "
        f"{np.mean(np.abs(residual_result.measurement_residuals)):.6f}"
    )
    print(f"Initialization summary saved to: {output_path}")
    if save_iteration_history:
        print(f"Iteration history saved to: {iteration_history_path}")
    print(f"Forward-pass arrays saved to: {forward_pass_npz}")
    print(f"Smoothing arrays saved to: {smoothing_npz}")
    print(
        "Current next target: calibrate and validate the enhanced longitudinal "
        "dynamics against HFB-320-specific assumptions."
    )


if __name__ == "__main__":
    main()
