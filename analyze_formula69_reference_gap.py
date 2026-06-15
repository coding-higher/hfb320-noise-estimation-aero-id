from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from utils.config_loader import load_yaml_config, resolve_project_path
from utils.metrics import (
    max_absolute_error,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for CM gap visualization. Install dependencies from "
            "`requirements.txt` to enable this analysis."
        ) from exc
    return plt


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Analyze the gap between identified coefficients and the Formula69 "
            "reference sequence, with emphasis on the CM channel."
        )
    )
    parser.add_argument(
        "--data-config",
        type=Path,
        default=project_root / "configs" / "config_hfb320.yaml",
        help="Path to the data and experiment YAML configuration.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional directory containing evaluation outputs. Defaults to the configured processed_dir.",
    )
    return parser.parse_args()


def load_npz_dict(file_path: Path) -> dict[str, np.ndarray]:
    with np.load(file_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def read_formula69_comparison_csv(file_path: Path) -> tuple[list[str], np.ndarray]:
    with file_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        rows = list(reader)
    if not rows:
        raise ValueError(f"CSV file is empty: {file_path}")
    headers = rows[0]
    values = np.asarray([[float(item) for item in row] for row in rows[1:]], dtype=float)
    return headers, values


def column_map(headers: list[str], values: np.ndarray) -> dict[str, np.ndarray]:
    return {name: values[:, idx] for idx, name in enumerate(headers)}


def safe_correlation(lhs: np.ndarray, rhs: np.ndarray) -> float:
    lhs_array = np.asarray(lhs, dtype=float).reshape(-1)
    rhs_array = np.asarray(rhs, dtype=float).reshape(-1)
    if lhs_array.size != rhs_array.size or lhs_array.size < 2:
        return 0.0
    if np.std(lhs_array) < 1e-12 or np.std(rhs_array) < 1e-12:
        return 0.0
    correlation = np.corrcoef(lhs_array, rhs_array)[0, 1]
    if np.isnan(correlation):
        return 0.0
    return float(correlation)


def summarize_channel(reference: np.ndarray, identified: np.ndarray) -> dict[str, float]:
    reference_2d = reference[:, None]
    identified_2d = identified[:, None]
    residual = identified - reference
    return {
        "bias": float(np.mean(residual)),
        "mae": float(mean_absolute_error(reference_2d, identified_2d)[0]),
        "rmse": float(root_mean_squared_error(reference_2d, identified_2d)[0]),
        "r2": float(r2_score(reference_2d, identified_2d)[0]),
        "max_abs_error": float(max_absolute_error(reference_2d, identified_2d)[0]),
        "reference_std": float(np.std(reference)),
        "identified_std": float(np.std(identified)),
        "correlation": safe_correlation(reference, identified),
    }


def derivative_std(values: np.ndarray, dt: float) -> float:
    if values.size < 2:
        return 0.0
    return float(np.std(np.diff(values) / dt))


def high_frequency_ratio(values: np.ndarray, dt: float, cutoff_hz: float = 0.5) -> float:
    if values.size < 4:
        return 0.0
    centered = values - np.mean(values)
    spectrum = np.fft.rfft(centered)
    freqs = np.fft.rfftfreq(centered.size, d=dt)
    power = np.abs(spectrum) ** 2
    total_power = float(np.sum(power))
    if total_power <= 1e-12:
        return 0.0
    high_power = float(np.sum(power[freqs >= cutoff_hz]))
    return high_power / total_power


def summarize_signal_window(values: np.ndarray, center_index: int) -> dict[str, float]:
    values_array = np.asarray(values, dtype=float)
    return {
        "center_value": float(values_array[center_index]),
        "mean": float(np.mean(values_array)),
        "std": float(np.std(values_array)),
        "min": float(np.min(values_array)),
        "max": float(np.max(values_array)),
        "peak_to_peak": float(np.ptp(values_array)),
    }


def top_error_windows(
    time: np.ndarray,
    residual: np.ndarray,
    signal_map: dict[str, np.ndarray] | None = None,
    dt: float | None = None,
    half_window: int = 5,
    top_k: int = 5,
) -> list[dict[str, float]]:
    ranked_indices = np.argsort(np.abs(residual))[::-1]
    selected: list[int] = []
    for idx in ranked_indices:
        if any(abs(int(idx) - chosen) <= half_window for chosen in selected):
            continue
        selected.append(int(idx))
        if len(selected) >= top_k:
            break
    windows = []
    tracked_signals = signal_map or {}
    for idx in selected:
        start = max(0, idx - half_window)
        end = min(time.size - 1, idx + half_window)
        center_offset = idx - start
        window_slice = slice(start, end + 1)
        residual_window = np.asarray(residual[window_slice], dtype=float)
        window_summary: dict[str, object] = {
            "center_index": int(idx),
            "center_time_s": float(time[idx]),
            "window_start_s": float(time[start]),
            "window_end_s": float(time[end]),
            "signed_error": float(residual[idx]),
            "abs_error": float(abs(residual[idx])),
            "window_rmse": float(np.sqrt(np.mean(residual_window**2))),
            "window_mean_abs_error": float(np.mean(np.abs(residual_window))),
            "signal_summary": {
                name: summarize_signal_window(np.asarray(series[window_slice], dtype=float), center_offset)
                for name, series in tracked_signals.items()
            },
            "window_correlations": {
                "residual_with_qdot": safe_correlation(
                    residual_window,
                    tracked_signals.get("QDOT", residual_window)[window_slice]
                    if "QDOT" in tracked_signals
                    else residual_window,
                ),
                "residual_with_q": safe_correlation(
                    residual_window,
                    tracked_signals.get("Q", residual_window)[window_slice]
                    if "Q" in tracked_signals
                    else residual_window,
                ),
                "residual_with_delv": safe_correlation(
                    residual_window,
                    tracked_signals.get("DELV", residual_window)[window_slice]
                    if "DELV" in tracked_signals
                    else residual_window,
                ),
                "identified_cm_with_qdot": safe_correlation(
                    tracked_signals.get("identified_CM", residual_window)[window_slice]
                    if "identified_CM" in tracked_signals
                    else residual_window,
                    tracked_signals.get("QDOT", residual_window)[window_slice]
                    if "QDOT" in tracked_signals
                    else residual_window,
                ),
                "identified_cm1_with_qdot": safe_correlation(
                    tracked_signals.get("identified_CM1", residual_window)[window_slice]
                    if "identified_CM1" in tracked_signals
                    else residual_window,
                    tracked_signals.get("QDOT", residual_window)[window_slice]
                    if "QDOT" in tracked_signals
                    else residual_window,
                ),
                "identified_cm2_with_qdot": safe_correlation(
                    tracked_signals.get("identified_CM2", residual_window)[window_slice]
                    if "identified_CM2" in tracked_signals
                    else residual_window,
                    tracked_signals.get("QDOT", residual_window)[window_slice]
                    if "QDOT" in tracked_signals
                    else residual_window,
                ),
                "identified_cm1_with_delv": safe_correlation(
                    tracked_signals.get("identified_CM1", residual_window)[window_slice]
                    if "identified_CM1" in tracked_signals
                    else residual_window,
                    tracked_signals.get("DELV", residual_window)[window_slice]
                    if "DELV" in tracked_signals
                    else residual_window,
                ),
                "identified_cm2_with_delv": safe_correlation(
                    tracked_signals.get("identified_CM2", residual_window)[window_slice]
                    if "identified_CM2" in tracked_signals
                    else residual_window,
                    tracked_signals.get("DELV", residual_window)[window_slice]
                    if "DELV" in tracked_signals
                    else residual_window,
                ),
            },
        }
        if dt is not None:
            identified_cm_window = tracked_signals.get("identified_CM")
            baseline_cm_window = tracked_signals.get("baseline_CM")
            if identified_cm_window is not None:
                window_summary["identified_cm_window_high_frequency_ratio"] = high_frequency_ratio(
                    np.asarray(identified_cm_window[window_slice], dtype=float),
                    dt,
                )
            if baseline_cm_window is not None:
                window_summary["baseline_cm_window_high_frequency_ratio"] = high_frequency_ratio(
                    np.asarray(baseline_cm_window[window_slice], dtype=float),
                    dt,
                )
        windows.append(window_summary)
    return windows


def build_cm_diagnostics(
    time: np.ndarray,
    identified_cm: np.ndarray,
    baseline_cm: np.ndarray,
    raw_feature_map: dict[str, np.ndarray],
    identified_cm1: np.ndarray,
    identified_cm2: np.ndarray,
    delv: np.ndarray,
    dt: float,
) -> dict[str, object]:
    residual = identified_cm - baseline_cm
    qdot = raw_feature_map["QDOT"]
    pitch_rate = raw_feature_map["Q"]
    pdyn = raw_feature_map["PDYN"]
    thrust = raw_feature_map["THRUST"]
    tracked_signals = {
        "baseline_CM": baseline_cm,
        "identified_CM": identified_cm,
        "identified_CM1": identified_cm1,
        "identified_CM2": identified_cm2,
        "Q": pitch_rate,
        "QDOT": qdot,
        "DELV": delv,
    }
    return {
        "channel_summary": summarize_channel(baseline_cm, identified_cm),
        "residual_std": float(np.std(residual)),
        "residual_mean_abs": float(np.mean(np.abs(residual))),
        "identified_derivative_std": derivative_std(identified_cm, dt),
        "baseline_derivative_std": derivative_std(baseline_cm, dt),
        "identified_cm1_std": float(np.std(identified_cm1)),
        "identified_cm2_std": float(np.std(identified_cm2)),
        "identified_cm1_mean_abs": float(np.mean(np.abs(identified_cm1))),
        "identified_cm2_mean_abs": float(np.mean(np.abs(identified_cm2))),
        "identified_high_frequency_ratio": high_frequency_ratio(identified_cm, dt),
        "baseline_high_frequency_ratio": high_frequency_ratio(baseline_cm, dt),
        "residual_correlation_with_qdot": safe_correlation(residual, qdot),
        "residual_correlation_with_q": safe_correlation(residual, pitch_rate),
        "residual_correlation_with_delv": safe_correlation(residual, delv),
        "residual_correlation_with_pdyn": safe_correlation(residual, pdyn),
        "residual_correlation_with_thrust": safe_correlation(residual, thrust),
        "identified_cm_correlation_with_qdot": safe_correlation(identified_cm, qdot),
        "identified_cm_correlation_with_q": safe_correlation(identified_cm, pitch_rate),
        "baseline_correlation_with_qdot": safe_correlation(baseline_cm, qdot),
        "baseline_correlation_with_q": safe_correlation(baseline_cm, pitch_rate),
        "baseline_correlation_with_delv": safe_correlation(baseline_cm, delv),
        "baseline_correlation_with_pdyn": safe_correlation(baseline_cm, pdyn),
        "baseline_correlation_with_thrust": safe_correlation(baseline_cm, thrust),
        "identified_cm1_correlation_with_qdot": safe_correlation(identified_cm1, qdot),
        "identified_cm1_correlation_with_q": safe_correlation(identified_cm1, pitch_rate),
        "identified_cm1_correlation_with_delv": safe_correlation(identified_cm1, delv),
        "identified_cm2_correlation_with_qdot": safe_correlation(identified_cm2, qdot),
        "identified_cm2_correlation_with_q": safe_correlation(identified_cm2, pitch_rate),
        "identified_cm2_correlation_with_delv": safe_correlation(identified_cm2, delv),
        "top_error_windows": top_error_windows(
            time=time,
            residual=residual,
            signal_map=tracked_signals,
            dt=dt,
        ),
    }


def plot_cm_gap(
    time: np.ndarray,
    identified_cm: np.ndarray,
    baseline_cm: np.ndarray,
    qdot: np.ndarray,
    output_path: Path,
) -> None:
    plt = _import_matplotlib()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    residual = identified_cm - baseline_cm
    axes[0].plot(time, identified_cm, label="Identified CM", color="tab:blue", linewidth=1.2)
    axes[0].plot(
        time,
        baseline_cm,
        label="Formula69 CM reference",
        color="tab:orange",
        linewidth=1.2,
    )
    axes[0].set_ylabel("CM")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(time, residual, color="tab:red", linewidth=1.0)
    axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.7)
    axes[1].set_ylabel("CM error")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(time, qdot, color="tab:green", linewidth=1.0)
    axes[2].set_ylabel("QDOT [rad/s^2]")
    axes[2].set_xlabel("Time [s]")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle("CM Gap vs Formula69 Reference")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def write_markdown_report(
    file_path: Path,
    coefficient_summaries: dict[str, dict[str, float]],
    cm_diagnostics: dict[str, object],
) -> None:
    lines: list[str] = []
    lines.append("# Formula69 Reference Gap Analysis")
    lines.append("")
    lines.append(
        "This report analyzes the gap between the identified coefficients and the "
        "Formula69 reference sequence, with emphasis on why CM is harder to match."
    )
    lines.append("")
    lines.append("## Coefficient Summary")
    lines.append("")
    lines.append("| coefficient | bias | mae | rmse | r2 | corr | ref_std | id_std |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name, summary in coefficient_summaries.items():
        lines.append(
            "| "
            f"{name} | "
            f"{summary['bias']:.6f} | "
            f"{summary['mae']:.6f} | "
            f"{summary['rmse']:.6f} | "
            f"{summary['r2']:.6f} | "
            f"{summary['correlation']:.6f} | "
            f"{summary['reference_std']:.6f} | "
            f"{summary['identified_std']:.6f} |"
        )

    lines.append("")
    lines.append("## CM Diagnostics")
    lines.append("")
    lines.append(f"- `identified_derivative_std`: `{cm_diagnostics['identified_derivative_std']:.6f}`")
    lines.append(f"- `baseline_derivative_std`: `{cm_diagnostics['baseline_derivative_std']:.6f}`")
    lines.append(f"- `identified_cm1_std`: `{cm_diagnostics['identified_cm1_std']:.6f}`")
    lines.append(f"- `identified_cm2_std`: `{cm_diagnostics['identified_cm2_std']:.6f}`")
    lines.append(f"- `identified_cm1_mean_abs`: `{cm_diagnostics['identified_cm1_mean_abs']:.6f}`")
    lines.append(f"- `identified_cm2_mean_abs`: `{cm_diagnostics['identified_cm2_mean_abs']:.6f}`")
    lines.append(
        f"- `identified_high_frequency_ratio`: `{cm_diagnostics['identified_high_frequency_ratio']:.6f}`"
    )
    lines.append(
        f"- `baseline_high_frequency_ratio`: `{cm_diagnostics['baseline_high_frequency_ratio']:.6f}`"
    )
    lines.append(
        f"- `residual_correlation_with_qdot`: `{cm_diagnostics['residual_correlation_with_qdot']:.6f}`"
    )
    lines.append(
        f"- `residual_correlation_with_q`: `{cm_diagnostics['residual_correlation_with_q']:.6f}`"
    )
    lines.append(
        f"- `residual_correlation_with_delv`: `{cm_diagnostics['residual_correlation_with_delv']:.6f}`"
    )
    lines.append(
        f"- `residual_correlation_with_pdyn`: `{cm_diagnostics['residual_correlation_with_pdyn']:.6f}`"
    )
    lines.append(
        f"- `residual_correlation_with_thrust`: `{cm_diagnostics['residual_correlation_with_thrust']:.6f}`"
    )
    lines.append(
        f"- `identified_cm_correlation_with_qdot`: `{cm_diagnostics['identified_cm_correlation_with_qdot']:.6f}`"
    )
    lines.append(
        f"- `identified_cm_correlation_with_q`: `{cm_diagnostics['identified_cm_correlation_with_q']:.6f}`"
    )
    lines.append(
        f"- `baseline_correlation_with_qdot`: `{cm_diagnostics['baseline_correlation_with_qdot']:.6f}`"
    )
    lines.append(
        f"- `baseline_correlation_with_q`: `{cm_diagnostics['baseline_correlation_with_q']:.6f}`"
    )
    lines.append(
        f"- `baseline_correlation_with_delv`: `{cm_diagnostics['baseline_correlation_with_delv']:.6f}`"
    )
    lines.append(
        f"- `baseline_correlation_with_pdyn`: `{cm_diagnostics['baseline_correlation_with_pdyn']:.6f}`"
    )
    lines.append(
        f"- `baseline_correlation_with_thrust`: `{cm_diagnostics['baseline_correlation_with_thrust']:.6f}`"
    )
    lines.append(
        f"- `identified_cm1_correlation_with_qdot`: `{cm_diagnostics['identified_cm1_correlation_with_qdot']:.6f}`"
    )
    lines.append(
        f"- `identified_cm1_correlation_with_q`: `{cm_diagnostics['identified_cm1_correlation_with_q']:.6f}`"
    )
    lines.append(
        f"- `identified_cm1_correlation_with_delv`: `{cm_diagnostics['identified_cm1_correlation_with_delv']:.6f}`"
    )
    lines.append(
        f"- `identified_cm2_correlation_with_qdot`: `{cm_diagnostics['identified_cm2_correlation_with_qdot']:.6f}`"
    )
    lines.append(
        f"- `identified_cm2_correlation_with_q`: `{cm_diagnostics['identified_cm2_correlation_with_q']:.6f}`"
    )
    lines.append(
        f"- `identified_cm2_correlation_with_delv`: `{cm_diagnostics['identified_cm2_correlation_with_delv']:.6f}`"
    )

    lines.append("")
    lines.append("## Top CM Error Windows")
    lines.append("")
    lines.append(
        "| center_time_s | window_start_s | window_end_s | signed_error | abs_error | residual_vs_qdot | residual_vs_q | residual_vs_delv | cm1_center | cm2_center | qdot_center | q_center | delv_center |"
    )
    lines.append(
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    )
    for window in cm_diagnostics["top_error_windows"]:
        correlations = window["window_correlations"]
        signals = window["signal_summary"]
        lines.append(
            "| "
            f"{window['center_time_s']:.3f} | "
            f"{window['window_start_s']:.3f} | "
            f"{window['window_end_s']:.3f} | "
            f"{window['signed_error']:.6f} | "
            f"{window['abs_error']:.6f} | "
            f"{correlations['residual_with_qdot']:.6f} | "
            f"{correlations['residual_with_q']:.6f} | "
            f"{correlations['residual_with_delv']:.6f} | "
            f"{signals['identified_CM1']['center_value']:.6f} | "
            f"{signals['identified_CM2']['center_value']:.6f} | "
            f"{signals['QDOT']['center_value']:.6f} | "
            f"{signals['Q']['center_value']:.6f} | "
            f"{signals['DELV']['center_value']:.6f} |"
        )

    lines.append("")
    lines.append("## Window Interpretation")
    lines.append("")
    lines.append(
        "Each error window stores a `signal_summary` block for `QDOT`, `Q`, `DELV`, "
        "`identified_CM`, `identified_CM1`, `identified_CM2`, and `baseline_CM`, plus a "
        "`window_correlations` block that quantifies how the local CM residual co-varies "
        "with the pitch-rate, pitch-acceleration, and elevator activity."
    )

    file_path.write_text("\n".join(lines), encoding="utf-8")


def run_formula69_gap_analysis(
    *,
    time: np.ndarray,
    baseline_names: list[str],
    identified_baseline_coefficients: np.ndarray,
    baseline_coefficient_history: np.ndarray,
    raw_feature_map: dict[str, np.ndarray],
    coefficient_history: np.ndarray,
    coefficient_names: list[str],
    control_history: np.ndarray,
    control_columns: list[str],
    dt: float,
    output_dir: Path | None = None,
) -> dict[str, object]:
    coefficient_summaries = {
        name: summarize_channel(
            reference=baseline_coefficient_history[:, idx],
            identified=identified_baseline_coefficients[:, idx],
        )
        for idx, name in enumerate(baseline_names)
    }
    coefficient_index_map = {name: idx for idx, name in enumerate(coefficient_names)}
    control_index_map = {name: idx for idx, name in enumerate(control_columns)}
    for required_name in ["CM", "CM1", "CM2"]:
        if required_name not in coefficient_index_map:
            raise KeyError(
                f"Coefficient history does not contain the required CM chain state: {required_name}"
            )
    if "DELV" not in control_index_map:
        raise KeyError("Control history does not contain DELV, which is required for CM analysis.")

    cm_baseline_index = baseline_names.index("CM")
    cm_diagnostics = build_cm_diagnostics(
        time=time,
        identified_cm=identified_baseline_coefficients[:, cm_baseline_index],
        baseline_cm=baseline_coefficient_history[:, cm_baseline_index],
        raw_feature_map=raw_feature_map,
        identified_cm1=coefficient_history[:, coefficient_index_map["CM1"]],
        identified_cm2=coefficient_history[:, coefficient_index_map["CM2"]],
        delv=control_history[:, control_index_map["DELV"]],
        dt=dt,
    )
    payload = {
        "coefficient_summaries": coefficient_summaries,
        "cm_diagnostics": cm_diagnostics,
    }

    if output_dir is not None:
        output_json = output_dir / "formula69_gap_analysis.json"
        output_md = output_dir / "formula69_gap_analysis.md"
        output_plot = output_dir / "formula69_cm_gap_diagnostics.png"
        output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        write_markdown_report(output_md, coefficient_summaries, cm_diagnostics)
        plot_cm_gap(
            time=time,
            identified_cm=identified_baseline_coefficients[:, cm_baseline_index],
            baseline_cm=baseline_coefficient_history[:, cm_baseline_index],
            qdot=raw_feature_map["QDOT"],
            output_path=output_plot,
        )
        payload["outputs"] = {
            "json": str(output_json),
            "markdown": str(output_md),
            "plot": str(output_plot),
        }
    return payload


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

    comparison_csv = input_dir / "formula69_baseline_comparison.csv"
    feature_npz = processed_dir / "hfb320_longitudinal.npz"
    evaluation_summary_path = input_dir / "evaluation_summary.json"
    if not comparison_csv.exists() or not feature_npz.exists() or not evaluation_summary_path.exists():
        raise FileNotFoundError(
            "Required files are missing. Run preprocess/train/evaluate before this analysis."
        )

    headers, values = read_formula69_comparison_csv(comparison_csv)
    columns = column_map(headers, values)
    feature_data = load_npz_dict(feature_npz)
    identification_npz = processed_dir / "hfb320_identification.npz"
    identified_coefficients_csv = input_dir / "identified_coefficients.csv"
    evaluation_summary = json.loads(evaluation_summary_path.read_text(encoding="utf-8"))
    if not identification_npz.exists() or not identified_coefficients_csv.exists():
        raise FileNotFoundError(
            "Required coefficient/control history is missing. Run evaluate before this analysis."
        )
    coeff_headers, coeff_values = read_formula69_comparison_csv(identified_coefficients_csv)
    identification_data = load_npz_dict(identification_npz)
    time = columns["T"]
    dt = float(evaluation_summary["sample_time_s"])
    feature_columns = feature_data["feature_columns"].tolist()
    raw_feature_map = {
        name: np.asarray(feature_data["raw_features"], dtype=float)[:, idx]
        for idx, name in enumerate(feature_columns)
    }
    payload = run_formula69_gap_analysis(
        time=time,
        baseline_names=["CA", "CN", "CM"],
        identified_baseline_coefficients=np.column_stack(
            [columns["identified:CA"], columns["identified:CN"], columns["identified:CM"]]
        ),
        baseline_coefficient_history=np.column_stack(
            [columns["baseline:CA"], columns["baseline:CN"], columns["baseline:CM"]]
        ),
        raw_feature_map=raw_feature_map,
        coefficient_history=coeff_values[:, 1:],
        coefficient_names=coeff_headers[1:],
        control_history=np.asarray(identification_data["u_raw"], dtype=float),
        control_columns=identification_data["control_columns"].tolist(),
        dt=dt,
        output_dir=input_dir,
    )
    coefficient_summaries = payload["coefficient_summaries"]
    cm_diagnostics = payload["cm_diagnostics"]
    outputs = payload.get("outputs", {})

    print("Formula69 reference gap analysis completed.")
    for name, summary in coefficient_summaries.items():
        print(
            f"{name}: bias={summary['bias']:.6f}, rmse={summary['rmse']:.6f}, "
            f"r2={summary['r2']:.6f}, corr={summary['correlation']:.6f}"
        )
    print(
        "CM diagnostics: "
        f"baseline_dstd={cm_diagnostics['baseline_derivative_std']:.6f}, "
        f"identified_dstd={cm_diagnostics['identified_derivative_std']:.6f}, "
        f"res_qdot_corr={cm_diagnostics['residual_correlation_with_qdot']:.6f}"
    )
    if outputs:
        print(f"JSON summary saved to: {outputs['json']}")
        print(f"Markdown report saved to: {outputs['markdown']}")
        print(f"Diagnostic plot saved to: {outputs['plot']}")


if __name__ == "__main__":
    main()
