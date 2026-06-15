from __future__ import annotations

from pathlib import Path

import numpy as np


def _import_matplotlib():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "matplotlib is required for plot generation. Install dependencies from "
            "`requirements.txt` to enable visualization."
        ) from exc
    return plt


def _save_figure(fig, output_path: str | Path, extra_suffixes: tuple[str, ...] = ()) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    for suffix in extra_suffixes:
        fig.savefig(output.with_suffix(suffix), dpi=150, bbox_inches="tight")


def _apply_time_axis(ax, time: np.ndarray, *, x_min: float = 0.0, x_max: float = 60.0) -> None:
    del time
    ax.set_xlim(x_min, x_max)
    ax.grid(True, alpha=0.3)


def _observation_display_name(name: str) -> str:
    return {
        "TASCG": "V",
        "ALFCG": "alpha",
        "Q": "q",
        "AXCG": "a_x",
        "AZCG": "a_z",
        "THE": "theta",
    }.get(name, name)


def _noise_label(prefix: str, count: int) -> list[str]:
    return [f"{prefix}{idx + 1}" for idx in range(count)]


def plot_coefficient_history(
    time: np.ndarray,
    coefficient_history: np.ndarray,
    coefficient_names: list[str],
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(len(coefficient_names), 1, figsize=(10, 2.8 * len(coefficient_names)))
    if len(coefficient_names) == 1:
        axes = [axes]

    for idx, name in enumerate(coefficient_names):
        axes[idx].plot(time, coefficient_history[:, idx], color="tab:blue", linewidth=1.5)
        axes[idx].set_ylabel(name)
        _apply_time_axis(axes[idx], time)

    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Identified Aerodynamic Coefficient History")
    fig.tight_layout()
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_observation_fit(
    time: np.ndarray,
    observed: np.ndarray,
    reconstructed: np.ndarray,
    observation_names: list[str],
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(len(observation_names), 1, figsize=(11, 2.8 * len(observation_names)))
    if len(observation_names) == 1:
        axes = [axes]

    for idx, name in enumerate(observation_names):
        axes[idx].plot(time, observed[:, idx], label="Measured", color="tab:blue", linewidth=1.2)
        axes[idx].plot(
            time,
            reconstructed[:, idx],
            label="Smoothed reconstruction",
            color="tab:orange",
            linewidth=1.2,
        )
        axes[idx].set_ylabel(name)
        _apply_time_axis(axes[idx], time)

    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Observation Reconstruction")
    fig.tight_layout()
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_coefficient_baseline_comparison(
    time: np.ndarray,
    identified: np.ndarray,
    baseline: np.ndarray,
    coefficient_names: list[str],
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(len(coefficient_names), 1, figsize=(11, 3.0 * len(coefficient_names)))
    if len(coefficient_names) == 1:
        axes = [axes]

    for idx, name in enumerate(coefficient_names):
        axes[idx].plot(time, identified[:, idx], label="Identified", color="tab:blue", linewidth=1.2)
        axes[idx].plot(
            time,
            baseline[:, idx],
            label="Formula69 baseline",
            color="tab:orange",
            linewidth=1.2,
        )
        axes[idx].set_ylabel(name)
        _apply_time_axis(axes[idx], time)

    axes[0].legend(loc="best")
    axes[-1].set_xlabel("Time [s]")
    fig.suptitle("Identified vs Formula69 Baseline Coefficients")
    fig.tight_layout()
    _save_figure(fig, output_path)
    plt.close(fig)


def plot_paper_figure9_inputs(
    time: np.ndarray,
    elevator: np.ndarray,
    thrust: np.ndarray,
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)

    axes[0].plot(time, elevator, color="tab:blue", linewidth=1.4)
    axes[0].set_ylabel(r"$\delta_e$")
    axes[0].set_title("Figure 9. HFB-320 Dynamic Model Inputs")
    _apply_time_axis(axes[0], time)

    axes[1].plot(time, thrust, color="tab:orange", linewidth=1.4)
    axes[1].set_ylabel(r"$F_T$")
    axes[1].set_xlabel("Time [s]")
    _apply_time_axis(axes[1], time)

    fig.tight_layout()
    _save_figure(fig, output_path, extra_suffixes=(".pdf",))
    plt.close(fig)


def plot_paper_figure10_outputs(
    time: np.ndarray,
    measured_outputs: np.ndarray,
    observation_names: list[str],
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(len(observation_names), 1, figsize=(10, 12), sharex=True)
    if len(observation_names) == 1:
        axes = [axes]

    for idx, name in enumerate(observation_names):
        axes[idx].plot(time, measured_outputs[:, idx], color="tab:blue", linewidth=1.2)
        axes[idx].set_ylabel(_observation_display_name(name))
        _apply_time_axis(axes[idx], time)

    axes[0].set_title("Figure 10. Measured Longitudinal Responses")
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    _save_figure(fig, output_path, extra_suffixes=(".pdf",))
    plt.close(fig)


def plot_noise_std_convergence(
    iterations: np.ndarray,
    sigma_matrix: np.ndarray,
    output_path: str | Path,
    *,
    title: str,
    ylabel: str,
    labels: list[str] | None = None,
    y_limits: tuple[float, float] = (1.0e-4, 1.0e2),
    x_max: float = 100.0,
) -> None:
    plt = _import_matplotlib()
    fig, ax = plt.subplots(figsize=(10, 5.5))
    series_labels = labels or _noise_label("q", sigma_matrix.shape[1])
    for idx in range(sigma_matrix.shape[1]):
        ax.semilogy(
            iterations,
            sigma_matrix[:, idx],
            linewidth=1.2,
            label=series_labels[idx],
        )
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(*y_limits)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(loc="best", ncol=2, fontsize=8)
    fig.tight_layout()
    _save_figure(fig, output_path, extra_suffixes=(".pdf",))
    plt.close(fig)


def plot_paper_figure13_comparison(
    time: np.ndarray,
    identified: np.ndarray,
    baseline: np.ndarray,
    coefficient_names: list[str],
    metrics: list[dict[str, float | str]],
    output_path: str | Path,
) -> None:
    plt = _import_matplotlib()
    fig, axes = plt.subplots(len(coefficient_names), 1, figsize=(11, 7.8), sharex=True)
    if len(coefficient_names) == 1:
        axes = [axes]

    metrics_by_name = {str(item["name"]): item for item in metrics}
    for idx, name in enumerate(coefficient_names):
        axes[idx].plot(time, identified[:, idx], label="Identified", color="tab:blue", linewidth=1.5)
        axes[idx].plot(
            time,
            baseline[:, idx],
            label="Direct calculation",
            color="tab:orange",
            linewidth=1.4,
            linestyle="--",
        )
        metric = metrics_by_name.get(name)
        if metric is not None:
            axes[idx].text(
                0.015,
                0.93,
                f"RMSE={float(metric['rmse']):.4f}\nR2={float(metric['r2']):.3f}",
                transform=axes[idx].transAxes,
                va="top",
                ha="left",
                fontsize=10,
                bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "0.8"},
            )
        axes[idx].set_ylabel(name)
        _apply_time_axis(axes[idx], time)

    axes[0].legend(loc="best")
    axes[0].set_title("Figure 13. Identified vs Directly Calculated Aerodynamic Coefficients")
    axes[-1].set_xlabel("Time [s]")
    fig.tight_layout()
    _save_figure(fig, output_path, extra_suffixes=(".pdf",))
    plt.close(fig)
