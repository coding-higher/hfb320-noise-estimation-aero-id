from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_LONGITUDINAL_COLUMNS = [
    "DELV",
    "PDYN",
    "THRUST",
    "TASCG",
    "ALFCG",
    "THE",
    "Q",
    "QDOT",
    "AXCG",
    "AZCG",
    "AYCG",
]


@dataclass
class HFB320Dataset:
    source_path: Path
    column_names: list[str]
    units: list[str]
    values: np.ndarray

    @property
    def time(self) -> np.ndarray:
        return self.values[:, 0]

    @property
    def index_map(self) -> dict[str, int]:
        return {name: idx for idx, name in enumerate(self.column_names)}


def _find_header_lines(lines: list[str]) -> tuple[int, int, int]:
    for idx, line in enumerate(lines):
        tokens = line.split()
        if tokens and tokens[0] == "T" and "DELV" in tokens and "DRUD" in tokens:
            units_idx = idx + 1
            data_start_idx = units_idx + 1
            while data_start_idx < len(lines) and not lines[data_start_idx].strip():
                data_start_idx += 1
            return idx, units_idx, data_start_idx
    raise ValueError("Could not locate the HFB-320 header rows in the ASCII file.")


def load_hfb320_ascii(file_path: str | Path) -> HFB320Dataset:
    path = Path(file_path)
    lines = path.read_text(encoding="utf-8").splitlines()
    header_idx, units_idx, data_start_idx = _find_header_lines(lines)

    column_names = lines[header_idx].split()
    units = lines[units_idx].split()
    numeric_block = "\n".join(line for line in lines[data_start_idx:] if line.strip())
    values = np.loadtxt(StringIO(numeric_block), dtype=float)

    if values.ndim == 1:
        values = values.reshape(1, -1)

    if values.shape[1] != len(column_names):
        raise ValueError(
            f"Expected {len(column_names)} columns, found {values.shape[1]} in {path}."
        )

    return HFB320Dataset(
        source_path=path,
        column_names=column_names,
        units=units,
        values=values,
    )


def validate_time_vector(time_vector: np.ndarray) -> dict[str, float]:
    diffs = np.diff(time_vector)
    if np.any(diffs <= 0.0):
        raise ValueError("Time stamps must be strictly increasing.")

    return {
        "num_samples": float(time_vector.size),
        "time_start_s": float(time_vector[0]),
        "time_end_s": float(time_vector[-1]),
        "dt_min_s": float(np.min(diffs)),
        "dt_max_s": float(np.max(diffs)),
        "dt_mean_s": float(np.mean(diffs)),
    }


def select_columns(dataset: HFB320Dataset, column_names: list[str]) -> np.ndarray:
    missing = [name for name in column_names if name not in dataset.index_map]
    if missing:
        raise KeyError(f"Columns not found in dataset: {missing}")
    indices = [dataset.index_map[name] for name in column_names]
    return dataset.values[:, indices]


def zscore_standardize(values: np.ndarray, eps: float = 1e-12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(values, axis=0)
    std = np.std(values, axis=0, ddof=0)
    safe_std = np.where(std < eps, 1.0, std)
    standardized = (values - mean) / safe_std
    return standardized, mean, safe_std


def write_csv(file_path: str | Path, headers: list[str], values: np.ndarray) -> None:
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(values.tolist())


def save_preprocessed_dataset(
    dataset: HFB320Dataset,
    output_dir: str | Path,
    feature_columns: list[str] | None = None,
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    selected_columns = feature_columns or list(DEFAULT_LONGITUDINAL_COLUMNS)
    selected_values = select_columns(dataset, selected_columns)
    standardized_values, mean, std = zscore_standardize(selected_values)
    time_summary = validate_time_vector(dataset.time)

    raw_headers = ["T"] + selected_columns
    raw_matrix = np.column_stack([dataset.time, selected_values])
    standardized_matrix = np.column_stack([dataset.time, standardized_values])

    raw_csv_path = output_path / "hfb320_longitudinal_raw.csv"
    standardized_csv_path = output_path / "hfb320_longitudinal_standardized.csv"
    npz_path = output_path / "hfb320_longitudinal.npz"
    metadata_path = output_path / "hfb320_longitudinal_metadata.json"

    write_csv(raw_csv_path, raw_headers, raw_matrix)
    write_csv(standardized_csv_path, raw_headers, standardized_matrix)

    np.savez(
        npz_path,
        time=dataset.time,
        feature_columns=np.array(selected_columns, dtype="<U16"),
        raw_features=selected_values,
        standardized_features=standardized_values,
        mean=mean,
        std=std,
    )

    metadata = {
        "source_path": str(dataset.source_path),
        "all_columns": dataset.column_names,
        "all_units": dataset.units,
        "selected_columns": selected_columns,
        "selected_units": [
            dataset.units[dataset.index_map[column_name]] for column_name in selected_columns
        ],
        "time_summary": time_summary,
        "normalization": {
            "method": "zscore",
            "mean": mean.tolist(),
            "std": std.tolist(),
        },
        "outputs": {
            "raw_csv": str(raw_csv_path),
            "standardized_csv": str(standardized_csv_path),
            "npz": str(npz_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def save_identification_dataset(
    dataset: HFB320Dataset,
    output_dir: str | Path,
    control_columns: list[str],
    observation_columns: list[str],
) -> dict[str, Any]:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    control_raw = select_columns(dataset, control_columns)
    observation_raw = select_columns(dataset, observation_columns)
    control_standardized, control_mean, control_std = zscore_standardize(control_raw)
    observation_standardized, observation_mean, observation_std = zscore_standardize(
        observation_raw
    )
    time_summary = validate_time_vector(dataset.time)
    dt = time_summary["dt_mean_s"]

    raw_headers = ["T"] + [f"u:{name}" for name in control_columns] + [
        f"y:{name}" for name in observation_columns
    ]
    raw_matrix = np.column_stack([dataset.time, control_raw, observation_raw])
    standardized_matrix = np.column_stack(
        [dataset.time, control_standardized, observation_standardized]
    )

    raw_csv_path = output_path / "hfb320_identification_raw.csv"
    standardized_csv_path = output_path / "hfb320_identification_standardized.csv"
    npz_path = output_path / "hfb320_identification.npz"
    metadata_path = output_path / "hfb320_identification_metadata.json"

    write_csv(raw_csv_path, raw_headers, raw_matrix)
    write_csv(standardized_csv_path, raw_headers, standardized_matrix)

    np.savez(
        npz_path,
        time=dataset.time,
        dt=np.array([dt], dtype=float),
        u_raw=control_raw,
        u_standardized=control_standardized,
        y_raw=observation_raw,
        y_standardized=observation_standardized,
        control_columns=np.array(control_columns, dtype="<U16"),
        observation_columns=np.array(observation_columns, dtype="<U16"),
        control_mean=control_mean,
        control_std=control_std,
        observation_mean=observation_mean,
        observation_std=observation_std,
    )

    metadata = {
        "source_path": str(dataset.source_path),
        "control_columns": control_columns,
        "control_units": [
            dataset.units[dataset.index_map[column_name]] for column_name in control_columns
        ],
        "observation_columns": observation_columns,
        "observation_units": [
            dataset.units[dataset.index_map[column_name]]
            for column_name in observation_columns
        ],
        "time_summary": time_summary,
        "normalization": {
            "method": "zscore",
            "control_mean": control_mean.tolist(),
            "control_std": control_std.tolist(),
            "observation_mean": observation_mean.tolist(),
            "observation_std": observation_std.tolist(),
        },
        "outputs": {
            "raw_csv": str(raw_csv_path),
            "standardized_csv": str(standardized_csv_path),
            "npz": str(npz_path),
        },
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
