from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from utils.config_loader import load_yaml_config, resolve_project_path


VALID_STEPS = ("preprocess", "train", "evaluate", "postprocess")


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Run the dedicated HFB-320 paper reproduction pipeline in an isolated "
            "experiment directory."
        )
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
        "--steps",
        nargs="+",
        default=list(VALID_STEPS),
        help=f"Pipeline steps to run. Valid values: {', '.join(VALID_STEPS)}.",
    )
    return parser.parse_args()


def run_python_step(
    project_root: Path,
    script_name: str,
    arguments: list[str],
    log_path: Path,
) -> None:
    command = [sys.executable, str(project_root / script_name), *arguments]
    print(f"[pipeline] Starting {script_name}", flush=True)
    print(f"[pipeline] Command: {' '.join(command)}", flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log_handle.write(line)
            log_handle.flush()
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"{script_name} failed for command {' '.join(command)}. See {log_path}."
        )
    print(f"[pipeline] Completed {script_name}", flush=True)


def main() -> None:
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    data_config = load_yaml_config(args.data_config)
    output_dir = resolve_project_path(project_root, data_config["data"]["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    requested_steps = [str(step).strip().lower() for step in args.steps]
    invalid_steps = [step for step in requested_steps if step not in VALID_STEPS]
    if invalid_steps:
        raise ValueError(
            f"Unsupported steps: {invalid_steps}. Valid values are {list(VALID_STEPS)}."
        )

    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    step_logs: dict[str, str] = {}

    if "preprocess" in requested_steps:
        log_path = logs_dir / "preprocess.log"
        run_python_step(
            project_root,
            "preprocess.py",
            ["--config", str(args.data_config)],
            log_path,
        )
        step_logs["preprocess"] = str(log_path)

    if "train" in requested_steps:
        log_path = logs_dir / "train.log"
        run_python_step(
            project_root,
            "train.py",
            [
                "--data-config",
                str(args.data_config),
                "--ukf-config",
                str(args.ukf_config),
                "--output-dir",
                str(output_dir),
                "--experiment-tag",
                "paper_reproduction",
            ],
            log_path,
        )
        step_logs["train"] = str(log_path)

    if "evaluate" in requested_steps:
        log_path = logs_dir / "evaluate.log"
        run_python_step(
            project_root,
            "evaluate.py",
            [
                "--data-config",
                str(args.data_config),
                "--ukf-config",
                str(args.ukf_config),
                "--input-dir",
                str(output_dir),
            ],
            log_path,
        )
        step_logs["evaluate"] = str(log_path)

    if "postprocess" in requested_steps:
        log_path = logs_dir / "postprocess.log"
        run_python_step(
            project_root,
            "fit_hfb320_aero_derivatives.py",
            [
                "--data-config",
                str(args.data_config),
                "--input-dir",
                str(output_dir),
            ],
            log_path,
        )
        step_logs["postprocess"] = str(log_path)

    manifest = {
        "data_config": str(args.data_config),
        "ukf_config": str(args.ukf_config),
        "output_dir": str(output_dir),
        "steps": requested_steps,
        "logs": step_logs,
    }
    manifest_path = output_dir / "paper_reproduction_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("Paper reproduction pipeline completed.")
    print(f"Output dir: {output_dir}")
    for step, log_path in step_logs.items():
        print(f"{step} log: {log_path}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
