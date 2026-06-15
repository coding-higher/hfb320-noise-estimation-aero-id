from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class LongitudinalModelDefinition:
    state_columns: list[str]
    coefficient_names: list[str]
    control_columns: list[str]
    observation_columns: list[str]
    coefficient_phi: np.ndarray

    @property
    def state_dim(self) -> int:
        return len(self.state_columns)

    @property
    def coefficient_dim(self) -> int:
        return len(self.coefficient_names)

    @property
    def augmented_dim(self) -> int:
        return self.state_dim + self.coefficient_dim

    @property
    def augmented_state_names(self) -> list[str]:
        return self.state_columns + self.coefficient_names

    @property
    def augmented_index_map(self) -> dict[str, int]:
        return {
            name: idx
            for idx, name in enumerate(self.augmented_state_names)
        }

    @property
    def deterministic_coefficient_names(self) -> list[str]:
        return [
            name for name in self.coefficient_names if not name.endswith(("1", "2"))
        ]

    @property
    def markov_1_coefficient_names(self) -> list[str]:
        return [name for name in self.coefficient_names if name.endswith("1")]

    @property
    def markov_2_coefficient_names(self) -> list[str]:
        return [name for name in self.coefficient_names if name.endswith("2")]

    @property
    def paper_coefficient_names(self) -> list[str]:
        return (
            self.markov_1_coefficient_names
            + self.markov_2_coefficient_names
            + self.deterministic_coefficient_names
        )

    @property
    def paper_process_noise_indices(self) -> list[int]:
        paper_state_dim = self.state_dim + len(self.markov_1_coefficient_names) + len(
            self.markov_2_coefficient_names
        )
        return list(range(paper_state_dim))


@dataclass
class LongitudinalDynamicsContext:
    dt: float
    trim_u: float
    trim_w: float
    trim_theta: float
    trim_pitch_rate: float
    trim_tas: float
    trim_alpha: float
    trim_pdyn: float
    trim_thrust: float
    trim_qdot: float
    trim_ax: float
    trim_az: float
    mass: float
    pitch_inertia: float
    reference_area: float
    reference_chord: float
    thrust_tilt_angle: float
    thrust_moment_arm: float
    air_density: float
    reference_speed: float
    cd0: float
    cd_alpha: float
    cd_v: float
    cl0: float
    cl_alpha: float
    cl_v: float
    cm0: float
    cm_alpha: float
    cm_delta_e: float
    cm_q: float
    cm_v: float
    gravity: float = 9.80665


def build_longitudinal_model_definition(
    data_config: dict[str, Any],
    ukf_config: dict[str, Any],
) -> LongitudinalModelDefinition:
    dataset_cfg = data_config["identification_dataset"]
    observation_columns = list(dataset_cfg["observation_columns"])
    if "QDOT" in observation_columns:
        raise ValueError(
            "The paper-aligned HFB-320 observation vector must exclude QDOT. "
            "Keep QDOT only as an auxiliary channel for reference validation or initialization."
        )
    phi_values = ukf_config["initialization"]["coefficient_transition"]["phi"]
    phi_array = np.asarray(phi_values, dtype=float)
    if phi_array.ndim == 1:
        phi = np.diag(phi_array)
    elif phi_array.ndim == 2:
        phi = phi_array
    else:
        raise ValueError("Coefficient transition must be a vector or a square matrix.")
    model_definition = LongitudinalModelDefinition(
        state_columns=list(dataset_cfg["state_columns"]),
        coefficient_names=list(dataset_cfg["coefficient_names"]),
        control_columns=list(dataset_cfg["control_columns"]),
        observation_columns=observation_columns,
        coefficient_phi=phi,
    )
    if model_definition.coefficient_names != model_definition.paper_coefficient_names:
        raise ValueError(
            "Paper-aligned coefficient ordering must follow [c1, c2, c], for example "
            "[CA1, CN1, CM1, CA2, CN2, CM2, CA, CN, CM] in the HFB-320 case."
        )
    return model_definition


def build_initial_augmented_state(
    sequence_data: dict[str, np.ndarray],
    model_definition: LongitudinalModelDefinition,
    coefficient_init: dict[str, float],
    data_config: dict[str, Any] | None = None,
    initialization_config: dict[str, Any] | None = None,
) -> np.ndarray:
    observation_map = {
        name: sequence_data["y_raw"][0, idx]
        for idx, name in enumerate(sequence_data["observation_columns"])
    }
    raw_feature_map = {
        name: sequence_data["raw_feature_map"][0, idx]
        for idx, name in enumerate(sequence_data["raw_feature_columns"])
    }
    tas0 = float(raw_feature_map.get("TASCG", observation_map.get("TASCG", 0.0)))
    alpha0 = float(raw_feature_map.get("ALFCG", observation_map.get("ALFCG", 0.0)))
    u0, w0 = _speed_to_body_velocity(tas0, alpha0)
    derived_state_map = {
        "u": u0,
        "w": w0,
        "q": float(raw_feature_map.get("Q", observation_map.get("Q", 0.0))),
        "theta": float(raw_feature_map.get("THE", observation_map.get("THE", 0.0))),
        # Backward-compatible aliases in case a config still uses engineering names.
        "TASCG": tas0,
        "ALFCG": alpha0,
        "Q": float(raw_feature_map.get("Q", observation_map.get("Q", 0.0))),
        "THE": float(raw_feature_map.get("THE", observation_map.get("THE", 0.0))),
    }
    coefficient_seed_mode = str(
        (initialization_config or {}).get("coefficient_seed_mode", "zero")
    ).lower()
    seeded_coefficients = dict(coefficient_init)
    if coefficient_seed_mode == "formula69":
        if data_config is None:
            raise ValueError("data_config is required when coefficient_seed_mode='formula69'.")
        seeded_coefficients.update(
            _estimate_initial_coefficients_from_formula69(
                raw_feature_map=raw_feature_map,
                observation_map=observation_map,
                data_config=data_config,
            )
        )

    state0 = []
    for name in model_definition.state_columns:
        if name in derived_state_map:
            state0.append(float(derived_state_map[name]))
        elif name in raw_feature_map:
            state0.append(float(raw_feature_map[name]))
        elif name in observation_map:
            state0.append(float(observation_map[name]))
        else:
            raise KeyError(f"State column {name} is not available in the packaged data.")

    coeff0 = [float(seeded_coefficients[name]) for name in model_definition.coefficient_names]
    return np.asarray(state0 + coeff0, dtype=float)


def build_longitudinal_dynamics_context(
    sequence_data: dict[str, np.ndarray],
    feature_data: dict[str, np.ndarray],
    initial_state: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    data_config: dict[str, Any],
) -> LongitudinalDynamicsContext:
    feature_column_names = feature_data["feature_columns"].tolist()
    feature_map = {
        name: float(feature_data["raw_features"][0, idx])
        for idx, name in enumerate(feature_column_names)
    }
    observation_map = {
        name: float(sequence_data["y_raw"][0, idx])
        for idx, name in enumerate(sequence_data["observation_columns"])
    }
    constants = data_config["dynamics"]["physical_constants"]
    aero = data_config["dynamics"]["aerodynamic_derivatives"]
    state_map = {
        name: float(initial_state[idx])
        for idx, name in enumerate(model_definition.state_columns)
    }
    trim_u = float(state_map.get("u", 0.0))
    trim_w = float(state_map.get("w", 0.0))
    trim_q = float(state_map.get("q", state_map.get("Q", 0.0)))
    trim_theta = float(state_map.get("theta", state_map.get("THE", 0.0)))
    trim_tas, trim_alpha = _body_velocity_to_speed_axis(trim_u, trim_w)
    return LongitudinalDynamicsContext(
        dt=float(sequence_data["dt"][0]),
        trim_u=trim_u,
        trim_w=trim_w,
        trim_theta=trim_theta,
        trim_pitch_rate=trim_q,
        trim_tas=trim_tas,
        trim_alpha=trim_alpha,
        trim_pdyn=float(feature_map["PDYN"]),
        trim_thrust=float(feature_map["THRUST"]),
        trim_qdot=float(feature_map.get("QDOT", 0.0)),
        trim_ax=float(observation_map["AXCG"]),
        trim_az=float(observation_map["AZCG"]),
        mass=float(constants["mass"]),
        pitch_inertia=float(constants["pitch_inertia"]),
        reference_area=float(constants["reference_area"]),
        reference_chord=float(constants["reference_chord"]),
        thrust_tilt_angle=float(constants["thrust_tilt_angle"]),
        thrust_moment_arm=float(constants["thrust_moment_arm"]),
        air_density=float(constants["air_density"]),
        reference_speed=float(constants["reference_speed"]),
        cd0=float(aero["cd0"]),
        cd_alpha=float(aero["cd_alpha"]),
        cd_v=float(aero["cd_v"]),
        cl0=float(aero["cl0"]),
        cl_alpha=float(aero["cl_alpha"]),
        cl_v=float(aero["cl_v"]),
        cm0=float(aero["cm0"]),
        cm_alpha=float(aero["cm_alpha"]),
        cm_delta_e=float(aero["cm_delta_e"]),
        cm_q=float(aero["cm_q"]),
        cm_v=float(aero["cm_v"]),
        gravity=float(constants["gravity"]),
    )


def build_initial_covariances(
    model_definition: LongitudinalModelDefinition,
    ukf_config: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    init_cfg = ukf_config["initialization"]
    p_diag = np.asarray(
        init_cfg["covariance_diag"]["state"] + init_cfg["covariance_diag"]["coefficient"],
        dtype=float,
    )
    q_diag = np.asarray(
        init_cfg["process_noise_diag"]["state"]
        + init_cfg["process_noise_diag"]["coefficient"],
        dtype=float,
    )
    r_diag = np.asarray(init_cfg["measurement_noise_diag"], dtype=float)

    if p_diag.size != model_definition.augmented_dim:
        raise ValueError("Initial covariance dimension does not match augmented state dimension.")
    if q_diag.size != model_definition.augmented_dim:
        raise ValueError("Process noise dimension does not match augmented state dimension.")
    if r_diag.size != len(model_definition.observation_columns):
        raise ValueError("Measurement noise dimension does not match observation dimension.")

    return np.diag(p_diag), np.diag(q_diag), np.diag(r_diag)


def _coefficient_state_derivative(
    coefficient_state: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    dt: float,
) -> np.ndarray:
    coefficient_map = {
        name: float(coefficient_state[idx])
        for idx, name in enumerate(model_definition.coefficient_names)
    }
    required_chain_states = set(model_definition.deterministic_coefficient_names)
    required_chain_states.update(model_definition.markov_1_coefficient_names)
    required_chain_states.update(model_definition.markov_2_coefficient_names)
    if required_chain_states.issubset(coefficient_map):
        derivative_map: dict[str, float] = {}
        for name in model_definition.coefficient_names:
            if name.endswith("2"):
                derivative_map[name] = 0.0
            elif name.endswith("1"):
                base_name = name[:-1]
                derivative_map[name] = coefficient_map[f"{base_name}2"]
            else:
                derivative_map[name] = coefficient_map[f"{name}1"]
        return np.asarray(
            [derivative_map[name] for name in model_definition.coefficient_names],
            dtype=float,
        )
    if dt <= 0.0:
        return np.zeros_like(coefficient_state, dtype=float)
    return (model_definition.coefficient_phi @ coefficient_state - coefficient_state) / dt


def coefficient_random_walk(
    coefficient_state: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    dt: float,
) -> np.ndarray:
    derivative = _coefficient_state_derivative(
        coefficient_state=coefficient_state,
        model_definition=model_definition,
        dt=dt,
    )
    return coefficient_state + dt * derivative


def split_augmented_state(
    augmented_state: np.ndarray,
    model_definition: LongitudinalModelDefinition,
) -> tuple[np.ndarray, np.ndarray]:
    state = augmented_state[: model_definition.state_dim]
    coefficients = augmented_state[model_definition.state_dim :]
    return state, coefficients


def _coefficient_state_map(
    coefficients: np.ndarray,
    model_definition: LongitudinalModelDefinition,
) -> dict[str, float]:
    return {
        name: float(coefficients[idx])
        for idx, name in enumerate(model_definition.coefficient_names)
    }


def _extract_control_inputs(
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
) -> dict[str, float]:
    control_values = np.asarray(control, dtype=float).reshape(-1)
    control_map = {
        name: float(control_values[idx])
        for idx, name in enumerate(model_definition.control_columns[: control_values.size])
    }
    return {
        "DELV": float(control_map.get("DELV", 0.0)),
        "PDYN": float(control_map.get("PDYN", 0.0)),
        "THRUST": float(control_map.get("THRUST", 0.0)),
    }


def _speed_to_body_velocity(tas: float, alpha: float) -> tuple[float, float]:
    tas_value = float(tas)
    alpha_value = float(alpha)
    return (
        float(tas_value * np.cos(alpha_value)),
        float(tas_value * np.sin(alpha_value)),
    )


def _body_velocity_to_speed_axis(u: float, w: float) -> tuple[float, float]:
    u_value = float(u)
    w_value = float(w)
    tas = float(np.hypot(u_value, w_value))
    alpha = float(np.arctan2(w_value, u_value))
    return tas, alpha


def _safe_airspeed(tas: float, minimum_speed: float = 30.0) -> float:
    return max(abs(float(tas)), minimum_speed)


def _safe_dynamic_pressure(qbar: float, minimum_pressure: float = 1e-6) -> float:
    return max(float(qbar), minimum_pressure)


def _formula69_coefficient_map(
    raw_feature_map: dict[str, float],
    observation_map: dict[str, float],
    data_config: dict[str, Any],
) -> dict[str, float]:
    constants = data_config["dynamics"]["physical_constants"]
    tas = float(raw_feature_map.get("TASCG", observation_map.get("TASCG", 0.0)))
    qbar = float(raw_feature_map.get("PDYN", 0.0))
    if qbar <= 0.0:
        qbar = 0.5 * float(constants["air_density"]) * tas**2
    qbar = _safe_dynamic_pressure(qbar)
    reference_area = float(constants["reference_area"])
    reference_chord = float(constants["reference_chord"])
    mass = float(constants["mass"])
    pitch_inertia = float(constants["pitch_inertia"])
    thrust = float(raw_feature_map.get("THRUST", 0.0))
    thrust_tilt_angle = float(constants["thrust_tilt_angle"])
    thrust_moment_arm = float(constants["thrust_moment_arm"])
    ax = float(observation_map.get("AXCG", 0.0))
    az = float(observation_map.get("AZCG", 0.0))
    qdot = float(raw_feature_map.get("QDOT", observation_map.get("QDOT", 0.0)))
    aerodynamic_scale = qbar * reference_area
    moment_scale = aerodynamic_scale * reference_chord
    return {
        "CA": float(
            (-mass * ax + thrust * np.cos(thrust_tilt_angle)) / aerodynamic_scale
        ),
        "CN": float(
            (-(mass * az + thrust * np.sin(thrust_tilt_angle))) / aerodynamic_scale
        ),
        "CM": float((pitch_inertia * qdot - thrust * thrust_moment_arm) / moment_scale),
    }


def _estimate_initial_coefficients_from_formula69(
    raw_feature_map: dict[str, float],
    observation_map: dict[str, float],
    data_config: dict[str, Any],
) -> dict[str, float]:
    return _formula69_coefficient_map(
        raw_feature_map=raw_feature_map,
        observation_map=observation_map,
        data_config=data_config,
    )


def compute_formula69_baseline_history(
    raw_features: np.ndarray,
    feature_columns: list[str],
    observations: np.ndarray,
    observation_columns: list[str],
    data_config: dict[str, Any],
) -> tuple[list[str], np.ndarray]:
    feature_array = np.asarray(raw_features, dtype=float)
    observation_array = np.asarray(observations, dtype=float)
    if feature_array.ndim != 2 or observation_array.ndim != 2:
        raise ValueError("Formula69 baseline inputs must be two-dimensional arrays.")
    if feature_array.shape[0] != observation_array.shape[0]:
        raise ValueError("Feature and observation histories must share the same length.")

    coefficient_names = ["CA", "CN", "CM"]
    baseline_history = np.zeros((feature_array.shape[0], len(coefficient_names)), dtype=float)
    for idx in range(feature_array.shape[0]):
        raw_feature_map = {
            name: float(feature_array[idx, col_idx])
            for col_idx, name in enumerate(feature_columns)
        }
        observation_map = {
            name: float(observation_array[idx, col_idx])
            for col_idx, name in enumerate(observation_columns)
        }
        coefficient_map = _formula69_coefficient_map(
            raw_feature_map=raw_feature_map,
            observation_map=observation_map,
            data_config=data_config,
        )
        baseline_history[idx] = [coefficient_map[name] for name in coefficient_names]
    return coefficient_names, baseline_history


def _dynamic_pressure(
    control_inputs: dict[str, float],
    tas: float,
    context: LongitudinalDynamicsContext,
) -> float:
    pdyn = float(control_inputs["PDYN"])
    if abs(pdyn) > 1e-6:
        return max(pdyn, 1e-6)
    return max(0.5 * context.air_density * float(tas) ** 2, 1e-6)


def _reduced_pitch_rate(
    pitch_rate: float,
    context: LongitudinalDynamicsContext,
) -> float:
    return float(pitch_rate) * context.reference_chord / (2.0 * context.reference_speed)


def _speed_axis_aerodynamic_coefficients(
    state: np.ndarray,
    control_inputs: dict[str, float],
    context: LongitudinalDynamicsContext,
) -> tuple[float, float, float]:
    body_u, body_w, pitch_rate, _ = state
    tas, alpha = _body_velocity_to_speed_axis(body_u, body_w)
    delv = float(control_inputs["DELV"])
    speed_ratio = float(tas) / context.reference_speed
    reduced_pitch_rate = _reduced_pitch_rate(pitch_rate, context)

    drag_coefficient = (
        context.cd0
        + context.cd_alpha * alpha
        + context.cd_v * speed_ratio
    )
    lift_coefficient = (
        context.cl0
        + context.cl_alpha * alpha
        + context.cl_v * speed_ratio
    )
    moment_coefficient = (
        context.cm0
        + context.cm_alpha * alpha
        + context.cm_delta_e * delv
        + context.cm_q * reduced_pitch_rate
        + context.cm_v * speed_ratio
    )
    return (
        float(drag_coefficient),
        float(lift_coefficient),
        float(moment_coefficient),
    )


def _body_axis_aerodynamic_coefficients(
    coefficients: np.ndarray,
    model_definition: LongitudinalModelDefinition,
) -> tuple[float, float, float]:
    coefficient_map = _coefficient_state_map(coefficients, model_definition)
    return (
        float(coefficient_map.get("CA", 0.0)),
        float(coefficient_map.get("CN", 0.0)),
        float(coefficient_map.get("CM", 0.0)),
    )


def _body_axis_force_and_moment_model(
    state: np.ndarray,
    control_inputs: dict[str, float],
    coefficients: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> tuple[float, float, float]:
    body_u, body_w, _, _ = state
    tas, _ = _body_velocity_to_speed_axis(body_u, body_w)
    qbar = _dynamic_pressure(control_inputs, tas, context)
    axial_coefficient, normal_coefficient, moment_coefficient = (
        _body_axis_aerodynamic_coefficients(
            coefficients=coefficients,
            model_definition=model_definition,
        )
    )
    aerodynamic_scale = qbar * context.reference_area
    axial_aerodynamic_force = aerodynamic_scale * axial_coefficient
    normal_aerodynamic_force = aerodynamic_scale * normal_coefficient
    pitch_moment = (
        aerodynamic_scale * context.reference_chord * moment_coefficient
        + float(control_inputs["THRUST"]) * context.thrust_moment_arm
    )
    return (
        float(axial_aerodynamic_force),
        float(normal_aerodynamic_force),
        float(pitch_moment),
    )


def _body_axis_specific_forces(
    state: np.ndarray,
    control_inputs: dict[str, float],
    coefficients: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> tuple[float, float]:
    axial_aerodynamic_force, normal_aerodynamic_force, _ = _body_axis_force_and_moment_model(
        state=state,
        control_inputs=control_inputs,
        coefficients=coefficients,
        model_definition=model_definition,
        context=context,
    )
    thrust = float(control_inputs["THRUST"])
    axial_acceleration = (
        thrust * np.cos(context.thrust_tilt_angle) - axial_aerodynamic_force
    ) / context.mass
    normal_acceleration = (
        -(thrust * np.sin(context.thrust_tilt_angle) + normal_aerodynamic_force)
    ) / context.mass
    return (
        float(axial_acceleration),
        float(normal_acceleration),
    )


def short_period_dynamics(
    state: np.ndarray,
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    coefficients: np.ndarray,
    context: LongitudinalDynamicsContext,
) -> np.ndarray:
    control_inputs = _extract_control_inputs(control, model_definition)
    body_u, body_w, pitch_rate, theta = state
    axial_acceleration, normal_acceleration = _body_axis_specific_forces(
        state=state,
        control_inputs=control_inputs,
        coefficients=coefficients,
        model_definition=model_definition,
        context=context,
    )
    _, _, pitch_moment = _body_axis_force_and_moment_model(
        state=state,
        control_inputs=control_inputs,
        coefficients=coefficients,
        model_definition=model_definition,
        context=context,
    )
    body_u_dot = axial_acceleration - context.gravity * np.sin(theta)
    body_w_dot = normal_acceleration + context.gravity * np.cos(theta)
    theta_dot = pitch_rate
    pitch_rate_dot = pitch_moment / context.pitch_inertia
    return np.asarray([body_u_dot, body_w_dot, pitch_rate_dot, theta_dot], dtype=float)


def _augmented_state_derivative(
    augmented_state: np.ndarray,
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> np.ndarray:
    state, coefficients = split_augmented_state(augmented_state, model_definition)
    state_dot = short_period_dynamics(
        state=state,
        control=control,
        model_definition=model_definition,
        coefficients=coefficients,
        context=context,
    )
    coefficient_dot = _coefficient_state_derivative(
        coefficient_state=coefficients,
        model_definition=model_definition,
        dt=context.dt,
    )
    return np.concatenate([state_dot, coefficient_dot])


def _rk4_integrate_augmented_state(
    augmented_state: np.ndarray,
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> np.ndarray:
    dt = context.dt
    k1 = _augmented_state_derivative(augmented_state, control, model_definition, context)
    k2 = _augmented_state_derivative(
        augmented_state + 0.5 * dt * k1,
        control,
        model_definition,
        context,
    )
    k3 = _augmented_state_derivative(
        augmented_state + 0.5 * dt * k2,
        control,
        model_definition,
        context,
    )
    k4 = _augmented_state_derivative(
        augmented_state + dt * k3,
        control,
        model_definition,
        context,
    )
    return augmented_state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def state_transition_function(
    augmented_state: np.ndarray,
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> np.ndarray:
    return _rk4_integrate_augmented_state(
        augmented_state=augmented_state,
        control=control,
        model_definition=model_definition,
        context=context,
    )


def observation_function(
    augmented_state: np.ndarray,
    control: np.ndarray,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> np.ndarray:
    state, coefficients = split_augmented_state(augmented_state, model_definition)
    control_inputs = _extract_control_inputs(control, model_definition)
    body_u, body_w, pitch_rate, theta = state
    state_dot = short_period_dynamics(
        state,
        control,
        model_definition,
        coefficients,
        context,
    )
    tas, alpha = _body_velocity_to_speed_axis(body_u, body_w)
    pitch_rate_dot = state_dot[2]
    ax, az = _body_axis_specific_forces(
        state=state,
        control_inputs=control_inputs,
        coefficients=coefficients,
        model_definition=model_definition,
        context=context,
    )

    predicted_observation_map = {
        "TASCG": float(tas),
        "ALFCG": float(alpha),
        "THE": float(theta),
        "Q": float(pitch_rate),
        "QDOT": float(pitch_rate_dot),
        "AXCG": float(ax),
        "AZCG": float(az),
    }
    return np.asarray(
        [predicted_observation_map[name] for name in model_definition.observation_columns],
        dtype=float,
    )
