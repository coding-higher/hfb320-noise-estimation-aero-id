from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from models.dynamics import (
    LongitudinalDynamicsContext,
    LongitudinalModelDefinition,
    observation_function,
    state_transition_function,
)


Array = np.ndarray


@dataclass
class SRUKFForwardPassResult:
    filtered_means: Array
    filtered_covariances: Array
    filtered_sqrt_covariances: Array
    predicted_means: Array
    predicted_covariances: Array
    predicted_sqrt_covariances: Array
    predicted_measurements: Array
    innovations: Array
    innovation_covariances: Array
    innovation_sqrt_covariances: Array
    log_likelihood: float


@dataclass
class URTTSSmoothingResult:
    smoothed_means: Array
    smoothed_covariances: Array
    smoothed_sqrt_covariances: Array
    smoother_gains: Array


@dataclass
class ResidualComputationResult:
    process_residuals: Array
    measurement_residuals: Array


def _symmetrize(matrix: Array) -> Array:
    return 0.5 * (matrix + matrix.T)


def _regularize_covariance(
    covariance: Array,
    variance_floor: float,
    force_diagonal: bool = False,
) -> Array:
    covariance = _symmetrize(np.asarray(covariance, dtype=float))
    if force_diagonal:
        diagonal = np.maximum(np.diag(covariance), variance_floor)
        return np.diag(diagonal)

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    clipped_eigenvalues = np.maximum(eigenvalues, variance_floor)
    regularized = eigenvectors @ np.diag(clipped_eigenvalues) @ eigenvectors.T
    return _symmetrize(regularized)


def _stable_cholesky(matrix: Array, initial_jitter: float = 1e-9) -> Array:
    jitter = initial_jitter
    identity = np.eye(matrix.shape[0], dtype=float)
    sym_matrix = _symmetrize(matrix)
    for _ in range(8):
        try:
            return _normalize_lower_triangular(
                np.linalg.cholesky(sym_matrix + jitter * identity)
            )
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("Failed to compute a stable Cholesky factor.")


def _normalize_lower_triangular(factor: Array) -> Array:
    lower = np.tril(np.asarray(factor, dtype=float))
    diagonal = np.diag(lower)
    signs = np.where(diagonal < 0.0, -1.0, 1.0)
    normalized = lower * signs[None, :]
    return np.tril(normalized)


def _covariance_from_sqrt(sqrt_covariance: Array) -> Array:
    lower = np.asarray(sqrt_covariance, dtype=float)
    return _symmetrize(lower @ lower.T)


def _qr_based_sqrt(stacked_columns: Array, dimension: int) -> Array:
    matrix = np.asarray(stacked_columns, dtype=float)
    if matrix.size == 0:
        return np.zeros((dimension, dimension), dtype=float)
    _, upper = np.linalg.qr(matrix.T, mode="reduced")
    return _normalize_lower_triangular(upper.T)


def _cholupdate_upper(upper: Array, vector: Array, sign: float) -> Array:
    updated_upper = np.array(upper, dtype=float, copy=True)
    working_vector = np.array(vector, dtype=float, copy=True).reshape(-1)
    if updated_upper.shape[0] != updated_upper.shape[1]:
        raise ValueError("Cholesky update requires a square triangular factor.")
    if working_vector.size != updated_upper.shape[0]:
        raise ValueError("Update vector dimension does not match triangular factor.")
    if sign not in (-1.0, 1.0):
        raise ValueError("Cholesky update sign must be +1 or -1.")

    for index in range(updated_upper.shape[0]):
        diagonal_value = float(updated_upper[index, index])
        candidate = diagonal_value**2 + sign * working_vector[index] ** 2
        if candidate <= 0.0:
            raise np.linalg.LinAlgError(
                "Cholesky downdate produced a non-positive diagonal term."
            )
        radius = float(np.sqrt(candidate))
        cosine = radius / diagonal_value
        sine = working_vector[index] / diagonal_value
        updated_upper[index, index] = radius
        if index + 1 >= updated_upper.shape[0]:
            continue
        tail = updated_upper[index, index + 1 :]
        if sign > 0.0:
            updated_upper[index, index + 1 :] = (tail + sine * working_vector[index + 1 :]) / cosine
        else:
            updated_upper[index, index + 1 :] = (tail - sine * working_vector[index + 1 :]) / cosine
        working_vector[index + 1 :] = (
            cosine * working_vector[index + 1 :]
            - sine * updated_upper[index, index + 1 :]
        )
    return updated_upper


def cholupdate_lower(
    lower: Array,
    update: Array,
    sign: float,
) -> Array:
    update_matrix = np.asarray(update, dtype=float)
    if update_matrix.ndim == 1:
        update_columns = update_matrix.reshape(-1, 1)
    elif update_matrix.ndim == 2:
        update_columns = update_matrix
    else:
        raise ValueError("Cholesky update accepts a vector or a matrix of column updates.")

    updated_upper = np.asarray(lower, dtype=float).T
    for column_index in range(update_columns.shape[1]):
        updated_upper = _cholupdate_upper(
            updated_upper,
            update_columns[:, column_index],
            sign,
        )
    return _normalize_lower_triangular(updated_upper.T)


def compute_unscented_weights(
    dimension: int,
    alpha: float,
    beta: float,
    kappa: float,
) -> tuple[float, Array, Array]:
    lambda_value = alpha**2 * (dimension + kappa) - dimension
    scale = dimension + lambda_value
    if scale <= 0.0:
        raise ValueError("Unscented transform scale must be positive.")

    wm = np.full(2 * dimension + 1, 1.0 / (2.0 * scale), dtype=float)
    wc = np.full(2 * dimension + 1, 1.0 / (2.0 * scale), dtype=float)
    wm[0] = lambda_value / scale
    wc[0] = lambda_value / scale + (1.0 - alpha**2 + beta)
    return scale, wm, wc


def generate_sigma_points(mean: Array, sqrt_covariance: Array, gamma: float) -> Array:
    dimension = mean.size
    sigma_points = np.zeros((2 * dimension + 1, dimension), dtype=float)
    sigma_points[0] = mean
    for idx in range(dimension):
        offset = gamma * sqrt_covariance[:, idx]
        sigma_points[idx + 1] = mean + offset
        sigma_points[dimension + idx + 1] = mean - offset
    return sigma_points


def square_root_unscented_statistics(
    sigma_points: Array,
    wm: Array,
    wc: Array,
    additive_noise_sqrt: Array | None = None,
) -> tuple[Array, Array, Array, Array]:
    mean = np.sum(wm[:, None] * sigma_points, axis=0)
    deviations = sigma_points - mean
    stacked_columns: list[Array] = []
    for idx in range(1, sigma_points.shape[0]):
        weight = float(wc[idx])
        if abs(weight) < 1e-15:
            continue
        stacked_columns.append(np.sqrt(abs(weight)) * deviations[idx])
    if additive_noise_sqrt is not None:
        noise_sqrt = np.asarray(additive_noise_sqrt, dtype=float)
        for idx in range(noise_sqrt.shape[1]):
            stacked_columns.append(noise_sqrt[:, idx])

    if stacked_columns:
        sqrt_covariance = _qr_based_sqrt(
            np.column_stack(stacked_columns),
            dimension=mean.size,
        )
    else:
        sqrt_covariance = np.zeros((mean.size, mean.size), dtype=float)

    central_weight = float(wc[0])
    if abs(central_weight) >= 1e-15:
        try:
            sqrt_covariance = cholupdate_lower(
                sqrt_covariance,
                np.sqrt(abs(central_weight)) * deviations[0],
                sign=1.0 if central_weight > 0.0 else -1.0,
            )
        except np.linalg.LinAlgError:
            covariance = np.zeros((mean.size, mean.size), dtype=float)
            for idx in range(sigma_points.shape[0]):
                covariance += wc[idx] * np.outer(deviations[idx], deviations[idx])
            if additive_noise_sqrt is not None:
                covariance += _covariance_from_sqrt(additive_noise_sqrt)
            covariance = _regularize_covariance(covariance, variance_floor=1e-12)
            sqrt_covariance = _stable_cholesky(covariance)
            return mean, covariance, sqrt_covariance, deviations

    covariance = _covariance_from_sqrt(sqrt_covariance)
    return mean, covariance, sqrt_covariance, deviations


def cross_covariance(
    x_deviations: Array,
    y_deviations: Array,
    wc: Array,
) -> Array:
    covariance = np.zeros((x_deviations.shape[1], y_deviations.shape[1]), dtype=float)
    for idx in range(x_deviations.shape[0]):
        covariance += wc[idx] * np.outer(x_deviations[idx], y_deviations[idx])
    return covariance


def _predict_measurements(
    sigma_points: Array,
    control: Array,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> Array:
    return np.asarray(
        [
            observation_function(point, control, model_definition, context)
            for point in sigma_points
        ],
        dtype=float,
    )


def _predict_states(
    sigma_points: Array,
    control: Array,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
) -> Array:
    return np.asarray(
        [
            state_transition_function(point, control, model_definition, context)
            for point in sigma_points
        ],
        dtype=float,
    )


def _state_prediction_summary(
    mean: Array,
    sqrt_covariance: Array,
    control: Array,
    model_definition: LongitudinalModelDefinition,
    context: LongitudinalDynamicsContext,
    gamma: float,
    wm: Array,
    wc: Array,
    process_noise_sqrt: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    sigma_points = generate_sigma_points(mean, sqrt_covariance, gamma)
    predicted_sigma_points = _predict_states(
        sigma_points=sigma_points,
        control=control,
        model_definition=model_definition,
        context=context,
    )
    predicted_mean, predicted_covariance, predicted_sqrt_covariance, predicted_deviations = square_root_unscented_statistics(
        predicted_sigma_points,
        wm,
        wc,
        additive_noise_sqrt=process_noise_sqrt,
    )
    filtered_deviations = sigma_points - mean
    cross_cov = cross_covariance(filtered_deviations, predicted_deviations, wc)
    return (
        predicted_mean,
        predicted_covariance,
        predicted_sqrt_covariance,
        predicted_sigma_points,
        cross_cov,
    )


def _gaussian_log_likelihood(residual: Array, covariance: Array) -> float:
    sign, log_det = np.linalg.slogdet(covariance)
    if sign <= 0.0:
        return float("-inf")
    quadratic = residual.T @ np.linalg.solve(covariance, residual)
    dim = residual.size
    return float(-0.5 * (dim * np.log(2.0 * np.pi) + log_det + quadratic))


def run_srukf_forward_pass(
    sequence_data: dict[str, Array],
    model_definition: LongitudinalModelDefinition,
    initial_mean: Array,
    initial_covariance: Array,
    process_noise: Array,
    measurement_noise: Array,
    ukf_params: dict[str, float],
    context: LongitudinalDynamicsContext,
) -> SRUKFForwardPassResult:
    time = np.asarray(sequence_data["time"], dtype=float)
    controls = np.asarray(sequence_data["u_raw"], dtype=float)
    observations = np.asarray(sequence_data["y_raw"], dtype=float)
    num_steps = time.shape[0]
    state_dim = initial_mean.size
    measurement_dim = observations.shape[1]

    scale, wm, wc = compute_unscented_weights(
        dimension=state_dim,
        alpha=float(ukf_params["alpha"]),
        beta=float(ukf_params["beta"]),
        kappa=float(ukf_params["kappa"]),
    )
    gamma = float(np.sqrt(scale))

    filtered_means = np.zeros((num_steps, state_dim), dtype=float)
    filtered_covariances = np.zeros((num_steps, state_dim, state_dim), dtype=float)
    filtered_sqrt_covariances = np.zeros((num_steps, state_dim, state_dim), dtype=float)
    predicted_means = np.zeros((num_steps, state_dim), dtype=float)
    predicted_covariances = np.zeros((num_steps, state_dim, state_dim), dtype=float)
    predicted_sqrt_covariances = np.zeros((num_steps, state_dim, state_dim), dtype=float)
    predicted_measurements = np.zeros((num_steps, measurement_dim), dtype=float)
    innovations = np.zeros((num_steps, measurement_dim), dtype=float)
    innovation_covariances = np.zeros((num_steps, measurement_dim, measurement_dim), dtype=float)
    innovation_sqrt_covariances = np.zeros(
        (num_steps, measurement_dim, measurement_dim),
        dtype=float,
    )

    initial_sqrt_covariance = _stable_cholesky(initial_covariance)
    process_noise_sqrt = _stable_cholesky(process_noise)
    measurement_noise_sqrt = _stable_cholesky(measurement_noise)

    filtered_means[0] = initial_mean
    filtered_covariances[0] = _covariance_from_sqrt(initial_sqrt_covariance)
    filtered_sqrt_covariances[0] = initial_sqrt_covariance
    predicted_means[0] = initial_mean
    predicted_covariances[0] = _covariance_from_sqrt(initial_sqrt_covariance)
    predicted_sqrt_covariances[0] = initial_sqrt_covariance
    log_likelihood = 0.0

    for k in range(num_steps - 1):
        sigma_points = generate_sigma_points(
            filtered_means[k],
            filtered_sqrt_covariances[k],
            gamma,
        )
        predicted_sigma_points = _predict_states(
            sigma_points=sigma_points,
            control=controls[k],
            model_definition=model_definition,
            context=context,
        )
        x_pred, p_pred, s_x_pred, x_dev = square_root_unscented_statistics(
            predicted_sigma_points,
            wm,
            wc,
            additive_noise_sqrt=process_noise_sqrt,
        )

        measurement_sigma_points = _predict_measurements(
            sigma_points=predicted_sigma_points,
            control=controls[k + 1],
            model_definition=model_definition,
            context=context,
        )
        y_pred, p_yy, s_yy, y_dev = square_root_unscented_statistics(
            measurement_sigma_points,
            wm,
            wc,
            additive_noise_sqrt=measurement_noise_sqrt,
        )

        p_xy = cross_covariance(x_dev, y_dev, wc)
        update_factor = np.linalg.solve(s_yy, p_xy.T).T
        kalman_gain = np.linalg.solve(s_yy.T, update_factor.T).T
        innovation = observations[k + 1] - y_pred
        updated_mean = x_pred + kalman_gain @ innovation
        try:
            updated_sqrt_covariance = cholupdate_lower(
                s_x_pred,
                update_factor,
                sign=-1.0,
            )
            updated_covariance = _covariance_from_sqrt(updated_sqrt_covariance)
        except np.linalg.LinAlgError:
            updated_covariance = _regularize_covariance(
                p_pred - kalman_gain @ p_yy @ kalman_gain.T,
                variance_floor=1e-12,
            )
            updated_sqrt_covariance = _stable_cholesky(updated_covariance)

        predicted_means[k + 1] = x_pred
        predicted_covariances[k + 1] = p_pred
        predicted_sqrt_covariances[k + 1] = s_x_pred
        predicted_measurements[k + 1] = y_pred
        innovations[k + 1] = innovation
        innovation_covariances[k + 1] = p_yy
        innovation_sqrt_covariances[k + 1] = s_yy
        filtered_means[k + 1] = updated_mean
        filtered_covariances[k + 1] = updated_covariance
        filtered_sqrt_covariances[k + 1] = updated_sqrt_covariance
        log_likelihood += _gaussian_log_likelihood(innovation, p_yy)

    return SRUKFForwardPassResult(
        filtered_means=filtered_means,
        filtered_covariances=filtered_covariances,
        filtered_sqrt_covariances=filtered_sqrt_covariances,
        predicted_means=predicted_means,
        predicted_covariances=predicted_covariances,
        predicted_sqrt_covariances=predicted_sqrt_covariances,
        predicted_measurements=predicted_measurements,
        innovations=innovations,
        innovation_covariances=innovation_covariances,
        innovation_sqrt_covariances=innovation_sqrt_covariances,
        log_likelihood=log_likelihood,
    )


def run_urtss_backward_smoothing(
    sequence_data: dict[str, Array],
    model_definition: LongitudinalModelDefinition,
    forward_pass: SRUKFForwardPassResult,
    process_noise: Array,
    ukf_params: dict[str, float],
    context: LongitudinalDynamicsContext,
) -> URTTSSmoothingResult:
    controls = np.asarray(sequence_data["u_raw"], dtype=float)
    num_steps, state_dim = forward_pass.filtered_means.shape
    scale, wm, wc = compute_unscented_weights(
        dimension=state_dim,
        alpha=float(ukf_params["alpha"]),
        beta=float(ukf_params["beta"]),
        kappa=float(ukf_params["kappa"]),
    )
    gamma = float(np.sqrt(scale))
    process_noise_sqrt = _stable_cholesky(process_noise)

    smoothed_means = np.copy(forward_pass.filtered_means)
    smoothed_covariances = np.copy(forward_pass.filtered_covariances)
    smoothed_sqrt_covariances = np.copy(forward_pass.filtered_sqrt_covariances)
    smoother_gains = np.zeros((num_steps - 1, state_dim, state_dim), dtype=float)

    for k in range(num_steps - 2, -1, -1):
        predicted_mean, predicted_covariance, predicted_sqrt_covariance, _, cross_cov = _state_prediction_summary(
            mean=forward_pass.filtered_means[k],
            sqrt_covariance=forward_pass.filtered_sqrt_covariances[k],
            control=controls[k],
            model_definition=model_definition,
            context=context,
            gamma=gamma,
            wm=wm,
            wc=wc,
            process_noise_sqrt=process_noise_sqrt,
        )
        right_factor = np.linalg.solve(predicted_sqrt_covariance, cross_cov.T)
        smoother_gain = np.linalg.solve(predicted_sqrt_covariance.T, right_factor).T
        smoothed_means[k] = forward_pass.filtered_means[k] + smoother_gain @ (
            smoothed_means[k + 1] - predicted_mean
        )
        smoothed_covariances[k] = forward_pass.filtered_covariances[k] + smoother_gain @ (
            smoothed_covariances[k + 1] - predicted_covariance
        ) @ smoother_gain.T
        smoothed_covariances[k] = _regularize_covariance(
            smoothed_covariances[k],
            variance_floor=1e-12,
        )
        smoothed_sqrt_covariances[k] = _stable_cholesky(smoothed_covariances[k])
        smoother_gains[k] = smoother_gain

    return URTTSSmoothingResult(
        smoothed_means=smoothed_means,
        smoothed_covariances=smoothed_covariances,
        smoothed_sqrt_covariances=smoothed_sqrt_covariances,
        smoother_gains=smoother_gains,
    )


def compute_smoothed_residuals(
    sequence_data: dict[str, Array],
    model_definition: LongitudinalModelDefinition,
    smoothing_result: URTTSSmoothingResult,
    context: LongitudinalDynamicsContext,
) -> ResidualComputationResult:
    controls = np.asarray(sequence_data["u_raw"], dtype=float)
    observations = np.asarray(sequence_data["y_raw"], dtype=float)
    num_steps = smoothing_result.smoothed_means.shape[0]
    process_residuals = np.zeros((num_steps - 1, model_definition.augmented_dim), dtype=float)
    measurement_residuals = np.zeros(
        (num_steps, len(model_definition.observation_columns)),
        dtype=float,
    )

    for k in range(num_steps):
        predicted_measurement = observation_function(
            smoothing_result.smoothed_means[k],
            controls[k],
            model_definition,
            context,
        )
        measurement_residuals[k] = observations[k] - predicted_measurement

    for k in range(num_steps - 1):
        predicted_next_state = state_transition_function(
            smoothing_result.smoothed_means[k],
            controls[k],
            model_definition,
            context,
        )
        process_residuals[k] = smoothing_result.smoothed_means[k + 1] - predicted_next_state

    return ResidualComputationResult(
        process_residuals=process_residuals,
        measurement_residuals=measurement_residuals,
    )


def estimate_noise_covariance_from_residuals(
    residuals: Array,
    variance_floor: float = 1e-8,
    force_diagonal: bool = False,
) -> Array:
    residuals = np.asarray(residuals, dtype=float)
    if residuals.ndim != 2:
        raise ValueError("Residual array must be two-dimensional.")
    if residuals.shape[0] == 0:
        raise ValueError("Residual array must contain at least one sample.")

    second_moment = residuals.T @ residuals / float(residuals.shape[0])
    return _regularize_covariance(
        covariance=second_moment,
        variance_floor=variance_floor,
        force_diagonal=force_diagonal,
    )


def run_srukf_urtss(*args, **kwargs):
    raise NotImplementedError(
        "Use run_srukf_forward_pass(), run_urtss_backward_smoothing(), and "
        "compute_smoothed_residuals() for the current staged implementation."
    )
