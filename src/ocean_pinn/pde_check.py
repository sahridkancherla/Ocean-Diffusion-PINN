"""Check how well the measured data obey the heat equations, without a network.

Fits each candidate on the start of the record and scores it on the rest.
z is positive upwards.

diffusion:          dT/dt = d/dz(D(z) dT/dz)
steady advection:   dT/dt + w(z) dT/dz = d/dz(D(z) dT/dz)
moving advection:   same, with w(z) + w'(z, t)
neighbour average:  dT/dt copied from nearby sensors, no physics

w' at a sensor is estimated only from its neighbours, since a free w' could fit anything.
The neighbour average is the baseline that moving advection has to beat.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import lsq_linear

from .data import MooringRecord

MIN_VALID_FRACTION = 0.5  # valid samples needed for a sensor to count in a window
NEIGHBOURS = 2  # sensors on each side used to estimate w'
GRADIENT_FLOOR = 1e-3  # deg C/m, stops w' blowing up where dT/dz is near 0
FIT_ROUNDS = 3
N_KNOTS = 6  # in the D(z) and w(z) profiles


@dataclass
class BudgetTerms:
    """Finite difference terms, shape (n_window, n_interior), NaN where data is missing."""

    tendency: np.ndarray  # dT/dt at a fixed depth, deg C/s
    gradient: np.ndarray  # dT/dz, deg C/m
    flux_above: np.ndarray  # multiplies D at the interface above, deg C/m^2
    flux_below: np.ndarray  # multiplies D at the interface below, deg C/m^2
    depth: np.ndarray  # m, positive down
    interface_depth: np.ndarray  # m, positive down


@dataclass
class Score:
    name: str
    skill: float  # 1 is perfect, 0 is no better than predicting no change
    skill_by_level: np.ndarray


@dataclass
class PDECheck:
    window_days: float
    n_train_samples: int
    n_test_samples: int
    depth: np.ndarray  # m
    interface_depth: np.ndarray  # m
    scores: list[Score]
    diffusivity: np.ndarray  # m^2/s, from the diffusion fit
    advective_diffusivity: np.ndarray  # m^2/s, from the moving advection fit
    steady_velocity: np.ndarray  # m/s, from the steady advection fit
    moving_velocity_rms: float  # m/s, over the test period


def average_windows(
    record: MooringRecord, window_days: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mean temperature and z per window, and the window length in seconds."""
    if record.observed is None:
        raise ValueError("The check needs to know which samples were measured.")
    step = float(np.median(np.diff(record.time) / np.timedelta64(1, "s")))
    per_window = round(window_days * 86400 / step)
    n_window = len(record.time) // per_window
    if per_window < 1 or n_window < 3:
        raise ValueError(f"A {window_days}-day window leaves too few windows in this record.")
    n_used = n_window * per_window

    def blocks(values: np.ndarray) -> np.ndarray:
        return values[:n_used].reshape(n_window, per_window, -1)

    valid = blocks(record.observed)
    count = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        temperature = (blocks(record.temperature).astype(np.float64) * valid).sum(axis=1) / count
        z = (blocks(record.z).astype(np.float64) * valid).sum(axis=1) / count
    too_few = count < MIN_VALID_FRACTION * per_window
    temperature[too_few] = np.nan
    z[too_few] = np.nan
    return temperature, z, per_window * step


def budget_terms(temperature: np.ndarray, z: np.ndarray, window_seconds: float) -> BudgetTerms:
    with np.errstate(invalid="ignore"):
        spacing_above = z[:, :-2] - z[:, 1:-1]
        spacing_below = z[:, 1:-1] - z[:, 2:]
        spacing_above[spacing_above <= 0] = np.nan
        spacing_below[spacing_below <= 0] = np.nan

    gradient_above = (temperature[:, :-2] - temperature[:, 1:-1]) / spacing_above
    gradient_below = (temperature[:, 1:-1] - temperature[:, 2:]) / spacing_below
    total_spacing = spacing_above + spacing_below
    gradient = (gradient_above * spacing_below + gradient_below * spacing_above) / total_spacing

    def rate(values: np.ndarray) -> np.ndarray:
        result = np.full_like(values, np.nan)
        result[1:-1] = (values[2:] - values[:-2]) / (2 * window_seconds)
        return result

    # the sensors move, so subtract (dz/dt) dT/dz to get dT/dt at a fixed depth
    tendency = rate(temperature)[:, 1:-1] - rate(z)[:, 1:-1] * gradient
    return BudgetTerms(
        tendency=tendency,
        gradient=gradient,
        flux_above=2 * gradient_above / total_spacing,
        flux_below=2 * gradient_below / total_spacing,
        depth=-np.nanmean(z[:, 1:-1], axis=0),
        interface_depth=-np.nanmean((z[:, :-1] + z[:, 1:]) / 2, axis=0),
    )


def _diffusive_tendency(terms: BudgetTerms, diffusivity: np.ndarray) -> np.ndarray:
    return terms.flux_above * diffusivity[:-1] - terms.flux_below * diffusivity[1:]


def _profile_basis(n: int) -> np.ndarray:
    """Piecewise linear basis over the levels, shape (n, n_knots).

    Free values at every level make the fit zig-zag, so the profiles are kept smooth.
    """
    n_knots = min(N_KNOTS, n)
    knots = np.linspace(0, n - 1, n_knots)
    return np.stack(
        [np.interp(np.arange(n), knots, row) for row in np.eye(n_knots)],
        axis=1,
    )


def _fit_budget(
    terms: BudgetTerms,
    rows: np.ndarray,
    target: np.ndarray,
    with_velocity: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Least squares fit of D(z) >= 0 on the interfaces and w(z) on the interior levels."""
    n_interior = terms.tendency.shape[1]
    D_basis = _profile_basis(n_interior + 1)
    w_basis = _profile_basis(n_interior)
    window, level = np.nonzero(rows)
    columns = [
        terms.flux_above[window, level, None] * D_basis[level]
        - terms.flux_below[window, level, None] * D_basis[level + 1]
    ]
    if with_velocity:
        columns.append(-terms.gradient[window, level, None] * w_basis[level])
    design = np.concatenate(columns, axis=1)

    # the columns differ by orders of magnitude
    scale = np.linalg.norm(design, axis=0)
    scale[scale == 0] = 1.0
    n_D = D_basis.shape[1]
    lower = np.full(design.shape[1], -np.inf)
    lower[:n_D] = 0.0
    solution = lsq_linear(
        design / scale, target[window, level], bounds=(lower, np.inf), method="bvls"
    ).x
    solution = solution / scale
    velocity = w_basis @ solution[n_D:] if with_velocity else np.zeros(n_interior)
    return D_basis @ solution[:n_D], velocity


def _nearby_sum(values: np.ndarray) -> np.ndarray:
    """Sum over the neighbours of each level, not including the level itself."""
    total = np.zeros_like(values)
    for offset in range(1, NEIGHBOURS + 1):
        total[:, offset:] += values[:, :-offset]
        total[:, :-offset] += values[:, offset:]
    return total


def _nearby_velocity(residual: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    """Least squares w' at each sensor from its neighbours, 0 if none have data."""
    valid = np.isfinite(residual) & np.isfinite(gradient)
    moment = np.where(valid, residual * gradient, 0.0)
    weight = np.where(valid, gradient**2, 0.0)
    return -_nearby_sum(moment) / (_nearby_sum(weight) + GRADIENT_FLOOR**2)


def _nearby_mean(tendency: np.ndarray) -> np.ndarray:
    valid = np.isfinite(tendency)
    count = _nearby_sum(valid.astype(np.float64))
    with np.errstate(invalid="ignore", divide="ignore"):
        return _nearby_sum(np.where(valid, tendency, 0.0)) / count


def _score(name: str, tendency: np.ndarray, predicted: np.ndarray, rows: np.ndarray) -> Score:
    target = np.where(rows, tendency, 0.0)
    error = np.where(rows, tendency - np.nan_to_num(predicted), 0.0)
    total = (target**2).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        by_level = 1 - (error**2).sum(axis=0) / total
    return Score(name, float(1 - (error**2).sum() / total.sum()), by_level)


def check_pde(record: MooringRecord, window_days: float, test_fraction: float) -> PDECheck:
    temperature, z, window_seconds = average_windows(record, window_days)
    terms = budget_terms(temperature, z, window_seconds)

    usable = (
        np.isfinite(terms.tendency)
        & np.isfinite(terms.gradient)
        & np.isfinite(terms.flux_above)
        & np.isfinite(terms.flux_below)
    )
    is_train = np.arange(len(usable)) < int(len(usable) * (1 - test_fraction))
    train = usable & is_train[:, None]
    test = usable & ~is_train[:, None]
    if not train.any() or not test.any():
        raise ValueError(f"No usable samples in one split at a {window_days}-day window.")

    def fill(values: np.ndarray) -> np.ndarray:
        return np.nan_to_num(values)

    tendency = terms.tendency
    gradient = terms.gradient

    D_diffusion, _ = _fit_budget(terms, train, fill(tendency), with_velocity=False)
    predicted_diffusion = _diffusive_tendency(terms, D_diffusion)

    D_steady, w_steady = _fit_budget(terms, train, fill(tendency), with_velocity=True)
    predicted_steady = _diffusive_tendency(terms, D_steady) - w_steady * gradient

    moving = np.zeros_like(tendency)
    D_moving, w_mean = D_steady, w_steady
    for _ in range(FIT_ROUNDS):
        # fine to use the test period here, w' never uses the sensor's own tendency
        residual = tendency - _diffusive_tendency(terms, D_moving) + w_mean * gradient
        moving = _nearby_velocity(np.where(usable, residual, np.nan), gradient)
        D_moving, w_mean = _fit_budget(
            terms, train, fill(tendency + moving * gradient), with_velocity=True
        )
    residual = tendency - _diffusive_tendency(terms, D_moving) + w_mean * gradient
    moving = _nearby_velocity(np.where(usable, residual, np.nan), gradient)
    predicted_moving = _diffusive_tendency(terms, D_moving) - (w_mean + moving) * gradient

    predicted_neighbours = _nearby_mean(np.where(usable, tendency, np.nan))

    scores = [
        _score("diffusion", tendency, predicted_diffusion, test),
        _score("steady advection", tendency, predicted_steady, test),
        _score("moving advection", tendency, predicted_moving, test),
        _score("neighbour average", tendency, predicted_neighbours, test),
    ]
    return PDECheck(
        window_days=window_days,
        n_train_samples=int(train.sum()),
        n_test_samples=int(test.sum()),
        depth=terms.depth,
        interface_depth=terms.interface_depth,
        scores=scores,
        diffusivity=D_diffusion,
        advective_diffusivity=D_moving,
        steady_velocity=w_steady,
        moving_velocity_rms=float(np.sqrt(np.mean(moving[test] ** 2))),
    )
