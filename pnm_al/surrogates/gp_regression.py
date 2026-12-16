"""GP regression of a measured number over the parameter space, with its gradient.

The formulas are in regression_al_log.md, sections 5 and 6. The kernel is Matern 5/2 with one length
scale per input; scikit-learn fits the hyperparameters, the posterior is computed here because the
gradient needs covariances between pairs of points.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd
from scipy.linalg import cho_solve, cholesky, solve_triangular
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern


def shrunk_sd(sd: np.ndarray, n: np.ndarray, prior_sd: float, prior_dof: float, floor: float) -> np.ndarray:
    """Seed-to-seed sd per point, pulled towards ``prior_sd`` (weight ``prior_dof``): 3 seeds alone say little."""
    n = np.asarray(n, float)
    var = np.where(n > 1, np.nan_to_num(np.asarray(sd, float)) ** 2, 0.0)
    return np.maximum(np.sqrt((prior_dof * prior_sd**2 + (n - 1) * var) / (prior_dof + n - 1)), floor)


class GPSurface:
    def __init__(self, inputs: Callable[[pd.DataFrame], np.ndarray], names: list[str], prior_sd: float,
                 prior_dof: float = 4.0, noise_floor: float = 0.0,
                 length_scale_bounds: tuple[float, float] = (0.1, 10.0), n_restarts: int = 5,
                 random_state: int = 0) -> None:
        self.inputs, self.names = inputs, list(names)
        self.prior_sd, self.prior_dof, self.noise_floor = prior_sd, prior_dof, noise_floor
        self.length_scale_bounds, self.n_restarts, self.random_state = length_scale_bounds, n_restarts, random_state

    def fit(self, points: pd.DataFrame) -> "GPSurface":
        """``points``: the parameters plus columns mean, sd, n (ResultStore.value_points)."""
        U, y = self.inputs(points), points["mean"].to_numpy(float)
        self.center, self.scale = float(y.mean()), float(y.std()) or 1.0
        sd = shrunk_sd(points["sd"], points["n"], self.prior_sd, self.prior_dof, self.noise_floor)
        alpha = sd**2 / points["n"].to_numpy(float) / self.scale**2 + 1e-10
        z = (y - self.center) / self.scale
        kernel = (ConstantKernel(1.0, (1e-2, 1e2)) *
                  Matern(np.ones(U.shape[1]), self.length_scale_bounds, nu=2.5))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)      # a length scale at its bound is fine
            fitted = GaussianProcessRegressor(kernel, alpha=alpha, n_restarts_optimizer=self.n_restarts,
                                              random_state=self.random_state).fit(U, z).kernel_
        self.signal_var = float(fitted.k1.constant_value)
        self.length_scales = np.atleast_1d(fitted.k2.length_scale)
        self.U = U
        self.L = cholesky(self._k(U[:, None], U[None]) + np.diag(alpha), lower=True)
        self.weights = cho_solve((self.L, True), z)
        return self

    def _k(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        r = np.sqrt(5.0 * (((a - b) / self.length_scales) ** 2).sum(axis=-1))
        return self.signal_var * (1 + r + r**2 / 3) * np.exp(-r)

    def _project(self, U: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        K = self._k(self.U[:, None], U[None])
        return K.T @ self.weights, solve_triangular(self.L, K, lower=True)

    def predict(self, params: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Mean and sd of the surface itself (the spread between seeds is not included)."""
        mean, V = self._project(self.inputs(params))
        var = np.clip(self.signal_var - (V**2).sum(axis=0), 0.0, None)
        return self.center + self.scale * mean, self.scale * np.sqrt(var)

    def gradient(self, params: pd.DataFrame, step: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of d y / d log10(parameter), one column per parameter (central differences)."""
        means, variances = [], []
        for name in self.names:
            Ua, Ub = (self.inputs(params.assign(**{name: params[name] * 10 ** (s * step)})) for s in (1, -1))
            ma, Va = self._project(Ua)
            mb, Vb = self._project(Ub)
            prior = 2 * (self.signal_var - self._k(Ua, Ub))
            means.append((ma - mb) / (2 * step))
            variances.append(np.clip(prior - ((Va - Vb) ** 2).sum(axis=0), 0.0, None) / (2 * step) ** 2)
        return self.scale * np.column_stack(means), self.scale**2 * np.column_stack(variances)
