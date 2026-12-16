#!/usr/bin/env python3
"""Test the selection of the regression AL on made-up surfaces with the peaked shape of dV (no karst).

The surface rises from 9,000 (wormholing) to a peak of 35,900 and falls to 29,500 (uniform). The rise is
    H1  a jump,   H2  gradual,   H3  two jumps with a plateau between them.
It starts from the real design (the existing 42 points, 10 seeds) with made-up values, then adds batches of 8 points
x 3 seeds. Reported per strategy: how far the rise and the peak of the fitted surface are from the true ones
(percent of Pe, mean over the tracked DaII and the repeats).

    python tools/synthetic_regression.py [repeats] [rounds]
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pnm_al.acquisition import gradient_uncertainty, select_with_quota  # noqa: E402
from pnm_al.space import in_boxes  # noqa: E402
from pnm_al.surrogates.gp_regression import GPSurface  # noqa: E402
from tasks.pd_volume import TASK, da  # noqa: E402

LOW, TOP, END = 9000.0, 35900.0, 29500.0
STRATEGIES = {                     # score, places for uncertainty, places for the quota box
    "even": ("even", 0, 0),
    "uncertainty": ("sd", 0, 0),
    "gradient x sd": ("grad", 0, 0),
    "  + 1 uncertainty": ("grad", 1, 0),
    "  + 2 box": ("grad", 0, 2),
    "  + both (default)": ("grad", 1, 2),
}
STEPS = {"H1": [(0.0, 0.02, 1.0)], "H2": [(0.0, 0.16, 1.0)], "H3": [(0.35, 0.02, 0.55), (-0.25, 0.02, 0.45)]}


def ridge(p: pd.DataFrame) -> np.ndarray:
    """log10 Da of the middle of the rise; moves a little with DaII, as in the first fit of the real data."""
    return -1.9 + 0.2 / (1 + np.exp(-(np.log10(p["DaII"].to_numpy(float)) + 1) / 0.5))


class Surface:
    def __init__(self, kind: str, rng: np.random.Generator) -> None:
        self.kind, self.shift = kind, rng.uniform(-0.2, 0.2)

    def __call__(self, p: pd.DataFrame) -> np.ndarray:
        z = np.log10(da(p)) - ridge(p) - self.shift                     # > 0: wormholing side
        rise = sum(a / (1 + np.exp(np.clip((z - c) / w, -60, 60))) for c, w, a in STEPS[self.kind])
        fall = 1 / (1 + np.exp((z + 1.25) / 0.14))
        return LOW + (TOP - LOW) * rise - (TOP - END) * fall

    def seed_sd(self, p: pd.DataFrame) -> np.ndarray:                   # larger on the rise, as in the data
        return 700 + 2500 * np.exp(-((np.log10(da(p)) - ridge(p) - self.shift) / 0.3) ** 2)

    def observe(self, p: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
        y = self(p)[:, None] + self.seed_sd(p)[:, None] * rng.standard_normal((len(p), n))
        return p.assign(mean=y.mean(axis=1), sd=y.std(axis=1, ddof=1), n=n)


def candidates(step: float = 0.1) -> pd.DataFrame:
    axes = [10 ** np.arange(np.log10(d.low), np.log10(d.high) + 1e-9, step) for d in TASK.space.dims]
    grid = pd.DataFrame(list(product(*axes)), columns=TASK.space.names)
    return grid[TASK.in_band(grid)].reset_index(drop=True)


def errors(model: GPSurface, truth: Surface) -> tuple[float, float]:
    rise, peak = [], []
    for daii in TASK.track_levels["DaII"][1:]:                          # at 1e-4 the rise is at the edge of the range
        line = pd.DataFrame({"Pe": np.logspace(-2, np.log10(500), 600), "DaII": daii})
        line = line[TASK.in_band(line)].reset_index(drop=True)
        lp, (mean, _), true = np.log10(line["Pe"].to_numpy()), model.predict(line), truth(line)
        for level in ((LOW + TOP) / 2,) if truth.kind != "H3" else (LOW + 0.275 * (TOP - LOW), LOW + 0.775 * (TOP - LOW)):
            if true[0] < level:
                rise.append(abs(lp[np.argmax(mean >= level)] - lp[np.argmax(true >= level)]))
        peak.append(abs(lp[np.argmax(mean)] - lp[np.argmax(true)]))
    return float(np.mean(rise)), float(np.mean(peak))


def one(job: tuple[str, str, int, int]) -> list[tuple]:
    kind, name, rep, rounds = job
    rng = np.random.default_rng([rep, 11])
    truth, (score, n_unc, n_reg) = Surface(kind, rng), STRATEGIES[name]
    table, params, _ = TASK.load_data()
    start = params[TASK.usable(params)].drop_duplicates().reset_index(drop=True)
    data, pool = truth.observe(start, 10, rng), candidates()
    coords, region = np.log10(pool.to_numpy(float)), in_boxes(pool, [TASK.quota_box])
    u = qmc.Sobol(2, seed=rep).random(512)
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    even = [int(np.argmin(((coords - x) ** 2).sum(axis=1))) for x in lo + u * (hi - lo)
            if TASK.in_band(pd.DataFrame([10**x], columns=pool.columns))[0]]
    even = list(dict.fromkeys(even))
    free, out = np.ones(len(pool), bool), []
    for r in range(rounds + 1):
        model = GPSurface(TASK.gp_inputs, TASK.space.names, prior_sd=700, noise_floor=TASK.noise_floor,
                          n_restarts=2).fit(data)
        out.append((kind, name, rep, r, *errors(model, truth)))
        if r == rounds:
            return out
        if score == "even":
            index = even[8 * r:8 * r + 8]
        else:
            sd = model.predict(pool)[1]
            s = gradient_uncertainty(sd, *model.gradient(pool)) if score == "grad" else sd
            index = [i for i, _ in select_with_quota(s, sd, coords, 8, 0.35, free, n_unc, region, n_reg)]
        free[index] = False
        data = pd.concat([data, truth.observe(pool.iloc[index].reset_index(drop=True), 3, rng)], ignore_index=True)


if __name__ == "__main__":
    repeats, rounds = (int(x) for x in (sys.argv[1:] + ["16", "6"][len(sys.argv) - 1:])[:2])
    jobs = list(product(STEPS, STRATEGIES, range(repeats), [rounds]))
    with ProcessPoolExecutor() as pool:
        rows = [row for part in pool.map(one, jobs) for row in part]
    t = pd.DataFrame(rows, columns=["surface", "strategy", "rep", "round", "rise", "peak"])
    t = t[t["round"].isin([0, rounds // 2, rounds])]
    for what in ("rise", "peak"):
        m = 100 * (10 ** t.groupby(["surface", "strategy", "round"])[what].mean() - 1)
        print(f"\nmean error of the {what} position, % of Pe, after round:")
        print(m.unstack().reindex(STRATEGIES, level=1).round(1).to_string())
