"""Regression AL of the total dissolved volume dV across the uniform-wormholing transition.

Design and formulas: regression_al_log.md. The karst setup is that of the ``pd`` task. Initial data: 480 runs
(48 points, seeds 21-30) of regime_dissolution_summary_seed_21-30.csv, without the points that did not finish.
"""
from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd

from pnm_al.outcomes import VOLUME_COLUMNS, dissolved_volume
from pnm_al.space import Dimension, ParameterSpace
from pnm_al.task import RegressionTask
from tasks.pd_withmerge import KARST, REPO, overrides

DA_BAND = (1e-4, 1e-1)
CSV = "regime_dissolution_summary_seed_21-30.csv"
# data/ is not in git, so the file may also lie in the repo root (tracked, comes with git pull)
DATA_CSV = next((p for p in (REPO / "data" / CSV, REPO / CSV) if p.exists()), REPO / "data" / CSV)
STOP_D_OUT = 1.0          # d_d_dis * d0 = 10 * 0.1 (base config)


def volume_overrides(p: dict[str, float], seed: int) -> dict:
    """The ``pd`` setup with less output. The base config saves ~101 snapshots and pictures, about 7 GB per 200x200
    run; a snapshot every 10 rows of front progress instead of every 2 leaves ~21, about 1 GB (karst always saves the
    first and the last step). Output settings only, not the physics."""
    return overrides(p, seed) | {"s_save_data": -10, "if_save_ps": False}


def da(p: pd.DataFrame) -> np.ndarray:
    return (p["DaII"] / (p["Pe"] * (1.0 + p["DaII"]))).to_numpy(float)


def gp_inputs(p: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.log10(p["Pe"].to_numpy(float)), np.log10(da(p))])


def in_band(p: pd.DataFrame) -> np.ndarray:
    return (da(p) >= DA_BAND[0] * 0.999) & (da(p) <= DA_BAND[1] * 1.001)


def usable(p: pd.DataFrame) -> np.ndarray:
    """Without Pe 500, DaII 1e-5 (all seeds stop at time 0.90) and Pe 0.01, DaII >= 0.01 (not broken through)."""
    pe, daii = p["Pe"].to_numpy(float), p["DaII"].to_numpy(float)
    return ~((pe > 499) & (daii < 1.1e-5)) & ~((pe < 0.011) & (daii > 0.0099))


TASK = RegressionTask(
    name="pd_volume",
    description=__doc__,
    classes=[],
    space=ParameterSpace([Dimension("Pe", 0.01, 500.0, log=True), Dimension("DaII", 1e-5, 10.0, log=True)]),
    data_csv=DATA_CSV,
    param_columns={"Pe": "Pe", "DaII": "DaII"},
    seed_column="seed",
    label_column="deltaVA",
    csv_values={"porosity": "final_porosity", "end_time": "final_time"},
    karst_dir=KARST,
    base_config=REPO / "tasks" / "configs" / "pd_rect_200x200.txt",
    overrides=volume_overrides,
    measure=partial(dissolved_volume, stop_d_out=STOP_D_OUT),
    value_columns=VOLUME_COLUMNS,
    gp_inputs=gp_inputs,
    in_band=in_band,
    usable=usable,
    quota_box={"Pe": [100.0, 500.0], "DaII": [1.0, 10.0]},
    noise_floor=150.0,
    track_along="Pe",
    track_levels={"DaII": [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]},
)
