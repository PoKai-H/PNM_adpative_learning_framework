"""Dissolution regime map (uniform / wormholing / compact) in (Pe, DaII), PD_withMerge data.

Data: 960 hand-labeled runs = 6 Pe x 8 DaII x 20 seeds (21-40), d0 = 0.1, with merging.

The karst setup follows the script that produced these runs, simulation_scripts/run_rect_200x200_batch.sh:
base config simulation_scripts/config_rect_200x200_batch.txt (copied to tasks/configs/pd_rect_200x200.txt)
plus the values that script appends to it (see ``overrides``).

karst itself is installed outside the repo (install_pnm_msi.sh). Its folder is $KARST_DIR, by default
<folder containing this repo>/pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation;
the binary is $KARST_DIR/bin/karst and its src/setup.cc gives the config keys karst accepts.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from pnm_al.space import Dimension, ParameterSpace
from pnm_al.task import Task

REPO = Path(__file__).resolve().parents[1]
KARST = Path(os.environ.get(
    "KARST_DIR", REPO.parent / "pnm_install" / "karst-3.0-fracture-redissolution_rediss-lagged-precipitation"
)).expanduser()


def karst_da(pe: float, daii: float) -> float:
    """Da as run_rect_200x200_batch.sh computes it: DaII / (Pe (1 + DaII)), printed with %.6g."""
    return float(f"{daii / (pe * (1.0 + daii)):.6g}")


def overrides(p: dict[str, float], seed: int) -> dict:
    """(Pe, DaII) + seed -> karst config values, the same lines run_rect_200x200_batch.sh appends.

    Not passed on: the script's ``d_min = 0.01``. karst's setup.cc in this repo's era has no ``d_min``
    key (d_min = d0 / d_min_factor), so karst ignored that line and an override for it would be
    refused by the key check. Check the original runs' run_errors.txt before changing this.
    """
    return {
        "Da": karst_da(p["Pe"], p["DaII"]),
        "G1": p["DaII"],
        "d0": 0.1,
        "if_cut_d_min": True,
        "if_redissolution": False,
        "if_precipitation": False,
        "if_randomness_in_regular_net": False,
        "gauss_sigma_d": -0.5,
        "random_seed": seed,
        "if_save_vtk": False,
    }


TASK = Task(
    name="pd",
    description=__doc__,
    classes=["uniform", "wormholing", "compact"],
    space=ParameterSpace(
        [Dimension("Pe", 0.01, 500.0, log=True, n_grid=100),
         Dimension("DaII", 1e-5, 10.0, log=True, n_grid=100)],
        # surrogate input feature only (not karst's Da): the uniform/wormholing boundary sits at
        # DaII/Pe ~ 0.01. Kept as is so existing benchmark results stay comparable.
        derived={"log_DaI": lambda p: np.log10(p["DaII"] / p["Pe"])},
    ),
    data_csv=REPO / "data" / "PD_withMerge_seed_21-40_regimeLabel.csv",
    param_columns={"Pe": "Pe", "DaII": "DaII"},
    seed_column="seed",
    label_column="regime",
    karst_dir=KARST,
    base_config=REPO / "tasks" / "configs" / "pd_rect_200x200.txt",
    overrides=overrides,
)
