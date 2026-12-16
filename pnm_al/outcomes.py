"""Numbers measured from a finished simulation: the target ``y`` of the regression AL and its companions."""
from __future__ import annotations

from pathlib import Path

from .karst_io import read_time_evolution

VOLUME_COLUMNS = ["dV", "porosity", "end_time", "steps", "d_out_max"]


class OutcomeError(ValueError):
    """The run has no valid outcome (it must not enter the model)."""


def dissolved_volume(run_dir: Path, stop_d_out: float) -> dict[str, float]:
    """dV = VA_tot(first row) - VA_tot(last row) of time_evolution.out, as ``deltaVA`` of the existing data.

    Only valid when the run reached karst's stop criterion (largest outlet diameter >= ``stop_d_out`` =
    d_d_dis * d0): for a run that ended earlier, dV depends on when it ended.
    """
    table = read_time_evolution(run_dir)
    if table is None:
        raise OutcomeError("time_evolution.out is missing or unreadable")
    last = table.iloc[-1]
    if not last["d_out_max"] >= stop_d_out:
        raise OutcomeError(f"ended before the stop criterion (d_out_max = {last['d_out_max']:.4g} < {stop_d_out:g} "
                           f"at step {last['step']:.0f})")
    return {"dV": float(table["VA_tot"].iloc[0] - last["VA_tot"]), "porosity": float(last["porosity"]),
            "end_time": float(last["time"]), "steps": int(last["step"]), "d_out_max": float(last["d_out_max"])}
