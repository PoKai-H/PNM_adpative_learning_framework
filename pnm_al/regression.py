"""Active learning of a measured number y(x) (regression AL, no regime labels). See regression_al_log.md.

    run():  import the existing runs -> repeat:
                finish pending simulations -> measure y
                deadline / walltime / round limit reached?  -> stop (the same command continues later)
                fit the GP -> score the candidates -> select a batch -> prepare and run the simulations

Simulations, Slurm arrays, resuming and the run table are those of :class:`pnm_al.loop.ActiveLearner`.
Limits are not settings: they can differ every time the experiment is continued.
"""
from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import runner
from .acquisition import REGRESSION_ACQUISITIONS, gradient_uncertainty, select_with_quota
from .loop import ActiveLearner, StepResult
from .space import in_boxes
from .store import JsonFile, ResultStore
from .surrogates.gp_regression import GPSurface
from .task import RegressionTask

log = logging.getLogger(__name__)
SIM_SAFETY = 1.5          # start a round only if this many times the longest simulation still fits
STEP_OVERHEAD = 120.0     # seconds one controller step needs besides the simulations


@dataclass
class RegressionSettings:
    """Everything that defines a regression experiment. Saved to settings.json, must not change on resume."""

    task: str
    mode: str = "regression"
    acquisition: str = "gradient_uncertainty"
    batch_size: int = 8
    seeds: list = field(default_factory=lambda: [21, 22, 23])
    n_uncertainty: int = 1              # places per batch for the largest uncertainty
    n_region: int = 2                   # places per batch at least in the task's quota box
    penalty_decades: float = 0.35
    grid_step: float = 0.05             # candidate spacing, decades
    prior_dof: float = 4.0              # weight of the typical seed spread when a point has few seeds
    random_state: int = 0
    simulator: str = "karst"

    def __post_init__(self) -> None:
        self.seeds = [int(s) for s in self.seeds]
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must list at least one seed, each once")
        if self.acquisition not in REGRESSION_ACQUISITIONS:
            raise ValueError(f"acquisition must be one of {REGRESSION_ACQUISITIONS}, got {self.acquisition!r}")
        if min(self.n_uncertainty, self.n_region) < 0 or self.n_uncertainty + self.n_region > self.batch_size:
            raise ValueError("n_uncertainty + n_region must fit into batch_size")
        if self.grid_step <= 0:
            raise ValueError("grid_step must be > 0")


@dataclass
class Limits:
    deadline: datetime | None = None    # no new round that would end after it
    max_rounds: int | None = None
    sim_time_guess: float = 3600.0      # seconds, until a simulation was measured


class RegressionLearner(ActiveLearner):
    def __init__(self, task: RegressionTask, settings: RegressionSettings, workdir: Path,
                 karst_cmd: str | None = None, workers: int | None = None, run_timeout: float | None = None,
                 slurm: runner.SlurmConfig | None = None, limits: Limits | None = None) -> None:
        self.task, self.s = task, settings
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self._check_settings()
        self.space = task.space
        self.store = ResultStore(self.workdir, self.space.names, [], task.value_columns)
        self.state = JsonFile(self.workdir / "state.json", {"initialized": False, "round": 0, "finished": False,
                                                           "finish_reason": "", "round_seconds": []})
        self.workers = workers or runner.default_workers()
        self.run_timeout, self._karst_cmd, self.slurm = run_timeout, karst_cmd, slurm
        self.limits = limits or Limits()
        self.simulator = self._build_simulator(karst_cmd)
        self.simulator.compress = True      # the raw output is kept (profiles later), so make it small
        self.target = task.value_columns[0]
        self._candidates: pd.DataFrame | None = None

    # --------------------------------------------------------------- data
    @property
    def candidates(self) -> pd.DataFrame:
        """Regular grid in log10 of the parameters, inside the task's band (4 significant digits)."""
        if self._candidates is None:
            axes = []
            for d in self.space.dims:
                lo, hi = math.log10(d.low), math.log10(d.high)
                values = 10 ** np.linspace(lo, hi, max(2, round((hi - lo) / self.s.grid_step) + 1))
                axes.append([float(f"{v:.4g}") for v in values])
            grid = pd.MultiIndex.from_product(axes, names=self.space.names).to_frame(index=False)
            self._candidates = grid[self.task.in_band(grid)].reset_index(drop=True)
        return self._candidates

    def initialize(self) -> int:
        if self.state["initialized"]:
            return 0
        table, params, pids = self.task.load_data()
        keep = self.task.usable(params) if self.task.usable else np.ones(len(params), bool)
        records = []
        for i in np.flatnonzero(keep):
            row = table.iloc[i]
            values = {c: float(row[col]) for c, col in self.task.csv_values.items()}
            records.append({"run_id": f"import_{i:05d}", "point_id": pids[i], "round": 0,
                            "seed": int(row[self.task.seed_column]), "status": "labeled", "label_source": "import",
                            self.target: float(row[self.task.label_column]), **values, **params.iloc[i].to_dict()})
        self.store.add_runs(records)
        self.state["initialized"] = True
        self.state.save()
        log.info("imported %d runs at %d points from %s", len(records), len({r["point_id"] for r in records}),
                 self.task.data_csv)
        return len(records)

    def measure_done(self) -> None:
        """y of every finished simulation; a run without a valid outcome becomes failed, never a value."""
        updates = {}
        for run in self.store.by_status("done").to_dict("records"):
            try:
                values = self.task.measure(Path(run["run_dir"]))
                updates[run["run_id"]] = {"status": "labeled", "label_source": "measured", **values}
            except Exception as err:                      # a broken output must not stop the loop
                updates[run["run_id"]] = {"status": "failed", "warnings": str(err)}
        self.store.update_many(updates)

    # --------------------------------------------------------------- model
    def fit(self, max_round: int | None = None) -> GPSurface:
        points = self.store.value_points(self.target, max_round)
        initial = self.store.value_points(self.target, 0)
        typical = float(initial.loc[self.task.in_band(initial), "sd"].median())
        return GPSurface(self.task.gp_inputs, self.space.names, prior_sd=typical, prior_dof=self.s.prior_dof,
                         noise_floor=self.task.noise_floor, random_state=self.s.random_state).fit(points)

    def predict_map(self, pool: pd.DataFrame | None = None, model: GPSurface | None = None) -> pd.DataFrame:
        pool = self.candidates if pool is None else pool
        model = model or self.fit()
        mean, sd = model.predict(pool)
        g, v = model.gradient(pool)
        score = gradient_uncertainty(sd, g, v) if self.s.acquisition == "gradient_uncertainty" else sd
        return pool.assign(mean=mean, sd=sd, **{f"d_dlog10_{n}": g[:, i] for i, n in enumerate(self.space.names)},
                           gradient=np.linalg.norm(g, axis=1), score=score)

    def positions(self, model: GPSurface) -> list[dict]:
        """Steepest rise and peak of y along ``track_along``, at every tracked level of the other parameter."""
        (other, levels), along = next(iter(self.task.track_levels.items())), self.task.track_along
        dim = next(d for d in self.space.dims if d.name == along)
        rows = []
        for level in levels:
            line = pd.DataFrame({along: np.logspace(math.log10(dim.low), math.log10(dim.high), 471), other: level})
            line = line[self.task.in_band(line)].reset_index(drop=True)
            if len(line) < 3:
                continue
            mean, _ = model.predict(line)
            slope = model.gradient(line)[0][:, self.space.names.index(along)]
            for kind, i in (("steepest_rise", int(np.argmax(slope))), ("peak", int(np.argmax(mean)))):
                rows.append({other: level, "kind": kind, along: float(line[along][i]), "y": float(mean[i]),
                             "slope": float(slope[i]), "at_band_edge": i in (0, len(line) - 1)})
        return rows

    def update_history(self) -> None:
        """history.csv and positions.csv: one entry per finished round, written as soon as it is complete."""
        path, pos_path = self.workdir / "history.csv", self.workdir / "positions.csv"
        history = pd.read_csv(path).to_dict("records") if path.exists() else []
        positions = pd.read_csv(pos_path).to_dict("records") if pos_path.exists() else []
        runs = self.store.runs
        rounds = runs["round"].astype(int)
        for k in range(len(history), self.state["round"] + 1):
            mine = runs[rounds == k]
            if mine["status"].isin(["pending", "done"]).any():
                break
            row = {"round": k, "n_points": len(self.store.value_points(self.target, k)),
                   "n_simulations": int(((rounds > 0) & (rounds <= k)).sum()),
                   "n_failed": int(((rounds <= k) & (runs["status"] == "failed")).sum())}
            if k > 0:                       # how well did the model know the new points beforehand?
                everything = self.store.value_points(self.target, k)
                new = everything[everything["point_id"].isin(mine["point_id"])]
                if len(new):
                    predicted, _ = self.fit(k - 1).predict(new)
                    row |= {"prediction_error": float(np.abs(predicted - new["mean"]).mean()),
                            "max_prediction_error": float(np.abs(predicted - new["mean"]).max()),
                            "seed_sd": float(new["sd"].median()) if new["sd"].notna().any() else float("nan")}
            positions = [p for p in positions if p["round"] != k]
            positions += [{"round": k, **p} for p in self.positions(self.fit(k))]
            history.append(row)
            for target, table in ((pos_path, positions), (path, history)):
                tmp = target.with_name(target.name + ".tmp")
                pd.DataFrame(table).to_csv(tmp, index=False)
                tmp.replace(target)

    # --------------------------------------------------------------- loop
    def longest_simulation(self) -> float:
        t = pd.to_numeric(self.store.runs["runtime_s"], errors="coerce").max()
        return float(t) if np.isfinite(t) and t > 0 else self.limits.sim_time_guess

    def limit_reached(self, time_left: float | None) -> StepResult | None:
        lim = self.limits
        if lim.max_rounds is not None and self.state["round"] >= lim.max_rounds:
            return StepResult("finished", f"reached max_rounds = {lim.max_rounds}")
        sims = SIM_SAFETY * self.longest_simulation()
        if self.slurm is None:                                    # they share this job's cores
            sims *= math.ceil(self.s.batch_size * len(self.s.seeds) / self.workers)
        if lim.deadline is not None:
            left = lim.deadline.timestamp() - time.time()
            if left < sims:
                return StepResult("finished", f"deadline {lim.deadline:%Y-%m-%d %H:%M}: {left / 3600:.1f} h left, "
                                              f"a round may need {sims / 3600:.1f} h")
        need = (sims if self.slurm is None else 0.0) + STEP_OVERHEAD
        if time_left is not None and time_left < need:
            return StepResult("checkpoint", f"{time_left:.0f} s left in this job, a round may need {need:.0f} s")
        return None

    def run(self, time_left: Callable[[], float | None] | None = None, round_time_guess: float = 3600.0
            ) -> StepResult:
        if self.slurm is not None and self.limits.deadline is None and self.limits.max_rounds is None:
            raise ValueError("with --executor slurm give --deadline or --max-rounds, or the chain never ends")
        self.limits.sim_time_guess = round_time_guess
        self.initialize()
        while True:
            waiting = self.execute_pending()
            if waiting:
                return StepResult("waiting", waiting)
            self.measure_done()
            self.update_history()
            r = self.state["round"]
            last = self.store.runs.query("round == @r and round > 0")
            if len(last) and (last["status"] == "failed").all():
                raise RuntimeError(f"every simulation of round {r} failed, e.g. {last['warnings'].iloc[0]!r} "
                                   f"({last['run_dir'].iloc[0]}). Fix the cause, then `run_al.py retry {self.workdir}`")
            stop = self.limit_reached(time_left() if time_left is not None else None)
            if stop:
                return stop
            result = self.start_round()
            log.info("[%s] %s", result.status, result.message)
            if result.status == "finished":
                return result

    def start_round(self) -> StepResult:
        r, pool = self.state["round"] + 1, self.candidates
        model = self.fit()
        table = self.predict_map(pool, model)
        # points that failed are not tried again: they would be selected every round
        available = ~np.isin(self.space.point_ids(pool), self.store.runs["point_id"].unique())
        region = in_boxes(pool, [self.task.quota_box]) if self.task.quota_box else None
        coords = np.log10(pool[self.space.names].to_numpy(float))
        chosen = select_with_quota(table["score"].to_numpy(), table["sd"].to_numpy(), coords, self.s.batch_size,
                                   self.s.penalty_decades, available, self.s.n_uncertainty, region,
                                   self.s.n_region if self.task.quota_box else 0)
        if not chosen:
            return StepResult("finished", "no candidate points left")
        index = [i for i, _ in chosen]
        table["selected"] = ""
        table.loc[index, "selected"] = [reason for _, reason in chosen]
        round_dir = self.workdir / "rounds" / f"round_{r:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        table.to_csv(round_dir / "candidates.csv", index=False)
        np.save(round_dir / "map.npy", table["mean"].to_numpy())
        (round_dir / "model.json").write_text(json.dumps({
            "round": r, "n_points": len(model.U), "signal_sd": model.scale * math.sqrt(model.signal_var),
            "length_scales": model.length_scales.tolist(), "prior_seed_sd": model.prior_sd}, indent=2))
        self._prepare_runs(pool.iloc[index].reset_index(drop=True), r)
        return StepResult("started", f"round {r}: {len(chosen)} points x {len(self.s.seeds)} seeds")

    def relabel(self, spec: str) -> dict[str, int]:
        raise ValueError("a regression experiment has no labels")

    def summary(self) -> str:
        lines = [f"task: {self.task.name} (regression of {self.target})   workdir: {self.workdir}",
                 f"round: {self.state['round']}",
                 "runs: " + ", ".join(f"{k}={v}" for k, v in self.store.counts_by_status().items()
                                      ).replace("labeled", "measured"),
                 f"points with a value: {len(self.store.value_points(self.target))}"]
        job = self.state.get("sim_job")
        if job and len(self.store.by_status("pending")):
            lines.append(f"simulation job: {job['job_id']} (round {job['round']}, {len(job['run_ids'])} runs)")
        failed = self.store.by_status("failed")
        lines += [f"failed: {r['run_id']} ({r['point_id']}, seed {r['seed']}): {r['warnings']}"
                  for r in failed.tail(5).to_dict("records")]
        path = self.workdir / "history.csv"
        if path.exists():
            h = pd.read_csv(path)
            if "prediction_error" in h:
                lines.append("prediction error per round (seed sd): " + ", ".join(
                    f"{e:.0f} ({s:.0f})" for e, s in zip(h["prediction_error"], h["seed_sd"]) if np.isfinite(e)))
        return "\n".join(lines)
