#!/usr/bin/env python3
"""Single entry point. Every experiment setting is a command-line option.

  run       start or resume an experiment (exit code 0 = finished, 3 = checkpoint: resubmit,
            4 = simulations submitted / running as a Slurm job array: resume after it, see
            slurm/al_controller.sbatch)
  status    progress of a workdir
  predict   regime map from all current labels -> CSV
  relabel   label all simulated runs again with another labeler (e.g. the classifier later)
  evaluate  recompute the learning curve (curve.csv) of a workdir against the CSV ground truth
  compare   compare two workdirs round by round (replay sanity check)
  retry     set the failed simulations back to pending; the next `run` executes them again

Examples:
  python run_al.py run --task pd --workdir runs/pd_gp --surrogate dirichlet_gp --batch-size 20
  python run_al.py run --task pd --workdir runs/replay_B --pool csv --init-points 8 --seeds 21 22 \\
         --labeler csv --karst-cmd "python tools/karst_stub.py"
  python run_al.py compare runs/replay_A runs/replay_B
  python run_al.py run --task pd_volume --workdir runs/volume --deadline 2026-12-18T08:00   # regression AL
"""
from __future__ import annotations

import argparse
import json
import logging
import shlex
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pnm_al.compare import compare_workdirs  # noqa: E402
from pnm_al.loop import ActiveLearner, Settings, load_settings, retry_failed  # noqa: E402
from pnm_al.regression import Limits, RegressionLearner, RegressionSettings  # noqa: E402
from pnm_al.runner import SlurmConfig  # noqa: E402
from pnm_al.slurm import TimeLeft  # noqa: E402
from pnm_al.space import parse_box  # noqa: E402
from pnm_al.task import RegressionTask  # noqa: E402
from tasks import TASKS, get_task  # noqa: E402

EXIT_FINISHED, EXIT_CHECKPOINT, EXIT_WAITING = 0, 3, 4


def _settings_from_args(a: argparse.Namespace) -> Settings:
    params = json.loads(a.surrogate_params) if a.surrogate_params else {}
    return Settings(task=a.task, surrogate=a.surrogate, surrogate_params=params, acquisition=a.acquisition,
                    batch_strategy=a.batch_strategy, batch_size=a.batch_size, seeds=a.seeds,
                    penalty_radius=a.penalty_radius, explore_weight=a.explore_weight, n_samples=a.n_samples, max_rounds=a.max_rounds,
                    max_points=a.max_points, map_change_tol=a.map_change_tol, patience=a.patience,
                    pool=a.pool, n_grid=a.n_grid, max_candidates=a.max_candidates, init_points=a.init_points,
                    init_seeds=a.init_seeds, split_seed=a.split_seed, random_state=a.random_state,
                    labeler=a.labeler, simulator=a.simulator, exclude=[parse_box(t) for t in a.exclude])


# options of `run` that apply to regression tasks; the settings among them keep their default when not given
REGRESSION_OPTIONS = ("acquisition", "batch_size", "seeds", "n_uncertainty", "n_region", "penalty_decades",
                      "grid_step", "random_state")
RUN_OPTIONS = ("task", "workdir", "karst_cmd", "workers", "run_timeout", "executor", "sim_template",
               "sim_max_parallel", "sim_sbatch_args", "time_left", "round_time_guess", "max_rounds", "deadline",
               "command", "verbose")
REGRESSION_ONLY = ("n_uncertainty", "n_region", "penalty_decades", "grid_step", "deadline")


def _check_options(a: argparse.Namespace, given: set[str], regression: bool) -> None:
    allowed = set(REGRESSION_OPTIONS) | set(RUN_OPTIONS)
    wrong = given - allowed if regression else given & set(REGRESSION_ONLY)
    if wrong:
        raise SystemExit(f"options not used by the {'regression' if regression else 'classification'} task "
                         f"{a.task!r}: {', '.join('--' + w.replace('_', '-') for w in sorted(wrong))}")


def _given_options(parser: argparse.ArgumentParser, argv: list[str]) -> set[str]:
    """Names of the options that are on the command line (also abbreviated ones)."""
    options = {o: act.dest for act in parser._actions for o in act.option_strings if o.startswith("--")}
    names = set()
    for token in (t.split("=", 1)[0] for t in argv if t.startswith("--")):
        names |= {options[token]} if token in options else {d for o, d in options.items() if o.startswith(token)}
    return names


def _learner_for(workdir: Path, **runtime) -> ActiveLearner:
    path = Path(workdir) / "settings.json"
    if path.exists() and json.loads(path.read_text()).get("mode") == "regression":
        settings = RegressionSettings(**json.loads(path.read_text()))
        return RegressionLearner(get_task(settings.task), settings, workdir, **runtime)
    settings = load_settings(workdir)
    return ActiveLearner(get_task(settings.task), settings, workdir, **runtime)


VALUE_OPTIONS = ("--sim-sbatch-args",)          # their value starts with "-" (sbatch options)


def _join_option_values(argv: list[str]) -> list[str]:
    """`--sim-sbatch-args "-p msismall"` -> `--sim-sbatch-args=-p msismall` (argparse would take "-p ..."
    for an option of its own)."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] in VALUE_OPTIONS and i + 1 < len(argv):
            out.append(f"{argv[i]}={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="start or resume an experiment")
    r.add_argument("--task", required=True, choices=sorted(TASKS))
    r.add_argument("--workdir", required=True, type=Path)
    g = r.add_argument_group("active learning")
    g.add_argument("--surrogate", default="dirichlet_gp", help="dirichlet_gp | tabicl | random_forest")
    g.add_argument("--surrogate-params", default="", help='JSON, e.g. \'{"n_members": 8, "model": {"n_estimators": 8}}\'')
    g.add_argument("--acquisition", default="bald", help="bald | entropy | margin | random")
    g.add_argument("--batch-strategy", default="diverse", help="diverse | top_k (pure-uncertainty baseline)")
    g.add_argument("--batch-size", type=int, default=20)
    g.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43], help="seeds simulated at every new point")
    g.add_argument("--penalty-radius", type=float, default=0.05)
    g.add_argument("--explore-weight", type=float, default=0.0,
                   help="weight of the distance to the nearest labeled point in the selection score (0 = off)")
    g.add_argument("--n-samples", type=int, default=64)
    g.add_argument("--random-state", type=int, default=0)
    g = r.add_argument_group("regression tasks only (defaults: RegressionSettings in pnm_al/regression.py)")
    g.add_argument("--n-uncertainty", type=int, help="places per batch for the largest uncertainty")
    g.add_argument("--n-region", type=int, help="places per batch at least in the task's quota box")
    g.add_argument("--penalty-decades", type=float, help="distance over which points of a batch repel each other")
    g.add_argument("--grid-step", type=float, help="spacing of the candidate points in decades")
    g.add_argument("--deadline", type=datetime.fromisoformat, metavar="YYYY-MM-DDTHH:MM",
                   help="start no round that may end after this time (continue later with another deadline)")
    g = r.add_argument_group("stopping")
    g.add_argument("--max-rounds", type=int, default=15)
    g.add_argument("--max-points", type=int, default=10**9)
    g.add_argument("--map-change-tol", type=float, default=0.005)
    g.add_argument("--patience", type=int, default=2)
    g = r.add_argument_group("data and pool")
    g.add_argument("--pool", default="grid", help="grid | csv (the task CSV's points: replay check)")
    g.add_argument("--n-grid", type=int, default=None, help="grid points per dimension (default: task)")
    g.add_argument("--max-candidates", type=int, default=20000)
    g.add_argument("--init-points", type=int, default=None, help="initial split of N CSV points (default: all)")
    g.add_argument("--init-seeds", type=int, nargs="+", default=None, help="seeds imported for initial points")
    g.add_argument("--split-seed", type=int, default=0)
    g.add_argument("--exclude", action="append", default=[], metavar="BOX",
                   help='region never sampled, e.g. "Pe=100:500,DaII=0.01:10" (inclusive; repeat for more boxes)')
    g = r.add_argument_group("simulation and labels")
    g.add_argument("--labeler", default="placeholder", help="placeholder | csv | file.py:function | module:function")
    g.add_argument("--simulator", default="karst", help="karst | lookup (no simulation, replay check side A)")
    g.add_argument("--karst-cmd", default=None, help="karst command (default: the task's karst/bin/karst)")
    g.add_argument("--workers", type=int, default=None, help="parallel simulations (default: SLURM_CPUS_PER_TASK)")
    g.add_argument("--run-timeout", type=float, default=None, help="seconds before one simulation is killed")
    g.add_argument("--executor", default="local", choices=["local", "slurm"],
                   help="local: run simulations inside this job; slurm: one sbatch job array per round, "
                        "then exit with code 4 (slurm/al_controller.sbatch resumes after the array)")
    g.add_argument("--sim-template", type=Path, default=Path("slurm/karst_sim.sbatch"),
                   help="sbatch script of one simulation (array task); gets the run-dir list as $1")
    g.add_argument("--sim-max-parallel", type=int, default=None, help="at most N simulations at once (--array=...%%N)")
    g.add_argument("--sim-sbatch-args", default="", help='extra sbatch options for the simulations, e.g. "-p msismall"')
    g = r.add_argument_group("walltime")
    g.add_argument("--time-left", type=float, default=None, help="seconds left in the job (default: ask squeue)")
    g.add_argument("--round-time-guess", type=float, default=3600.0, help="seconds per round before one was measured")

    s = sub.add_parser("status")
    s.add_argument("workdir", type=Path)
    pr = sub.add_parser("predict")
    pr.add_argument("workdir", type=Path)
    pr.add_argument("-o", "--output", default="regime_map.csv")
    rl = sub.add_parser("relabel")
    rl.add_argument("workdir", type=Path)
    rl.add_argument("--labeler", required=True)
    ev = sub.add_parser("evaluate")
    ev.add_argument("workdir", type=Path)
    rt = sub.add_parser("retry")
    rt.add_argument("workdir", type=Path)
    c = sub.add_parser("compare")
    c.add_argument("workdir_a", type=Path)
    c.add_argument("workdir_b", type=Path)
    p.add_argument("-v", "--verbose", action="store_true")
    argv = _join_option_values(sys.argv[1:] if argv is None else argv)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if a.command == "run":
        slurm = None
        if a.executor == "slurm":
            if not a.sim_template.exists():
                raise SystemExit(f"--sim-template {a.sim_template} not found")
            slurm = SlurmConfig(a.sim_template.resolve(), a.sim_max_parallel, tuple(shlex.split(a.sim_sbatch_args)))
        task, given = get_task(a.task), _given_options(r, argv)
        _check_options(a, given, isinstance(task, RegressionTask))
        runtime = dict(karst_cmd=a.karst_cmd, workers=a.workers, run_timeout=a.run_timeout, slurm=slurm)
        if isinstance(task, RegressionTask):
            settings = RegressionSettings(task=a.task, **{k: getattr(a, k) for k in REGRESSION_OPTIONS if k in given})
            limits = Limits(a.deadline, a.max_rounds if "max_rounds" in given else None)
            learner = RegressionLearner(task, settings, a.workdir, limits=limits, **runtime)
        else:
            learner = ActiveLearner(task, _settings_from_args(a), a.workdir, **runtime)
        result = learner.run(time_left=TimeLeft(a.time_left), round_time_guess=a.round_time_guess)
        print(f"[{result.status}] {result.message}\n{learner.summary()}")
        return {"checkpoint": EXIT_CHECKPOINT, "waiting": EXIT_WAITING}.get(result.status, EXIT_FINISHED)
    if a.command == "status":
        print(_learner_for(a.workdir).summary())
    elif a.command == "predict":
        _learner_for(a.workdir).predict_map().to_csv(a.output, index=False)
        print(f"wrote {a.output}")
    elif a.command == "relabel":
        print(_learner_for(a.workdir).relabel(a.labeler))
        print("labels changed: run `run_al.py evaluate` to recompute curve.csv")
    elif a.command == "retry":
        n = retry_failed(_learner_for(a.workdir))
        print(f"{n} failed simulations set back to pending")
    elif a.command == "evaluate":
        learner = _learner_for(a.workdir)
        if isinstance(learner, RegressionLearner):
            print("regression experiment: see history.csv and positions.csv in the workdir")
            return 1
        if not learner.s.evaluate:
            print("this experiment was run with evaluate = False")
            return 1
        curve = learner.update_curve(recompute=True)
        cols = ["round", "n_points", "n_simulations", "accuracy", "balanced_accuracy", "macro_f1",
                "unlabeled_balanced_accuracy", "unlabeled_n_eval"]
        print(curve[[c for c in cols if c in curve.columns]].to_string(index=False))
        print(f"wrote {a.workdir / 'curve.csv'}")
    elif a.command == "compare":
        result = compare_workdirs(a.workdir_a, a.workdir_b)
        print(result.report())
        return 0 if result.identical else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
