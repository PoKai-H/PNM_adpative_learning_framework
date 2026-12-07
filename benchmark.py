#!/usr/bin/env python3
"""Benchmark AL strategies on the task CSV only (no simulation) and draw learning curves.

Every (surrogate, acquisition, split seed) is an independent pool-based AL run: the pool is the
CSV's points, labels are looked up in the CSV, and after every round the surrogate is scored
against the CSV ground truth (curve.csv). Runs are aggregated over split seeds (mean +- std).

  python benchmark.py --out runs/bench --surrogates dirichlet_gp random_forest \\
                      --acquisitions bald random --split-seeds 0 1 2 3 4 5 6 7 8 9 --jobs 4

  python benchmark.py --out runs/bench --plot-only      # re-aggregate / re-plot existing runs

  # a surrogate variant next to the default one: folders / curves are named tabicl-ss16__...
  python benchmark.py --out runs/bench --surrogates tabicl --variant ss16 \
                      --surrogate-params '{"tabicl": {"same_seed": true, "stratified": true, "n_members": 16}}'

The 'random' acquisition always uses batch strategy top_k (uniform random picks); the others
use --batch-strategy (default top_k = pure uncertainty, no diversity). Finished runs are
skipped, so an interrupted benchmark can simply be started again with the same arguments.

Without --max-rounds every run goes on until the pool is exhausted (all non-excluded CSV points
labeled); --max-points stops earlier. A failing run is reported and the others continue (exit
code 1 at the end). With tabicl the checkpoint is downloaded once in the main process before any
worker starts (without sending a stored Hugging Face token: the repo is public).

Output in --out:
  <surrogate>[-<variant>]__<acquisition>__<batch>/split_XXX/   one AL workdir per run (curve.csv inside)
  bench_curves.csv    every curve row of every run, with its configuration
  bench_summary.csv   mean / std over split seeds per configuration and round
  bench_curves.png    learning curves (one panel per metric)
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import multiprocessing
import os
import signal
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pnm_al.evaluation import load_truth  # noqa: E402
from pnm_al.loop import ActiveLearner, Settings  # noqa: E402
from pnm_al.space import in_boxes, parse_box  # noqa: E402
from tasks import TASKS, get_task  # noqa: E402

# metrics missing from a benchmark (e.g. excluded_* without --exclude) are skipped when plotting.
# Panels are laid out row by row: balanced accuracy, accuracy, macro F1; columns = all / unlabeled / excluded.
DEFAULT_METRICS = ["balanced_accuracy", "unlabeled_balanced_accuracy", "excluded_balanced_accuracy",
                   "accuracy", "unlabeled_accuracy", "excluded_accuracy", "macro_f1"]


def run_dir(out: Path, surrogate: str, acquisition: str, batch: str, split_seed: int, variant: str = "") -> Path:
    name = f"{surrogate}-{variant}" if variant else surrogate
    return out / f"{name}__{acquisition}__{batch}" / f"split_{split_seed:03d}"


def run_one(job: dict) -> tuple[bool, str]:
    """One AL run (executed in a worker process): (ok, message). Errors are returned, not raised,
    so one failing run neither stops the others nor has to pickle an arbitrary exception."""
    logging.basicConfig(level=logging.WARNING)
    try:
        settings = Settings(**job["settings"])
        learner = ActiveLearner(get_task(settings.task), settings, Path(job["workdir"]), workers=1)
        result = learner.run()
        return True, f"{job['workdir']}: {result.status} ({result.message})"
    except Exception as err:  # noqa: BLE001 - reported per run, the benchmark goes on
        tb = traceback.format_exc(limit=-3).rstrip()
        return False, f"{job['workdir']}: FAILED {type(err).__name__}: {err}\n{tb}"


def _ignore_sigint() -> None:
    """Workers ignore Ctrl+C; the main process stops them (no traceback from every worker)."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def rounds_to_exhaust(a: argparse.Namespace) -> int:
    """Rounds after which every non-excluded CSV point is labeled (the default --max-rounds)."""
    truth = load_truth(get_task(a.task))
    excluded = in_boxes(truth.params, [parse_box(t) for t in a.exclude])
    n_pool = int(len(truth.point_ids) - excluded.sum())
    return max(1, math.ceil(max(n_pool - a.init_points, 0) / a.batch_size))


def prefetch_tabicl() -> None:
    """Download the TabICL checkpoint once here, so the workers only read the cache."""
    # The checkpoint repo is public: do not send a stored (possibly expired) token, which gives a 401.
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from pnm_al import prefetch_tabicl as prefetch
    try:
        code = prefetch.main()
    except Exception as err:  # noqa: BLE001
        code, msg = 1, f"{type(err).__name__}: {err}"
    else:
        msg = "see the message above"
    if code != 0:
        raise SystemExit(f"could not load the TabICL checkpoint ({msg}).\n"
                         "Check the internet connection, or run 'env/bin/hf auth login' / 'env/bin/hf auth logout' "
                         "if a stored Hugging Face token is the problem, then start the benchmark again.")
    os.environ["HF_HUB_OFFLINE"] = "1"                 # workers (spawned) only use the cache now


def run_jobs(jobs: list[dict], n_jobs: int) -> list[str]:
    """Run all jobs, printing each result as soon as it is done; returns the failure messages."""
    failed = []

    def report(i: int, ok: bool, msg: str) -> None:
        print(f"[{i}/{len(jobs)}] {msg}", flush=True)
        if not ok:
            failed.append(msg)

    if n_jobs <= 1:
        for i, job in enumerate(jobs, 1):
            report(i, *run_one(job))
        return failed
    # spawn: fresh interpreters on every OS (safe with torch, and they see the env set above)
    pool = ProcessPoolExecutor(max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn"),
                               initializer=_ignore_sigint)
    try:
        futures = [pool.submit(run_one, job) for job in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                report(i, *fut.result())
            except Exception as err:  # noqa: BLE001 - e.g. a worker killed by the OS
                report(i, False, f"worker error {type(err).__name__}: {err}")
    except KeyboardInterrupt:
        print("\ninterrupted: stopping the workers (finished runs are kept; rerun the same command to resume)",
              flush=True)
        for proc in list(getattr(pool, "_processes", {}).values()):
            proc.terminate()
        pool.shutdown(wait=False, cancel_futures=True)
        raise SystemExit(130)
    pool.shutdown()
    return failed


def make_jobs(a: argparse.Namespace) -> list[dict]:
    task = get_task(a.task)
    seeds = a.seeds
    if seeds is None:                                   # default: the first 3 seeds present in the CSV
        table, _, _ = task.load_data()
        seeds = sorted({int(s) for s in table[task.seed_column]})[:3]
    params = json.loads(a.surrogate_params) if a.surrogate_params else {}
    jobs = []
    for surrogate in a.surrogates:
        for acquisition in a.acquisitions:
            batch = "top_k" if acquisition == "random" else a.batch_strategy
            for split_seed in a.split_seeds:
                settings = dict(task=a.task, surrogate=surrogate, surrogate_params=params.get(surrogate, {}),
                                acquisition=acquisition, batch_strategy=batch, batch_size=a.batch_size,
                                penalty_radius=a.penalty_radius,
                                explore_weight=0.0 if acquisition == "random" else a.explore_weight,
                                seeds=seeds, init_seeds=a.init_seeds if a.init_seeds is not None else seeds,
                                init_points=a.init_points, split_seed=split_seed, max_rounds=a.max_rounds,
                                max_points=a.max_points, map_change_tol=0.0, n_samples=a.n_samples,
                                random_state=a.random_state, pool="csv", simulator="lookup", labeler="csv",
                                evaluate=True, exclude=[parse_box(t) for t in a.exclude])
                jobs.append({"settings": settings,
                             "workdir": str(run_dir(a.out, surrogate, acquisition, batch, split_seed, a.variant))})
    return jobs


def aggregate(out: Path, configs: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All curves under out (or only the given configuration folders) and their mean / std per round."""
    frames = []
    for curve_path in sorted(out.glob("*__*__*/split_*/curve.csv")):
        if configs is not None and curve_path.parent.parent.name not in configs:
            continue
        settings = json.loads((curve_path.parent / "settings.json").read_text())
        curve = pd.read_csv(curve_path)
        curve.insert(0, "split_seed", settings["split_seed"])
        curve.insert(0, "batch_strategy", settings["batch_strategy"])
        curve.insert(0, "acquisition", settings["acquisition"])
        curve.insert(0, "surrogate", curve_path.parent.parent.name.split("__")[0])   # incl. -<variant>
        frames.append(curve)
    if not frames:
        raise FileNotFoundError(f"no curve.csv found under {out}")
    curves = pd.concat(frames, ignore_index=True)
    curves["config"] = curves["surrogate"] + " + " + curves["acquisition"] + " (" + curves["batch_strategy"] + ")"
    metrics = [c for c in curves.columns if c not in ("surrogate", "acquisition", "batch_strategy", "split_seed",
                                                      "config", "round")]
    grouped = curves.groupby(["config", "round"])[metrics]
    summary = grouped.mean().add_suffix("_mean").join(grouped.std().add_suffix("_std"))
    summary["n_runs"] = curves.groupby(["config", "round"]).size()
    return curves, summary.reset_index()


def plot(summary: pd.DataFrame, metrics: list[str], path: Path, colors: dict[str, str] | None = None,
         show_std: bool = True, title: str | None = None, ymin: float | None = None) -> None:
    """One panel per metric, one curve per configuration.

    ymin = None zooms each panel's y axis to its curves: from just below the lowest mean (usually
    the initial round) to 1, so differences between configurations are easier to see. The std bands
    are clipped to the axis. ymin = 0 gives the full 0..1 axis, any other value a fixed lower limit.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics = [m for m in metrics if f"{m}_mean" in summary.columns]
    # one column per scope (all / unlabeled / excluded): 3 with --exclude, else 2
    n_cols = min(len(metrics), 3 if any(m.startswith("excluded_") for m in metrics) else 2)
    n_rows = -(-len(metrics) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 3.6 * n_rows), squeeze=False)
    flat = axes.ravel()
    for ax in flat[len(metrics):]:
        ax.set_visible(False)
    for ax, metric in zip(flat, metrics):
        lowest = float(np.nanmin(summary[f"{metric}_mean"]))
        for config, g in summary.groupby("config"):
            g = g.sort_values("round")
            x, y, s = g["n_points_mean"], g[f"{metric}_mean"], g[f"{metric}_std"].fillna(0)
            color = (colors or {}).get(config)
            line, = ax.plot(x, y, marker="o", markersize=3, label=config, color=color)
            if show_std:
                ax.fill_between(x, np.clip(y - s, 0, 1), np.clip(y + s, 0, 1), alpha=0.15, color=line.get_color())
        ax.set_xlabel("labeled points")
        ax.set_title(metric, fontsize=10)
        low = ymin if ymin is not None else max(0.0, np.floor((lowest - 0.03) / 0.05) * 0.05)
        ax.set_ylim(low, 1.0 + 0.02 * (1.0 - low))
        ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=8, loc="best")
    n_runs = int(summary["n_runs"].max())
    fig.suptitle(title or (f"mean ± std over {n_runs} split seeds" if show_std else f"mean over {n_runs} split seeds"))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="pd", choices=sorted(TASKS))
    p.add_argument("--out", type=Path, default=Path("runs/bench"))
    p.add_argument("--surrogates", nargs="+", default=["dirichlet_gp", "random_forest"])
    p.add_argument("--surrogate-params", default="", help='JSON per surrogate, e.g. \'{"random_forest": {"n_members": 8}}\'')
    p.add_argument("--variant", default="",
                   help="name of a surrogate variant (e.g. with other --surrogate-params): runs go to "
                        "<surrogate>-<variant>__... and show up as their own curves")
    p.add_argument("--acquisitions", nargs="+", default=["bald", "random"])
    p.add_argument("--batch-strategy", default="top_k", help="for non-random acquisitions: top_k | diverse")
    p.add_argument("--split-seeds", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init-points", type=int, default=8)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="CSV seeds used per point (default: first 3)")
    p.add_argument("--init-seeds", type=int, nargs="+", default=None, help="seeds imported for initial points")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--explore-weight", type=float, default=0.0,
                   help="selection score = score/max + w * distance/max (distance to the nearest labeled point); "
                        "0 = off. Not applied to 'random'. Use with --variant")
    p.add_argument("--penalty-radius", type=float, default=0.05,
                   help="distance penalty radius of --batch-strategy diverse (unit space; grid step here ~0.15)")
    p.add_argument("--max-rounds", type=int, default=None,
                   help="AL rounds per run (default: until every non-excluded CSV point is labeled)")
    p.add_argument("--max-points", type=int, default=10**9, help="stop once this many points are labeled")
    p.add_argument("--exclude", action="append", default=[], metavar="BOX",
                   help='region never sampled but evaluated (excluded_* metrics), e.g. "Pe=100:500,DaII=0.01:10"')
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--random-state", type=int, default=0)
    p.add_argument("--jobs", type=int, default=1, help="AL runs in parallel")
    p.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS, help="metrics to plot")
    p.add_argument("--ymin", type=float, default=None,
                   help="lower y limit of every panel (default: zoom to the curves; 0 = full 0..1 axis)")
    p.add_argument("--plot-only", action="store_true", help="only aggregate and plot existing runs")
    a = p.parse_args(argv)
    if "__" in a.variant or "/" in a.variant:
        p.error("--variant must not contain '__' or '/'")
    a.out.mkdir(parents=True, exist_ok=True)

    failed = []
    if not a.plot_only:
        if a.max_rounds is None:
            a.max_rounds = rounds_to_exhaust(a)
        jobs = make_jobs(a)
        if "tabicl" in a.surrogates:
            prefetch_tabicl()
        print(f"{len(jobs)} AL runs -> {a.out} (max_rounds = {a.max_rounds})", flush=True)
        failed = run_jobs(jobs, a.jobs)

    try:
        curves, summary = aggregate(a.out)
    except FileNotFoundError:
        if not failed:
            raise
        print(f"\nall {len(failed)} runs FAILED, nothing to aggregate")
        return 1
    curves.to_csv(a.out / "bench_curves.csv", index=False)
    summary.to_csv(a.out / "bench_summary.csv", index=False)
    try:
        plot(summary, a.metrics, a.out / "bench_curves.png", ymin=a.ymin)
        print(f"wrote {a.out / 'bench_curves.png'}")
    except ImportError:
        print("matplotlib is not installed: skipped the plot")
    last = summary.sort_values("round").groupby("config").tail(1)
    cols = ["config", "round", "n_points_mean"] + [f"{m}_mean" for m in a.metrics if f"{m}_mean" in summary]
    print(last[cols].to_string(index=False))
    print(f"wrote {a.out / 'bench_curves.csv'} and {a.out / 'bench_summary.csv'}")
    if failed:
        print(f"\n{len(failed)} of {len(jobs)} runs FAILED (the summary above leaves them out):")
        for msg in failed:
            print("  " + msg.splitlines()[0])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
