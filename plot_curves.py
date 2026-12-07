#!/usr/bin/env python3
"""Learning curves of a benchmark for a chosen subset of configurations / variants.

benchmark.py --plot-only always draws every configuration; this script draws only the ones you
select, with the same panels as bench_curves.png (mean +- std over split seeds). Each configuration
keeps the same colour in every plot of the same benchmark, so figures with different subsets can be
compared side by side.

  python plot_curves.py --bench runs/bench --surrogates tabicl tabicl-single tabicl-ss16
  python plot_curves.py --bench runs/bench --surrogates dirichlet_gp random_forest --acquisitions bald entropy
  python plot_curves.py --bench runs/bench --configs "tabicl*" "dirichlet_gp__bald__*" --metrics balanced_accuracy model_f1_compact

Names are the folder names: <surrogate>[-<variant>]__<acquisition>__<batch>.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from benchmark import DEFAULT_METRICS, aggregate, plot  # noqa: E402
from plot_regime_maps import select_configs  # noqa: E402


def label(folder: str) -> str:
    """Folder name -> the configuration label used by benchmark.aggregate()."""
    surrogate, acquisition, batch = folder.split("__", 2)
    return f"{surrogate} + {acquisition} ({batch})"


def stable_colors(bench: Path) -> dict[str, str]:
    """One colour per configuration of the whole benchmark (same colour whatever subset is drawn)."""
    import matplotlib.pyplot as plt

    folders = sorted(d.name for d in bench.glob("*__*__*") if d.is_dir())
    palette = list(plt.get_cmap("tab10").colors) + list(plt.get_cmap("Dark2").colors)
    return {label(f): palette[i % len(palette)] for i, f in enumerate(folders)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=Path("runs/bench"), help="benchmark.py --out folder")
    p.add_argument("--configs", nargs="+", default=None, help="configuration folders (shell-style patterns allowed)")
    p.add_argument("--surrogates", nargs="+", default=None, help="e.g. dirichlet_gp tabicl tabicl-single")
    p.add_argument("--acquisitions", nargs="+", default=None, help="e.g. bald entropy random")
    p.add_argument("--batch-strategies", nargs="+", default=None)
    p.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS,
                   help="curve.csv columns to plot, e.g. balanced_accuracy model_balanced_accuracy model_f1_compact")
    p.add_argument("--no-std", action="store_true", help="do not draw the +-std bands")
    p.add_argument("--ymin", type=float, default=None,
                   help="lower y limit of every panel (default: zoom to the curves; 0 = full 0..1 axis)")
    p.add_argument("-o", "--output", type=Path, default=None, help="PNG path (default: <bench>/curves_<selection>.png)")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    configs = select_configs(a.bench, a.configs, a.surrogates, a.acquisitions, a.batch_strategies)
    if not configs:
        available = sorted(d.name for d in a.bench.glob("*__*__*") if d.is_dir())
        raise SystemExit(f"no configuration in {a.bench} matches the selection; available: {available}")
    _, summary = aggregate(a.bench, configs)
    metrics = [m for m in a.metrics if f"{m}_mean" in summary.columns]
    unknown = [m for m in a.metrics if m not in metrics]
    if unknown:
        print(f"not in curve.csv (skipped): {unknown}")
    if not metrics:
        raise SystemExit("none of --metrics is in curve.csv")
    if a.output is None:
        tag = "_".join(a.surrogates or []) + ("__" + "_".join(a.acquisitions) if a.acquisitions else "")
        a.output = a.bench / f"curves_{tag or 'selected'}.png"
    plot(summary, metrics, a.output, colors=stable_colors(a.bench), show_std=not a.no_std, ymin=a.ymin)

    last = summary.sort_values("round").groupby("config").tail(1)
    cols = ["config", "n_points_mean"] + [f"{m}_mean" for m in metrics]
    print(last[cols].to_string(index=False))
    print(f"wrote {a.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
