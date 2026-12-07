#!/usr/bin/env python3
"""Acquisition-score maps of a benchmark, round by round, read from the saved round diagnostics.

Nothing is refitted: every AL round saves rounds/round_NNN/candidates.csv with the mean prediction
(p_<class>) and the acquisition score of every candidate. "round k" here is the surrogate fitted on
the labels of rounds <= k (the same numbering as plot_regime_maps.py); its scores are the ones that
chose the points of round k + 1, i.e. they are in rounds/round_{k+1}/candidates.csv.

Quantities (--show):
  bald     BALD = H[mean p] - mean_s H[p_s] (disagreement between posterior samples / ensemble
           members). Only for runs that used BALD (it is their saved score); other runs show n/a.
  entropy  predictive entropy H[mean p], computed from the saved p_<class> columns (any run).
  within   mean_s H[p_s] = entropy - BALD: the uncertainty inside each sample / member
           (for RF: the trees of one forest disagreeing). BALD runs only.
  score    the run's acquisition score (bald, entropy, margin or random), without exploration.
  distance distance (unit space) to the nearest labeled point (runs saved since --explore-weight exists).
  selection what was actually ranked: score/max + w * distance/max with --explore-weight w, else = score.

Figure: one row per round x (one column per configuration + 'actual'). Markers:
  white dot (cell corner)  labeled by round k (training data of this surrogate)
  red square               selected by this map (labeled in round k + 1)
  dashed outline           the cells of --highlight class (default: the rarest class in the ground truth)
Configurations for which the quantity cannot be derived (e.g. --show bald on an entropy run) are left out.

  python plot_score_maps.py --bench runs/bench --split-seed 3 --rounds 0 2 4 6
  python plot_score_maps.py --bench runs/bench --split-seed 3 --surrogates dirichlet_gp tabicl --acquisitions bald
  python plot_score_maps.py --bench runs/bench --split-seed 3 --show within --surrogates random_forest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from plot_regime_maps import CLASS_COLORS, select_configs  # noqa: E402
from pnm_al.evaluation import load_truth  # noqa: E402
from tasks import get_task  # noqa: E402

QUANTITIES = ("bald", "entropy", "within", "score", "distance", "selection")


def entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0)
    return -(p * np.log(p)).sum(axis=1)


def load_round(workdir: Path, k: int, classes: list[str], show: str) -> tuple[pd.DataFrame, np.ndarray | None, str]:
    """Candidates of the surrogate fitted after round k, and the requested values (None = not derivable)."""
    path = workdir / "rounds" / f"round_{k + 1:03d}" / "candidates.csv"
    if not path.exists():
        raise FileNotFoundError(path)
    table = pd.read_csv(path)
    acquisition = json.loads((workdir / "settings.json").read_text())["acquisition"]
    ent = entropy(table[[f"p_{c}" for c in classes]].to_numpy(float))
    score = table["score"].to_numpy(float)
    if show == "score":
        return table, score, acquisition
    if show in ("distance", "selection"):
        column = "distance" if show == "distance" else "selection_score"
        if column not in table:
            return table, None, f"{show} (n/a: not saved in this run)"
        return table, table[column].to_numpy(float), show
    if show == "entropy":
        return table, ent, "entropy"
    if acquisition != "bald":
        return table, None, f"{show} (n/a: run used {acquisition})"
    if show == "bald":
        return table, score, "bald"
    return table, np.maximum(ent - score, 0.0), "within"


def labeled_ids(workdir: Path, k: int) -> set[str]:
    runs = pd.read_csv(workdir / "runs.csv")
    keep = (runs["status"] == "labeled") & (runs["round"].astype(int) <= k)
    return set(runs.loc[keep, "point_id"])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=Path("runs/bench"), help="benchmark.py --out folder")
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--rounds", type=int, nargs="+", default=list(range(0, 6)),
                   help="k = surrogate fitted after k rounds (0 = initial points only)")
    p.add_argument("--show", choices=QUANTITIES, default="bald")
    p.add_argument("--configs", nargs="+", default=None, help="configuration folders (shell-style patterns allowed)")
    p.add_argument("--surrogates", nargs="+", default=None, help="e.g. dirichlet_gp tabicl tabicl-single")
    p.add_argument("--acquisitions", nargs="+", default=None)
    p.add_argument("--batch-strategies", nargs="+", default=None)
    p.add_argument("--row-param", default="DaII")
    p.add_argument("--col-param", default="Pe")
    p.add_argument("--highlight", default=None, help="class whose true cells are outlined (default: rarest class)")
    p.add_argument("--scale", choices=("shared", "panel"), default="shared",
                   help="colour scale shared by all panels (comparable) or per panel")
    p.add_argument("--no-values", action="store_true", help="do not print the value in every cell")
    p.add_argument("-o", "--output", type=Path, default=None,
                   help="PNG path (default: <bench>/score_maps_<show>_split<seed>.png)")
    a = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap, Normalize
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle

    configs = select_configs(a.bench, a.configs, a.surrogates, a.acquisitions, a.batch_strategies)
    if not configs:
        raise SystemExit(f"no configuration in {a.bench} matches the selection")
    workdirs = [a.bench / c / f"split_{a.split_seed:03d}" for c in configs]
    missing = [str(w) for w in workdirs if not (w / "settings.json").exists()]
    if missing:
        raise SystemExit(f"no run in {missing}; run benchmark.py with this split seed first")

    task = get_task(json.loads((workdirs[0] / "settings.json").read_text())["task"])
    classes = list(task.classes)
    truth = load_truth(task)
    rows = np.unique(truth.params[a.row_param].to_numpy(float))
    cols = np.unique(truth.params[a.col_param].to_numpy(float))

    def cell(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return (np.searchsorted(rows, df[a.row_param].to_numpy(float)),
                np.searchsorted(cols, df[a.col_param].to_numpy(float)))

    t_r, t_c = cell(truth.params)
    actual = np.full((len(rows), len(cols)), np.nan)
    actual[t_r, t_c] = truth.labels
    counts = np.bincount(truth.labels, minlength=len(classes))
    hl = classes.index(a.highlight) if a.highlight else int(np.argmin(np.where(counts > 0, counts, 10**9)))
    hl_cells = list(zip(t_r[truth.labels == hl], t_c[truth.labels == hl]))
    pid_cell = {pid: (r, c) for pid, r, c in zip(truth.point_ids, t_r, t_c)}

    # load everything first so the colour scale can be shared
    panels: dict[tuple[int, int], dict] = {}
    for j, w in enumerate(workdirs):
        for i, k in enumerate(a.rounds):
            try:
                table, values, name = load_round(w, k, classes, a.show)
            except FileNotFoundError:
                panels[i, j] = {"missing": True}
                continue
            r, c = cell(table)
            grid = np.full((len(rows), len(cols)), np.nan)
            if values is not None:
                grid[r, c] = values
            train = {pid_cell[pid] for pid in labeled_ids(w, k) if pid in pid_cell}
            sel = table["selected"].astype(str).str.lower().eq("true").to_numpy()
            unl = np.array([(rr, cc) not in train for rr, cc in zip(r, c)])
            stats = (float(np.max(values[unl])), float(np.median(values[unl]))) if values is not None and unl.any() else None
            panels[i, j] = {"grid": grid, "train": train, "selected": list(zip(r[sel], c[sel])), "name": name,
                            "stats": stats, "na": values is None}
    # drop configurations where the quantity is never available (e.g. --show bald on an entropy run)
    keep = [j for j in range(len(workdirs))
            if any(not panels[i, j].get("missing") and not panels[i, j]["na"] for i in range(len(a.rounds)))]
    dropped = [configs[j] for j in range(len(workdirs)) if j not in keep]
    if dropped:
        print(f"left out (no {a.show} available): {dropped}")
    if not keep:
        raise SystemExit(f"--show {a.show} is not available for any selected configuration")
    panels = {(i, n): panels[i, j] for n, j in enumerate(keep) for i in range(len(a.rounds))}
    configs = [configs[j] for j in keep]
    workdirs = [workdirs[j] for j in keep]
    finite = [np.nanmax(v["grid"]) for v in panels.values() if not v.get("missing") and not v["na"]]
    vmax_shared = max(max(finite), 1e-9) if finite else 1.0

    cmap = plt.get_cmap("viridis")
    hl_color = "#ff4fd8"
    n_rows, n_cols = len(a.rounds), len(workdirs) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols + 0.8, 2.4 * n_rows + 1.0), squeeze=False)
    cls_cmap = ListedColormap([CLASS_COLORS.get(c, "#999999") for c in classes])
    cls_norm = BoundaryNorm(np.arange(len(classes) + 1) - 0.5, len(classes))
    for i, k in enumerate(a.rounds):
        for j in range(n_cols):
            ax = axes[i][j]
            if j == len(workdirs):
                ax.imshow(actual, origin="lower", cmap=cls_cmap, norm=cls_norm, aspect="auto", interpolation="nearest")
                ax.set_title("actual" + ("\n\n" if i == 0 else "\n"), fontsize=7)
            else:
                v = panels[i, j]
                head = (configs[j].replace("__", " + ", 1).replace("__", " (") + ")\n") if i == 0 else ""
                if v.get("missing") or v["na"]:
                    text = f"no round {k + 1} saved" if v.get("missing") else v["name"]
                    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=7, transform=ax.transAxes, wrap=True)
                    ax.set_title(head, fontsize=7)
                    ax.set_xticks([]), ax.set_yticks([])
                    continue
                vmax = vmax_shared if a.scale == "shared" else max(np.nanmax(v["grid"]), 1e-9)
                norm = Normalize(0, vmax)
                ax.imshow(v["grid"], origin="lower", cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
                if not a.no_values:
                    for (rr, cc), val in np.ndenumerate(v["grid"]):
                        if np.isfinite(val):
                            ax.text(cc, rr, f"{val:.2f}".lstrip("0") if val < 1 else f"{val:.1f}", ha="center",
                                    va="center", fontsize=4.5,
                                    color="black" if norm(val) > 0.6 else "white")
                if v["train"]:                         # corner dot, so the value stays readable
                    tr_r, tr_c = zip(*v["train"])
                    ax.scatter(np.array(tr_c) - 0.3, np.array(tr_r) + 0.28, s=7, c="white", edgecolors="black",
                               linewidths=0.4, zorder=3)
                for rr, cc in v["selected"]:
                    ax.add_patch(Rectangle((cc - 0.46, rr - 0.46), 0.92, 0.92, fill=False, edgecolor="red",
                                           linewidth=1.6, zorder=4))
                mx, md = v["stats"] if v["stats"] else (np.nan, np.nan)
                ax.set_title(f"{head}{v['name']}  max {mx:.2f}  median {md:.3f}", fontsize=7)
            for rr, cc in hl_cells:
                ax.add_patch(Rectangle((cc - 0.5, rr - 0.5), 1, 1, fill=False, edgecolor=hl_color,
                                       linewidth=1.2, linestyle="--", zorder=2))
            ax.set_xticks(np.arange(len(cols)))
            ax.set_yticks(np.arange(len(rows)))
            ax.tick_params(length=2, labelsize=6)
            ax.set_xticklabels([f"{x:g}" for x in cols] if i == n_rows - 1 else [], rotation=90)
            ax.set_yticklabels([f"{y:g}" for y in rows] if j == 0 else [])
            if i == n_rows - 1:
                ax.set_xlabel(a.col_param, fontsize=7)
            if j == 0:
                ax.set_ylabel(f"round {k}\n{a.row_param}", fontsize=7)

    handles = [Line2D([], [], marker="o", color="black", markerfacecolor="white", linestyle="", markersize=4,
                      label="labeled (training data)"),
               Patch(facecolor="none", edgecolor="red", linewidth=1.6, label="selected by this map"),
               Patch(facecolor="none", edgecolor=hl_color, linestyle="--", label=f"true {classes[hl]}")]
    handles += [Patch(color=CLASS_COLORS.get(c, "#999999"), label=c) for c in classes]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7, frameon=False)
    fig.suptitle(f"split seed {a.split_seed}: {a.show} per ({a.row_param}, {a.col_param}) cell; round k = surrogate "
                 f"fitted after k rounds (max / median over unlabeled points)", fontsize=9)
    shared = a.scale == "shared" and finite
    fig.tight_layout(rect=(0, 0.04, 0.93 if shared else 1, 0.97))
    if shared:                                       # colour bar in its own axes right of the 'actual' column
        cax = fig.add_axes((0.945, 0.25, 0.012, 0.5))
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax_shared), cmap=cmap), cax=cax, label=a.show)
    output = a.output or a.bench / f"score_maps_{a.show}_split{a.split_seed:03d}.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
