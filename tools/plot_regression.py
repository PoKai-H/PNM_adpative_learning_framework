#!/usr/bin/env python3
"""Figures of a regression AL experiment, from its workdir.

    python tools/plot_regression.py runs/volume          # writes runs/volume/figures/{maps,cuts,history}.png

maps     fitted dV, size of its gradient, uncertainty; with the existing and the new points
cuts     dV along Pe at fixed DaII, one dot per simulation (seed)
history  prediction error per round, and where the steepest rise and the peak of dV are
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_al import _learner_for  # noqa: E402

BLUES = LinearSegmentedColormap.from_list("blues", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#52514e", "#898781"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c3c2b7",
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK, "legend.frameon": False,
                     "axes.titlelocation": "left", "axes.titleweight": "bold", "axes.titlesize": 11})


def measured(learner) -> pd.DataFrame:
    runs = learner.store.by_status("labeled")
    return runs.astype({"Pe": float, "DaII": float, "round": int, learner.target: float})


def maps(learner, model, out: Path) -> None:
    pe, daii = np.logspace(-2, np.log10(500), 160), np.logspace(-5, 1, 200)
    P, D = np.meshgrid(pe, daii)
    grid = pd.DataFrame({"Pe": P.ravel(), "DaII": D.ravel()})
    band = learner.task.in_band(grid)
    table = learner.predict_map(grid[band].reset_index(drop=True), model)
    points = measured(learner).drop_duplicates("point_id")
    old, new = points[points["round"] == 0], points[points["round"] > 0]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4), constrained_layout=True)
    panels = [("mean", "Dissolved volume ΔV (fitted)", "ΔV"), ("gradient", "Where ΔV changes fastest", "|gradient| per decade"),
              ("sd", "Uncertainty of the fit", "standard deviation of ΔV")]
    for ax, (column, title, label) in zip(axes, panels):
        z = np.full(len(grid), np.nan)
        z[band] = table[column]
        image = ax.pcolormesh(P, D, z.reshape(P.shape), cmap=BLUES, shading="auto", rasterized=True)
        bar = fig.colorbar(image, ax=ax, shrink=0.85)
        bar.set_label(label)
        bar.outline.set_visible(False)
        ax.scatter(old["Pe"], old["DaII"], s=26, c="white", edgecolors=INK, linewidths=1, label="existing points")
        if len(new):
            ax.scatter(new["Pe"], new["DaII"], s=44, marker="D", c=ORANGE, edgecolors="white", linewidths=1,
                       label="points added by the AL")
        ax.set(xscale="log", yscale="log", xlabel="Pe", ylabel="DaII", xlim=(0.0075, 650), ylim=(6e-6, 15), title=title)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2)
    fig.suptitle(f"After round {points['round'].max()}: {len(points)} points", x=0.01, ha="left", fontweight="bold")
    fig.savefig(out / "maps.png", dpi=150)


def cuts(learner, model, out: Path) -> None:
    levels, runs = learner.task.track_levels["DaII"], measured(learner)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), sharex=True, sharey=True, constrained_layout=True)
    for ax, level in zip(axes.ravel(), levels):
        line = pd.DataFrame({"Pe": np.logspace(-2, np.log10(500), 400), "DaII": level})
        line = line[learner.task.in_band(line)].reset_index(drop=True)
        mean, sd = model.predict(line)
        ax.fill_between(line["Pe"], mean - 2 * sd, mean + 2 * sd, color="#cce3fd", lw=0, label="fit ± 2 sd")
        ax.plot(line["Pe"], mean, color=BLUE, lw=2, label="fit")
        near = runs[np.abs(np.log10(runs["DaII"] / level)) < 0.1]
        for is_new, color, label in ((False, INK, "existing simulations"), (True, ORANGE, "new simulations")):
            part = near[(near["round"] > 0) == is_new]
            ax.scatter(part["Pe"], part[learner.target], s=22, c=color, edgecolors="white", linewidths=0.6, zorder=3,
                       label=label)
        ax.set(xscale="log", title=f"DaII = {level:g}")
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
    for ax in axes[:, 0]:
        ax.set_ylabel("ΔV")
    for ax in axes[1]:
        ax.set_xlabel("Pe")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle("ΔV along Pe, one dot per simulation (DaII within 0.1 decades)", x=0.01, ha="left", fontweight="bold")
    fig.savefig(out / "cuts.png", dpi=150)


def history(learner, out: Path) -> None:
    h = pd.read_csv(learner.workdir / "history.csv")
    pos = pd.read_csv(learner.workdir / "positions.csv")
    if "prediction_error" not in h:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    done = h[h["round"] > 0]
    axes[0].plot(done["round"], done["prediction_error"], "-o", c=BLUE, lw=2, label="error of the prediction")
    axes[0].plot(done["round"], done["seed_sd"], "-s", c=ORANGE, lw=2, label="spread between seeds (sd)")
    axes[0].set(xlabel="round", ylabel="ΔV", title="New points: predicted vs simulated", ylim=(0, None))
    axes[0].legend()
    for ax, kind, title in ((axes[1], "steepest_rise", "Steepest rise of ΔV"), (axes[2], "peak", "Peak of ΔV")):
        for level, part in pos[pos["kind"] == kind].groupby("DaII"):
            ax.plot(part["round"], part["Pe"], "-o", c=INK, lw=1.5, ms=4)
            ax.annotate(f"DaII {level:g}", (part["round"].iloc[-1], part["Pe"].iloc[-1]), xytext=(7, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        ax.set(yscale="log", xlabel="round", ylabel="Pe", title=title)
        ax.margins(x=0.2)
    for ax in axes:
        ax.xaxis.get_major_locator().set_params(integer=True)
    fig.savefig(out / "history.png", dpi=150)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    learner = _learner_for(Path(sys.argv[1]))
    out = learner.workdir / "figures"
    out.mkdir(exist_ok=True)
    model = learner.fit()
    maps(learner, model, out)
    cuts(learner, model, out)
    history(learner, out)
    print(f"wrote {out}")
