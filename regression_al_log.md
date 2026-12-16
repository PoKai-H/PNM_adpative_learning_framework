# Regression AL log

Started 2026-12-16. Earlier work (classification AL, MSI tests, label-based plan) is in [1129_log.md](1129_log.md).

**Status: implemented (2026-12-16), not yet run with the real karst.** Task `pd_volume`; see section 12. Numbers here come from the
existing simulations (seeds 21-30) and from tests on made-up functions. Values marked *proposed* are the defaults in the code,
not tuned.

**Decision 2026-12-16: the target `y` is the total dissolved volume ΔV.** karst writes it directly, so new runs can be used at
once. The first choice, the inlet-outlet difference, needs a profile calculation we do not have (section 4b); it can be
computed later from the kept raw output, without running karst again.

## 1. Question

How does the uniform regime turn into wormholing in (Pe, DaII): where, how wide is the transition, and which kind is it?

| | Hypothesis | What it looks like along Pe |
|---|---|---|
| H1 | Sharp transition | all seeds jump at the same Pe; one gradient peak that gets narrower with denser sampling |
| H1b | Sharp in each network, at a seed-dependent Pe | two groups of values at the same Pe, few in between |
| H2 | Continuous transition | all seeds move smoothly through intermediate values; one broad peak |
| H3 | Separate regime in between | a plateau between two changes, or a feature neither side has |

ΔV rises and then falls across the transition (section 4), which already gives two steep zones. So **two gradient peaks in ΔV
are not evidence for H3**.

The wormholing-compact boundary is left for later: runs there are slow and some were cut off at 96 h.

## 2. Idea

The surrogate predicts a continuous number `y` for every (Pe, DaII). The acquisition picks points where `y` changes fast
**and** the model is still unsure. No regime label is needed to select points; labels are only used to interpret the result.

One round:

1. Fit the GP on all finished simulations.
2. Score the candidates, select a batch of points.
3. Run karst for every point with several seeds, in parallel.
4. Compute `y` of every finished run, add it to the data, go to 1.

## 3. Inputs

Definitions as in `simulation_scripts/run_rect_200x200_batch.sh`:

$$G_1 = Da_{II}, \qquad Da = \frac{Da_{II}}{Pe\,(1 + Da_{II})}$$

`Da` is written to the karst config with 6 significant digits. Fixed: 200 x 200 triangulation, `d0 = 0.1`, merging on, no
precipitation or redissolution. A run ends when the largest outlet diameter reaches `d_d_dis * d0 = 10 * 0.1 = 1.0`.

**Region (the "Da band"):**

$$10^{-4} \le Da \le 10^{-1}, \qquad 0.01 \le Pe \le 500, \qquad 10^{-5} \le Da_{II} \le 10$$

- The uniform-wormholing boundary follows Da, so limits on Da give a band along it.
- It contains the intervals where the label changes in **both** label files (Da about 1e-4 to 1e-2).
- The upper part, 1e-2 to 1e-1, is added because the dissolved volume changes most there for DaII 1-10 (Pe 10-100).
  With a tight budget: use Da <= 1e-2.
- Candidates: a regular grid in (log10 Pe, log10 DaII) inside the band, *proposed* step 0.05 decades.

## 4. Target y: total dissolved volume

$$y = \Delta V = V_A(0) - V_A(\text{end})$$

- $V_A$ is the column `VA_tot` of `time_evolution.out`: first row minus last row. Checked: this is how `deltaVA` in the summary
  file is defined (`initial_VA_tot - final_VA_tot`, all 480 runs), and `final_VA_tot` equals `VA_tot` in the last row of
  `time_evolution.out` in the example run Pe 0.01, DaII 0.001, seed 21.
- The initial volume is nearly the same in every run (38,982-39,025), so ΔV / 39,000 is the dissolved fraction.
- **Only for runs that reached the stop criterion** (`d_out_max >= 1.0`). For a run cut off by the time limit, ΔV depends on
  when it was cut.

Over the seeds s = 1..n of a point:

$$\bar y = \frac{1}{n}\sum_s y_s, \qquad s_y^2 = \frac{1}{n-1}\sum_s (y_s - \bar y)^2$$

### 4a. Shape of ΔV across the transition

ΔV is **not monotonic**. Going from wormholing to uniform (rising Pe, falling Da) it rises steeply, peaks, and falls a little.
Mean over 10 seeds, existing points in the band:

| Da | ΔV | Label |
|---|---|---|
| 0.05-0.1 | 8,900-12,400 | wormholing |
| about 0.01, DaII <= 0.1 | 26,000-26,900 | wormholing |
| 0.005-0.009, DaII 1-10 (Pe 100) | 35,400-35,900 | wormholing |
| about 0.001, DaII <= 0.01 | 35,600-36,000 | **differs between the two label files** |
| <= 0.002, others | 29,400-34,200 | uniform |

Consequences:

1. The steepest zone is on the wormholing side of the peak, not at the peak. At the peak the gradient is 0.
2. ΔV alone does not tell the side: the same value can occur on both sides of the peak. Read it together with the position.
3. So two positions are followed for each DaII (section 8): where ΔV changes fastest, and where it peaks.

Working hypothesis from this: the 4 points with conflicting labels all lie at the peak, so the **peak** of ΔV may mark the
transition better than its steepest gradient, which is what the dataset slides propose. With 6 Pe values per DaII this is
still coarse; the AL should show it.

### 4b. Kept for later: inlet-outlet difference

From the dissolved volume $v_i$ at 30 positions from the inlet (i = 1) to the outlet (i = 30):

$$\bar v_{in} = \frac{1}{10}\sum_{i=1}^{10} v_i, \qquad
\bar v_{out} = \frac{1}{10}\sum_{i=21}^{30} v_i, \qquad
y_{io} = \frac{\bar v_{in} - \bar v_{out}}{\bar v_{in} + \bar v_{out}}$$

- 0: the same amount dissolved at both ends. 1: nothing dissolved at the outlet.
- It falls steadily from wormholing to uniform at DaII 10 (Pe 10, 100, 500: 0.66, 0.45, 0.12), so it does tell the side.
  Existing points: <= 0.20 uniform in both label files, >= 0.42 wormholing in both or compact, 0.31-0.38 the 4 conflicting points.
- **Missing:** how `dissolution_volume` ($v_i$) is computed from the karst output. The 30 values sum to only 10-26% of ΔV.
- The existing profiles (stage `final`) are the last **saved** state, which can be a little before the end of the run
  (example: step 6485 of 6979).

Neither quantity describes the lateral shape (one narrow wormhole or a broad front), so neither can prove H3 alone. That needs
a measure of lateral concentration, e.g. flow focusing.

## 5. Surrogate: Gaussian process

Coordinates: $p = \log_{10} Pe$, $d = \log_{10} Da_{II}$. Model inputs:

$$u_1 = p, \qquad u_2 = \log_{10} Da = d - p - \log_{10}(1 + 10^{d})$$

Model of the point means, with the targets standardized to mean 0 and variance 1 for the fit:

$$\bar y_j = f(u_j) + \varepsilon_j, \qquad f \sim GP(m, k), \qquad \varepsilon_j \sim N(0, \sigma_j^2), \qquad
\sigma_j^2 = \frac{\max(s_{y,j},\ 150)^2}{n_j}$$

Kernel: Matern 5/2 with one length scale per input,

$$k(u,u') = \sigma_f^2\left(1 + \sqrt5\,r + \tfrac53 r^2\right)e^{-\sqrt5\,r}, \qquad
r^2 = \sum_{m=1}^{2}\frac{(u_m - u'_m)^2}{\ell_m^2}$$

$\sigma_f$, $\ell_1$, $\ell_2$ are fitted by maximum marginal likelihood. Prediction, with $K_{ij} = k(u_i,u_j)$ and
$\Sigma = \mathrm{diag}(\sigma_j^2)$:

$$\mu(u) = m + k_u^T (K+\Sigma)^{-1}(\bar y - m), \qquad
C(u,u') = k(u,u') - k_u^T (K+\Sigma)^{-1} k_{u'}, \qquad \sigma(u) = \sqrt{C(u,u)}$$

$\sigma(u)$ is the uncertainty of the mean of `y`. It does not contain the spread between seeds, which more points cannot
remove.

For new points with only 3 seeds, $s_y$ is unreliable. *Proposed*: shrink it towards a pooled value $s_0$,

$$\tilde s_y^2 = \frac{\nu_0 s_0^2 + (n-1)s_y^2}{\nu_0 + n - 1}, \qquad \nu_0 = 4,\ s_0 = 690$$

(690 is the median seed spread of the 26 existing points in the band. The range is wide, 300-5,100, and the largest values are
at Da about 0.01 and 0.1, so one $s_0$ for the whole band is a simplification.)

## 6. Gradient

Taken per decade in the physical coordinates (p, d):

$$g(p,d) = \left(\frac{\partial f}{\partial p},\ \frac{\partial f}{\partial d}\right), \qquad
\frac{\partial f}{\partial p} = \frac{\partial f}{\partial u_1} - \frac{\partial f}{\partial u_2}, \qquad
\frac{\partial f}{\partial d} = \frac{1}{1 + Da_{II}}\,\frac{\partial f}{\partial u_2}$$

The gradient of a GP is also Gaussian. With finite differences on the candidate grid (operators $D_p$, $D_d$):

$$\mu_g = (D_p\mu,\ D_d\mu), \qquad v_g = \mathrm{diag}(D_p C D_p^T) + \mathrm{diag}(D_d C D_d^T)$$

(The code evaluates the differences directly at $x \pm 0.02$ decades instead of on the grid.)

Expected squared size of the gradient:

$$E\,|g|^2 = |\mu_g|^2 + v_g$$

## 7. Acquisition

$$a(x) = \sigma(x)\,\sqrt{|\mu_g(x)|^2 + v_g(x)}$$

- Little data: $v_g$ dominates and is similar everywhere, so the score mostly follows the uncertainty.
- More data: $|\mu_g|$ dominates, so the score moves to the steep zone. No switch to set by hand.

**Batch:** greedy. After choosing $x^\*$, the scores of all candidates are multiplied by

$$1 - \exp\left(-\frac{\lVert x - x^\*\rVert^2}{\rho^2}\right), \qquad x = (p, d),\ \rho = 0.35 \text{ decades (proposed)}$$

Points already simulated are excluded.

**Quotas per batch (proposed):**

| | Points |
|---|---|
| Batch size | 8 |
| Selected by uncertainty only, $\sigma(x)$ | 1 |
| At DaII 1-10, Pe 100-500 | at least 2 |

Why the DaII quota: the label changes there, but ΔV changes only a little (35,400 to 31,300 at DaII 10), and the GP assumes a
smooth `y`. In a preview with ΔV (section 9) 2 of the first 8 points were at DaII 1-10, but at Pe 30-41, none at Pe 100-500.

## 8. Experiment setup

| Item | Setting |
|---|---|
| Initial data | 42 existing points x 10 seeds (21-30), 26 of them in the band. Excluded: Pe 500, DaII 1e-5 (all seeds end at time 0.90, porosity 0.09) and the 5 points Pe 0.01, DaII >= 0.01 (not broken through: final pressure still 109-226; 3 example runs were cut off at 96 h). All 6 are outside the band |
| Points per round | 8 |
| Seeds per point | 3: 21, 22, 23 (*proposed*; same networks as the existing data) |
| Simulations per round | 24, in parallel |
| Surrogate | one GP shared by the whole band |
| Stop | time limit on MSI, no convergence criterion |

**Time limit:** start a new round only if it can finish,

$$T_{left} > 1.5 \times T_{sim}$$

with $T_{sim}$ the longest simulation so far (*proposed*; before the first one, 1 h is assumed). Inside one session with $w$ cores
the right side is multiplied by $\lceil 24/w \rceil$. Waiting in the queue is not predicted, so the last array can end late. An unfinished run has no valid ΔV and is lost. Failed or unfinished
runs are never given a value.

Rough cost: the existing runs near the transition took about 400-6,500 steps. With the speeds seen on MSI this is about
1-5 h per round, so 5-20 rounds (40-160 points) in 24 h **if** 24 simulations run at once without queueing. Not measured.

**Recorded every round** (time running out is not convergence; these show afterwards how far it got):

- Prediction error of the new points, before they are added: $e_r = \frac{1}{q}\sum_j |\mu_{r-1}(x_j) - \bar y_j|$, to compare
  with the spread between seeds.
- For each DaII, the steepest rise $Pe_{steep} = \arg\max_{Pe} |\partial\mu/\partial p|$ and the peak
  $Pe_{peak} = \arg\max_{Pe}\, \mu$, and how much both moved since the last round.

**Kept for every run:** the raw karst output needed for the profile (nodes, pores, grains at the saved steps), so that the
inlet-outlet difference can be added later.

**Expected output:** a table with one row per simulation (Pe, DaII, seed, $\Delta V$, porosity), and figures: map of $\Delta V$,
map of the gradient, uncertainty with the selected points, cuts at fixed DaII with one dot per seed, and the per-round
quantities above.

**After the AL:** at 2-3 fixed DaII, evenly and densely spaced Pe across the transition, 10-20 seeds per point. This decides
between H1, H1b, H2 and H3; the AL itself only locates the transition.

## 9. Checks done so far

**Both quantities separate the two ends.** DaII = 10, 10 seeds per point:

| | Pe 10 | Pe 100 | Pe 500 |
|---|---|---|---|
| Inlet-outlet difference, median (sd) | 0.658 (0.040) | 0.451 (0.015) | 0.122 (0.0045) |
| $\Delta V$, median (sd) | 9,430 (360) | 35,400 (450) | 31,400 (640) |

For Pe 100 vs 500 the ranges of the 10 seeds do not overlap in either quantity. But $\Delta V$ first rises, then falls, and
its steepest part is Pe 10-100, about 4 times steeper than 100-500. So the two quantities point to different places, which
is why the inlet-outlet difference is still wanted.

**The acquisition works on made-up functions.** Box Pe 10-500, DaII 1-10; `y` from 0.25 to 0.80; noise 0.015 per seed, 3 seeds;
6 initial points, batches of 4, 20 repeats. Mean error of the boundary position with 22 points in total (30 in brackets):

| Strategy | H1 | H2 | H3 |
|---|---|---|---|
| Even sampling | 13.5% (9.3%) | 1.8% (1.3%) | 14.3% (9.1%) |
| Uncertainty only | 13.3% (9.4%) | 1.7% (1.1%) | 11.9% (7.7%) |
| Gradient only | 41.9% (31.1%) | 1.4% (2.0%) | 31.0% (21.3%) |
| $\sigma \times$ mean gradient | 16.0% (4.9%) | 1.2% (0.8%) | 9.3% (4.3%) |
| $\sigma \times$ full gradient (section 7) | 8.2% (5.4%) | 1.2% (0.9%) | 10.2% (5.8%) |
| Same, 1 of 4 points by uncertainty only | 7.1% (5.9%) | 1.2% (0.9%) | 9.0% (5.3%) |

Differences from the section 5-7 design: that GP used $(p, d)$ as inputs and a fitted noise level, and its batch penalty had
other length scales. All three functions rise steadily, while ΔV has a peak, so the **peaked shape was not tested**. H1b, the
quotas and the time limit were not tested either.

**First fit of ΔV on the existing data** (GP of section 5, 42 points, length scales 2.5 decades in Pe and 1.2 in Da):

- Leave-one-out error in the band: 740 on average, about the median seed spread (690); 4,500 at worst.
- Steepest rise and peak along Pe, read from the model:

| DaII | Steepest rise: Pe (Da) | Peak: Pe (Da) |
|---|---|---|
| 0.001 | 0.08 (0.013) | 0.9 (0.0011) |
| 0.01 | 0.8 (0.012) | 8.5 (0.0012) |
| 0.1 | 7 (0.013) | 41 (0.0022) |
| 1 | 25 (0.020) | 104 (0.0048) |
| 10 | 41 (0.022) | 143 (0.0064) |

  The peak is at nearly constant Da up to DaII 0.01 and moves to higher Da above that. These are interpolations between
  points a decade apart, not measurements.
- The acquisition of section 7 without quotas would pick (Pe, DaII): (0.27, 0.0056), (0.066, 0.0015), (0.01, 0.00026),
  (0.94, 0.018), (41, 10), (2.8, 0.056), (0.026, 0.00068), (30, 1.8). All on the steep side, none near the peak, hence the
  quotas.

**The implemented selection on peaked surfaces** (`python tools/synthetic_regression.py 120 6`, 120 repeats). Made-up surfaces with the
shape of ΔV, starting from the real 42 points, then rounds of 8 points x 3 seeds; seed spread 700, up to 3,200 on the rise. Mean
error of the position, % of Pe:

| | Rise: start | after 3 rounds | after 6 | Peak: start | after 3 | after 6 |
|---|---|---|---|---|---|---|
| H1, even sampling | 37 | 16.8 | 9.9 | 87 | 45 | 39 |
| H1, this design | 37 | 10.3 | 5.0 | 87 | 26 | 30 |
| H2, even sampling | 10.4 | 6.2 | 4.7 | 15 | 13 | 12 |
| H2, this design | 10.4 | 4.6 | 3.7 | 15 | 14 | 15 |
| H3, even sampling | 45 | 18.7 | 10.2 | 88 | 45 | 33 |
| H3, this design | 45 | 15.4 | 7.2 | 88 | 43 | 30 |

- The **rise** is found well, with fewer points than even sampling.
- The **peak is not**: 15-30% off even after 6 rounds, hardly better than even sampling. The GP overshoots next to a jump, and the
  top is flat. Do not read the peak from the AL alone; that needs the dense follow-up of section 8.
- The quotas change little (about as good with or without). They are kept as insurance for Pe 100-500.

## 10. Open points

1. **How the dissolution profiles are computed.** No longer blocks the start, since `y` is ΔV, but needed for the
   inlet-outlet difference (section 4b). Ask the author of the dataset for the script and the meaning of `N` and
   `dissolution_volume`.
2. **Two label files disagree** at (Pe, DaII) = (0.01, 1e-5), (0.1, 1e-4), (1, 1e-3), (10, 1e-2), all at Da of about 1e-3:
   uniform in `PD_withMerge_seed_21-40_regimeLabel.csv`, wormholing in `regime_dissolution_summary_seed_21-30.csv`. This
   does not affect the selection, only the interpretation. With the newer-looking labels, the statement in 1129_log.md that
   a critical Da between 0.0018 and 0.005 separates the two regimes no longer holds.
3. **karst versions.** 6 of our runs agree with the original ones to within 0.012 in final porosity, about the spread between
   seeds, but not exactly. Old and new runs are mixed in one GP, so compare ΔV of those 6 runs with the originals before starting.
4. The real karst has not been run inside a Slurm array yet.
5. All points use the same seeds, so their noise is correlated; the GP treats it as independent.
6. Not tuned: batch size, quotas, $\rho$, $\nu_0$, grid step, the factor 1.5.
7. Quota near the peak: by a fixed box (DaII 1-10, Pe 100-500) as now, or by the predicted peak for every DaII?
8. **Outlier seeds in the existing data.** In the band, at 7 points 1-4 of the 10 seeds (14 runs in total) ended at a model time 200-5,700 times
   later than the median seed, with a higher ΔV: by up to 11,000 on the rise (Pe 1, DaII 0.01, seeds 26 and 27), by 1,000-2,700 near
   the peak. Either the outlet grows late in these networks, or the adaptive time step runs away. They raise the mean and $s_y$ of
   those points and make the rise look less steep. Not removed. `end_time` is stored for every run so that new cases show up. To decide
   with the raw output: keep, exclude, or use the median over seeds.
9. Disk space: with the original output settings a 200x200 run writes about **7 GB** (101 snapshots and pictures; estimated from the
   20x20 run and the example files). The first estimate here, 2 GB, was wrong: the example folders lack many files.
   `pd_volume` now saves about 21 snapshots (`s_save_data = -10`) and no pictures, about 1 GB per run before gzip. Still to check with the real karst:
   that this does not change `time_evolution.out`.

## 11. Data used

| File (in `data/`) | Content |
|---|---|
| `regime_dissolution_summary_seed_21-30.csv` | 480 runs: label, initial and final porosity, volume, pressure, time |
| `dissolution_volume_profiles_seed_21-30/` | 470 profiles, 30 positions at 4 stages (only for section 4b) |
| `PD_withMerge_seed_21-40_regimeLabel.csv` | older labels, 960 runs |
| `PNM simulation related files/` | raw output of some Pe 0.01 runs, original Slurm script |

## 12. Implementation

| Part | Where |
|---|---|
| Loop, limits, history | `pnm_al/regression.py` (`RegressionLearner`; runs, Slurm arrays and resuming are those of `pnm_al/loop.py`) |
| ΔV of a run | `pnm_al/outcomes.py` |
| GP and its gradient (sections 5, 6) | `pnm_al/surrogates/gp_regression.py` |
| Score, batch, quotas (section 7) | `pnm_al/acquisition.py`: `gradient_uncertainty`, `select_with_quota` |
| Band, initial data, quota box | `tasks/pd_volume.py` |
| Figures | `tools/plot_regression.py` |
| Test on made-up surfaces | `tools/synthetic_regression.py` |
| Tests | `tests/test_regression.py` |

How to run: README, "Regression AL".

Checked locally, with the fake karst: 2 rounds inside one session and 2 rounds as Slurm arrays (fake sbatch) select the same points
and give the same ΔV; continuing, the deadline, `retry` and the figures work. All 65 tests pass. **Not checked:** real karst, MSI.

Found on the way: `read_time_evolution` expected 15 columns, but the real files have 14, so it returned nothing for every real run
(only the fake karst wrote 15). Fixed: files are read by their header. This also affected the placeholder labeler of the
classification AL, not the replays, which take labels from the CSV. The original karst also writes `sim_state` and `porosity` in
the opposite order of its header; this is detected.

## 13. First round on MSI (2026-12-16): lost to the disk quota

- Array 10153382, 24 points x 3 seeds, all running at once, 2 h limit. The quota filled up while they ran. Output stopped at step
  60-900, the controller 10153383 failed after 1 s without a log, and `slurm_logs/` could not be written to.
- Only 2 of 72 runs have a valid dV. The runs cannot be repeated with `retry`: their `config.txt` has the old output settings.
  Start again in a new or emptied workdir; the selection is deterministic (same settings, same points).
- What it did show: selection, submission and the dependency chain work on MSI, and the real karst starts inside an array.

### Changes for the restart (2026-12-16)

| What | First attempt | Now | Why |
|---|---|---|---|
| `s_save_data` (snapshots of the network) | -2: every 2 rows of front progress, about 101 | **-10**: every 10 rows, about 21 | main cause of the disk use |
| `if_save_ps` (pictures) | true | **false** | about a quarter of the output, not used |
| Points per round | 24 (3 by uncertainty, 6 in the quota box) | **8** (1 and 2, the defaults) | 24 runs at once instead of 72: less disk, smaller loss if something fails |
| Time limit per simulation | 2 h | **4 h** | not known whether 2 h is enough: the runs lost their output before the end |

The first two are set in `tasks/pd_volume.py` (`volume_overrides`), the other two on the command line. Physics, seeds and the
selection method are unchanged.

**Disk use (estimates, not measured):** about 1 GB per run while it runs, 0.25-0.3 GB after gzip. One round of 24 runs: up to 25 GB
while running, about 7 GB kept; 6 rounds about 40 GB. The workdir is in the home directory, whose quota was the one that filled up.

**Trade-offs**

- Snapshots: nothing changes for ΔV, since `time_evolution.out` still has every step, and the first and last network are always
  saved. The evolution of the pattern is coarser, and for the inlet-outlet profile (section 4b) a snapshot at the same moment as in the
  existing profiles may be missing. -20 was considered (half the space) and rejected for this reason. A point that deserves a closer
  look can be run again with full output.
- 8 instead of 24 points: the same accuracy per simulation in the test on made-up surfaces (H1, error of the rise: 5.0% after 6 rounds
  of 8, 4.9% after 2 rounds of 24; 144 simulations each), but three times as many rounds to wait for.
  The batch size is fixed for a workdir once it has started.

**Deleted on the server:** `runs/volume` (first attempt, including the 2 usable runs). The outputs of `runs/interactive_test` are
probably gone too. The final values of its 6 finished simulations, against the original runs (the comparison of section 10, item 3;
ΔV was not compared):

| Pe, DaII, seed | End time: ours / original | Porosity: ours / original | Steps (ours) |
|---|---|---|---|
| 10, 0.001, 21 | 4.933 / 4.899 | 0.791 / 0.779 | 451 |
| 10, 0.001, 22 | 4.819 / 4.819 | 0.764 / 0.766 | 441 |
| 10, 0.001, 23 | 4.876 / 4.853 | 0.783 / 0.779 | 446 |
| 500, 0.1, 21 | 6.799 / 6.813 | 0.742 / 0.744 | 516 |
| 500, 0.1, 22 | 6.868 / 6.895 | 0.759 / 0.761 | 521 |
| 500, 0.1, 23 | 6.978 / 6.978 | 0.770 / 0.771 | 529 |

**Before submitting:** check on the 20x20 network that the new output settings give the same `time_evolution.out` (all columns except
`plots`). Not done yet.

```bash
sbatch -A adeshwal slurm/al_controller.sbatch --task pd_volume --workdir runs/volume --max-rounds 1 --sim-sbatch-args "-p msismall --time=04:00:00"
```
