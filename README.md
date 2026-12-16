# PNM_al_framework

Active learning to find the **regime boundaries** (uniform / wormholing / compact) of pore-network (karst)
dissolution simulations. karst is installed outside the repo (`install_pnm_msi.sh`); one sbatch job runs the whole AL loop on MSI,
and every setting is a command-line option.

```
x ──► karst (parallel inside the allocation) ──► labeler ──► (x, label of every seed)
▲                                                                  │
└── acquisition (BALD, ...) ◄── posterior samples of p(regime | x) ◄── surrogate
```

## Layout

| Path | Contents |
|---|---|
| `pnm_al/loop.py` | The AL loop: initialize → every round fit → select → simulate → label; interruptible and resumable |
| `pnm_al/surrogates/` | `dirichlet_gp`, `tabicl`, `random_forest` (bootstrap ensemble) |
| `pnm_al/acquisition.py` | `bald` / `entropy` / `margin` / `random`; batch strategies `diverse` / `top_k` |
| `pnm_al/simulator.py`, `runner.py`, `karst_io.py` | Simulator caller: write configs, check config keys, run in parallel, DONE/FAILED markers, read karst output |
| `pnm_al/labelers.py` | `placeholder` (uncalibrated rule), `csv` (lookup), `file.py:function` (the future classifier) |
| `tasks/` | One file per simulation problem: parameter space, (parameters → karst config) mapping, base config, data |
| `run_al.py` | Single entry point: `run` / `status` / `predict` / `relabel` / `evaluate` / `compare` |
| `pnm_al/evaluation.py`, `benchmark.py`, `plot_regime_maps.py` | Evaluation against the CSV ground truth (`curve.csv`), strategy comparison, learning curves and regime maps |
| `slurm/run_al.sbatch` | One job runs the whole loop and resubmits itself when walltime runs out; `slurm/compare.sbatch` compares strategies |
| `slurm/al_controller.sbatch`, `slurm/karst_sim.sbatch` | Long simulations: a short controller job per step, each round's simulations as one job array (`--executor slurm`) |
| `install_pnm_msi.sh` | Builds MUMPS and its libraries, then clones and builds karst outside the repo (see [karst](#karst)) |
| `simulation_scripts/` | The original batch script and base config that produced the PD CSV |
| `setup_msi.sh`, `requirements.txt` | One-time setup of the Python environment (pinned versions) |
| `tools/karst_stub.py` | A fake karst (same command line and file formats) for testing where karst is not available |

## Local setup (laptop / workstation)

Everything except real simulations runs locally: tests, the replay check with the fake karst, `benchmark.py`
and the plots. Python **3.11 or 3.12** is recommended (pinned wheels such as torch may not exist yet for newer
versions).

**Option A: the setup script** (same as on MSI; works on macOS and Linux). It creates `./env`, installs
`requirements.txt`, downloads the TabICL checkpoint and runs the tests:

```bash
PYTHON=python3.12 bash setup_msi.sh
```

`PYTHON` is the interpreter used to create the env; any Python 3.11/3.12 works, e.g. one from a conda env
(`PYTHON=/path/to/conda/envs/<name>/bin/python`). Add `SKIP_TABICL_PREFETCH=1` to skip the TabICL download,
`SKIP_TESTS=1` to skip the tests.

**Option B: by hand.**

```bash
python3.12 -m venv env
env/bin/pip install -r requirements.txt
env/bin/pip install -e . --no-deps
env/bin/python -m unittest discover -s tests
```

Then run everything with `env/bin/python` (or `source env/bin/activate` first), e.g.
`env/bin/python benchmark.py ...`.

**Using an existing conda env.** It works as long as it has numpy, pandas, scipy, scikit-learn and matplotlib
(enough for `dirichlet_gp`, `random_forest`, the benchmark and the plots). `--surrogate tabicl` additionally needs
torch and tabicl. Versions that differ from `requirements.txt` may give slightly different results than on MSI
(most likely in the GP hyperparameter optimization).

## On MSI

**One-time setup** (login node):

```bash
PYTHON_MODULE=<a python 3.11+ module> bash setup_msi.sh   # create ./env, install requirements.txt, download TabICL weights, run tests
mkdir -p slurm_logs
```

- `setup_msi.sh` only sets up Python; it **does not build karst**. Build karst with `install_pnm_msi.sh` (see
  [karst](#karst)).
- CPU-only torch is enough: `TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu bash setup_msi.sh`.
- Jobs install nothing: `slurm/run_al.sbatch` only activates `./env` (or `PNM_AL_ENV`) and fails immediately if it
  is missing. It sets `HF_HUB_OFFLINE=1`, so TabICL reads the weights downloaded during setup (compute nodes are
  usually offline).
- Libraries karst needs at run time (MUMPS/BLAS) go on the `module load` line of `run_al.sbatch`.

**Submit an experiment**:

```bash
sbatch slurm/run_al.sbatch --task pd --workdir runs/pd_gp --surrogate dirichlet_gp --batch-size 20 --seeds 41 42 43
```

Edit partition, account, cores and time in the header of `slurm/run_al.sbatch`. The number of parallel simulations
defaults to `--cpus-per-task`. When the remaining walltime is too short for another round (or Slurm sends USR1
10 minutes before the limit), the job stops and resubmits itself with the same arguments; the next job continues
from the workdir, and unfinished simulations are rerun.

**Long simulations (200×200 PD): one job array per round.** One simulation needs ~15 GB and up to 96 h
(`simulation_scripts/batchRun_karst`), so running them inside one allocation does not fit. With
`--executor slurm` the loop runs as a chain of short controller jobs:

```
controller job ── label finished runs → fit → select → sbatch --array (slurm/karst_sim.sbatch) → exit 4
     └── sbatch --dependency=afterany:<array> slurm/al_controller.sbatch ...   (next step, same arguments)
```

```bash
sbatch -A adeshwal slurm/al_controller.sbatch --task pd --workdir runs/pd_gp ... --sim-sbatch-args "-p msismall"
```

- Each array task runs one `run.sh` (karst + `DONE`/`FAILED` marker) with the resources of `slurm/karst_sim.sbatch`
  (15 GB, 96 h, as the original runs). `--sim-max-parallel N` limits running simulations (`--array=...%N`).
- A simulation whose array task ended without a marker (walltime, memory) is recorded as failed, with the reason.
- Every step is resumable: if the chain breaks, `sbatch slurm/al_controller.sbatch` with the same arguments again.
- The account (`-A`) of the first controller job is kept for every later controller and simulation array
  (the controller exports `SBATCH_ACCOUNT`). Other options of the first `sbatch` (`-p`, `--time`) are not:
  put the partition for the simulations in `--sim-sbatch-args`.
  If the array is still queued or running, the step only waits for it (no second submission).
- `python run_al.py status <workdir>` shows the current simulation job; logs are in `<workdir>/slurm_logs/`.

**Regression AL (`--task pd_volume`).** Models a measured number, the total dissolved volume ΔV, instead of regime labels, and
samples where it changes fast and is still uncertain. Design, formulas and open points: [regression_al_log.md](regression_al_log.md).
It needs `regime_dissolution_summary_seed_21-30.csv`, in `data/` or in the repo root (`data/` is not in git).

```bash
# controller chain; stops submitting when a round might not end before the deadline
sbatch -A adeshwal slurm/al_controller.sbatch --task pd_volume --workdir runs/volume \
       --deadline $(date -d '+24 hours' +%FT%H:%M) --sim-sbatch-args "-p msismall --time=12:00:00 --mem=15G"
# or inside an interactive session
env/bin/python run_al.py run --task pd_volume --workdir runs/volume --workers 6
env/bin/python tools/plot_regression.py runs/volume      # runs/volume/figures/{maps,cuts,history}.png
```

- A simulation counts only if it reached karst's stop criterion; otherwise it is `failed`, with the reason, and gets no value.
- To continue, run the same command with a later `--deadline` (or a higher `--max-rounds`). `--executor slurm` needs one of them.
- If every simulation of a round fails, the loop stops. Fix the cause, `run_al.py retry <workdir>`, then run again.
- Disk (estimate): 1 GB per simulation while it runs, 0.25-0.3 GB after it is gzipped. Check the quota before a round: when
  it is full, simulations lose their output and the controller dies without a log.
- Results: `runs.csv` (one row per simulation), `history.csv` (prediction error per round), `positions.csv` (steepest rise and
  peak of ΔV), `rounds/round_*/candidates.csv` (what the model knew and why each point was selected).

**Other commands**:

```bash
python run_al.py status runs/pd_gp
python run_al.py predict runs/pd_gp -o map.csv
python run_al.py relabel runs/pd_gp --labeler path/to/classifier.py:predict   # once the classifier exists
sbatch --array=0-3 slurm/compare.sbatch --task pd                             # gp/tabicl x diverse/top_k
```

`python run_al.py run --help` lists all options. Settings are stored in `<workdir>/settings.json`; a resumed run
must use the same settings (otherwise it stops with an error, so data from different settings never mix). Only the
labeler can be changed, through `relabel`.

## Labeler

Interface: `label(run_dir, run) -> {regime: probability} | None`; the future classifier implements the same
interface.

- `placeholder` (default): computes `pattern_frac` (length of the dissolution pattern / N_y) and `dissolved`
  (dissolved fraction of mineral A) from the karst output and applies thresholds. **The thresholds are not
  calibrated**; the resulting regime maps only test the workflow.
- `csv`: looks the label up in the task CSV by (point, seed); used for the replay sanity check.
- `file.py:function`: `function(run_dir, params)` returns a class name or `{class: probability}`.

Every label records its `label_source`. `relabel` labels all simulated runs again with a new labeler (imported data
stays unchanged), so do not delete `<workdir>/sims/`. The task enables `if_save_ps` to keep the images for the
future classifier.

## Replay sanity check

Given the same initial points, the same sample space (the points in the task CSV) and the same settings, the loop
*with the simulator* must give the same result as the loop that *only reads the CSV*:

```bash
COMMON="--task pd --pool csv --init-points 8 --init-seeds 21 22 --seeds 21 22 --batch-size 4 --max-rounds 3 --map-change-tol 0 --labeler csv"
python run_al.py run --workdir runs/replay_A $COMMON --simulator lookup     # A: CSV only
python run_al.py run --workdir runs/replay_B $COMMON                        # B: really runs karst
python run_al.py compare runs/replay_A runs/replay_B                        # round by round; reports the first divergence
```

| Level | How | What it verifies | Where |
|---|---|---|---|
| L1 | B also uses the `csv` labeler | Loop mechanics: completion order, failures, resume, determinism | Locally with `--karst-cmd "python tools/karst_stub.py"` (in the tests); on MSI with the real karst |
| L2 | Run karst on labeled points and compare labeler output with the CSV | (Pe, DaII) → (Da, G1) mapping, base config, labeler | MSI; compare per-point majorities (`rand()` builds different networks on different platforms) |
| L3 | B uses the real labeler, compared with A | End to end | Once the classifier exists |

**Smoke test first** (`tools/smoke_test.sh`, minutes instead of days):

```bash
bash tools/smoke_test.sh karst     # level 1: one PD simulation with the real karst on a 20x20 network, right here
bash tools/smoke_test.sh slurm     # level 2: the 3-round replay below through sbatch, with the fake karst and tiny jobs
bash tools/smoke_test.sh           # both
```

- Level 1 runs the task's exact config (base config + overrides for Pe = 1, DaII = 1, seed 21) with `N_x = N_y = 20`
  added. It checks the binary and its shared libraries (`ldd`), that karst exits 0, that karst complained only
  about base-config lines (e.g. `d_min`), and that `time_evolution.out` / `pattern_analysis.out` exist.
- Level 2 runs A (CSV only), submits the controller chain with `--karst-cmd tools/karst_stub.py` (5-minute, 1 GB
  simulation jobs; 20-minute controller), waits for it (polling every 30 s, up to `SMOKE_WAIT_MIN`, default 60) and
  runs `compare`. It checks sbatch, job arrays, `--dependency` chaining, paths, the env and the selection.
- Test folders go to `smoke/<date_time>/`. Options: `SIM_SBATCH_ARGS`, `CTL_SBATCH_ARGS` (e.g. a partition),
  `KARST_DIR`, `PYTHON` (see the script header).

**Everything else in one interactive session** (`tools/interactive_test.sh`): unit tests, karst on a compute
node, then the replay with the real karst, 1 round (6 simulations) and 3 rounds (18), each compared with the
CSV-only run. Simulations run in the session itself (`--executor local`), no queueing.

```bash
tmux new -s al
srun -A adeshwal -p interactive -N 1 -n 1 -c 6 --mem=64G -t 24:00:00 --pty bash
cd ~/projects/PNM_al_framework && bash tools/interactive_test.sh
```

- Steps that passed are skipped next time (`runs/interactive_test/.passed_<step>`), and the replays resume, so
  after a lost session just run the same command again. `bash tools/interactive_test.sh round1 only` runs one step.
- After each replay it prints the runtime per simulation (from `runs.csv`): use it for `--time` of the Slurm runs.
- Options: `WORKERS` (default `SLURM_CPUS_PER_TASK`), `KARST_MODULES` (modules to load, e.g. a gcc),
  `KARST_CMD`, `TEST_DIR`.


**L1 on MSI with the real karst** (3 seeds per point, the benchmark's first split; 3 rounds × 2 points × 3 seeds =
18 simulations):

```bash
COMMON="--task pd --pool csv --init-points 4 --init-seeds 21 22 23 --seeds 21 22 23 --split-seed 0 \
        --batch-size 2 --max-rounds 3 --map-change-tol 0 --labeler csv --surrogate dirichlet_gp --acquisition bald"
python run_al.py run --workdir runs/replay_A $COMMON --simulator lookup                 # A: seconds, login node is fine
sbatch -A adeshwal slurm/al_controller.sbatch --workdir runs/replay_B $COMMON --sim-sbatch-args "-p msismall"   # B: real karst
python run_al.py status runs/replay_B                                                   # while it runs
python run_al.py compare runs/replay_A runs/replay_B                                    # when B is finished
```

`IDENTICAL` means the points chosen in every round, the simulated (point, seed) pairs and the labels match the
CSV-only run. With the `csv` labeler the labels come from the CSV, so this checks the pipeline (selection,
submission, failures, resume), not the physics; a failed simulation shows up as a divergence. To start smaller,
use `--max-rounds 1` (6 simulations) in a separate pair of workdirs first.

## Evaluation and benchmark (CSV only, no simulation)

After every round each experiment predicts all points of the task CSV with the current surrogate and compares them
with the ground truth (the majority over all seeds of each point), written to `<workdir>/curve.csv`:

| Columns | Meaning |
|---|---|
| `round`, `n_points`, `n_simulations` | Round, labeled points, simulations so far |
| `accuracy`, `balanced_accuracy`, `macro_f1`, `f1_<class>` | The final regime map: simulated points use their observed label (majority of their seeds), the rest the surrogate prediction |
| `unlabeled_*` | Only points not simulated yet: the surrogate alone. **Use these to compare methods** |
| `model_*` | The pure surrogate prediction at all points (ignoring observations); compared with the above it shows whether the surrogate "forgets" observed points |
| `excluded_*` | Only the `--exclude` region (never sampled): extrapolation |

Simulated points always keep their observed label in the regime map, in `predict` output and in the stopping rule
(change of the regime map per round). `predict` additionally writes `regime_model` (pure surrogate), `observed`
and `observed_purity` (agreement among the seeds). A `curve.csv` from an older version without `model_*` columns is
recomputed automatically, so rerunning `benchmark.py` with the same arguments updates it.

`python run_al.py evaluate <workdir>` recomputes the whole curve (e.g. after `relabel`).

**Compare uncertainty vs random and GP vs RF** (2 x 2, 10 split seeds each):

```bash
python benchmark.py --out runs/bench --surrogates dirichlet_gp random_forest \
                    --acquisitions bald random --split-seeds 0 1 2 3 4 5 6 7 8 9 --jobs 4
```

- Every (surrogate, acquisition, split seed) is an independent pool-based AL run: the pool is the CSV's 48 points,
  labels are looked up in the CSV (`--simulator lookup --labeler csv`), 8 initial points, 4 per round (adjustable).
  Without `--max-rounds` every run continues until the pool is exhausted (e.g. 10 rounds for 8 + 4 x 10 = 48 points,
  22 for `--init-points 4 --batch-size 2`); the value used is printed at the start. The split seed decides the
  initial points; the 10 runs are averaged.
- Each new point "simulates" the first 3 CSV seeds (`--seeds`, default 21 22 23), as a real run would simulate 3
  seeds per point; the ground truth uses all 20 seeds.
- `random` draws from a generator seeded with the split seed and the round, so every split is an independent
  random baseline. Random runs saved before this fix (their `settings.json` has no `random_seeding`) picked the
  same points in every split; `run`/`benchmark.py` refuse to resume them: delete those `*__random__*` folders and
  run them again.
- `random` always uses `top_k` (uniform random picks); the other acquisitions default to `top_k` as well (pure
  uncertainty, no diversity). Add `--batch-strategy diverse` to compare diversity.
- Output: `bench_curves.csv` (all curves), `bench_summary.csv` (mean and std per configuration and round),
  `bench_curves.png` (learning curves vs labeled points; first row balanced accuracy, second row accuracy, last
  macro F1; columns are all points / `unlabeled_` / `excluded_`, only the first two without `--exclude`).
- Results are printed as each run finishes (`[i/N] ...`). A failing run is reported with its error and the others
  continue; the failures are listed at the end (exit code 1).
- Ctrl+C stops all workers at once (exit code 130). Run the same command again to resume: finished runs are skipped,
  and the arguments must match (a resumed run with different settings, e.g. another `--max-rounds`, is refused).
  `--plot-only` only re-aggregates and re-plots.
- With `--surrogates ... tabicl` the checkpoint is downloaded once in the main process before the workers start,
  without sending a stored Hugging Face token (the repo is public; an expired token would give a 401), and the
  workers then run offline from the cache.
- Regime maps per round: `python plot_regime_maps.py --bench runs/bench --split-seed 0`.
  Each row is a round, each column a configuration plus the actual regime; every panel is the CSV grid
  (rows = DaII, columns = Pe) colored by class (simulated points use their observed label, the rest the prediction;
  `--model-only` draws the pure surrogate). `.` marks labeled points, `x` points new in that round
  (`--no-markers` turns them off). Panel titles show that round's bal. acc and acc (`model_*` with `--model-only`).
  Choose the columns with `--surrogates` (variant included, e.g. `dirichlet_gp tabicl-single`), `--acquisitions`
  and `--batch-strategies`, or name folders with `--configs` (shell-style patterns, e.g. `"tabicl*"`; columns follow
  that order), e.g. `python plot_regime_maps.py --bench runs/bench --surrogates dirichlet_gp tabicl-single
  --acquisitions bald entropy`.
- Learning curves of a subset only (variants included):
  `python plot_curves.py --bench runs/bench --surrogates tabicl tabicl-single --acquisitions bald entropy`.
  Same selection options as `plot_regime_maps.py`; `--metrics` picks the panels (any `curve.csv` column, e.g.
  `model_f1_compact`), `--no-std` drops the bands. Each configuration keeps one colour in all plots of a benchmark.
- The y axis of every curve panel (`bench_curves.png` and `plot_curves.py`) starts just below that panel's lowest mean
  (usually the initial round), so differences are easier to see; `--ymin 0` restores the full 0..1 axis, any other
  value fixes the lower limit.
- Acquisition-score maps per round, read from the saved round diagnostics (nothing is refitted):
  `python plot_score_maps.py --bench runs/bench --split-seed 3 --rounds 0 3 5 8 --show bald`.
  Round k = the surrogate fitted after k rounds; its scores chose the points of round k + 1
  (`rounds/round_{k+1}/candidates.csv`). `--show bald | entropy | within | score`: `entropy` = H[mean p] from the
  saved probabilities (any run), `bald` and `within` = H[mean p] - BALD (uncertainty inside each sample/member) only
  for runs that used BALD; other runs are left out. Red squares = points this map selected, white dots = labeled
  points, dashed outline = true cells of the rarest class (`--highlight`). One colour scale for all panels
  (`--scale panel` for one per panel). Same selection options as `plot_regime_maps.py`.

**Surrogate variants (e.g. TabICL ensemble settings)** go next to the default runs with `--variant`:

```bash
# TabICL / RF bootstrap ensemble options (all off by default)
python benchmark.py --out runs/bench --surrogates tabicl --acquisitions bald --variant ss16 \
       --surrogate-params '{"tabicl": {"same_seed": true, "stratified": true, "n_members": 16}}' --jobs 4
# single TabICL model (no bootstrap) + predictive entropy
python benchmark.py --out runs/bench --surrogates tabicl --acquisitions entropy --variant single \
       --surrogate-params '{"tabicl": {"n_members": 1}}' --jobs 4
```

- `same_seed`: every ensemble member gets the same model seed, so members differ only by their bootstrap sample
  (for TabICL another seed also changes its internal feature permutations).
- `stratified`: bootstrap within each class, so every member keeps every observed class (a rare class is otherwise
  missing from ~37% of the members per point).
- `n_members`: ensemble size (default 8); `1` disables the bootstrap (a single model; pair it with `entropy`, since
  BALD of a single model is 0).
- Runs go to `<surrogate>-<variant>__<acquisition>__<batch>/` and appear as their own curve (`tabicl-ss16 + bald`)
  in `bench_curves.png` and in `plot_regime_maps.py`. Use the same `--out` and the same other arguments as the
  default runs so the curves are comparable.

**Exploration term** (`--explore-weight w`, benchmark.py and run_al.py; default 0 = off): the points are ranked by

    selection = score / max(score) + w * d / max(d)        d = distance (unit space) to the nearest labeled point

(max over the available candidates). Ensemble uncertainty (TabICL, RF) does not grow away from the data, so a
region behind a single known class (here: compact at the Pe = 0.01 edge, next to wormholing only) is otherwise
never visited; the term adds the "far from data = uncertain" behaviour a GP has. `w = 1` weighs uncertainty and
distance equally. Not applied to `random`. Each round's `candidates.csv` also saves `distance` and
`selection_score` (`plot_score_maps.py --show distance | selection`).

```bash
python benchmark.py --out runs/bench --surrogates tabicl random_forest --acquisitions bald --variant ex1 \
       --explore-weight 1 --split-seeds 0 1 2 3 4 5 6 7 8 9 --init-points 4 --batch-size 2 --jobs 4
```

`--penalty-radius` (benchmark.py) sets the distance penalty of `--batch-strategy diverse`; the default 0.05 is far
below the PD grid step (~0.15 in unit space), so there `diverse` is practically `top_k`.

**Extrapolation experiment: leave a region out** (`--exclude`, repeat for several boxes):

```bash
python benchmark.py --out runs/bench_exclude_tr --surrogates dirichlet_gp random_forest --acquisitions bald random \
       --split-seeds 0 1 2 3 4 5 6 7 8 9 --init-points 4 --batch-size 2 --max-rounds 17 --max-points 38 \
       --exclude "Pe=100:500,DaII=0.01:10" --jobs 4
```

A box is `param=low:high` (inclusive); several parameters are joined by commas (intersection). Excluded points never
enter the pool and are never initial points, but are evaluated every round: `excluded_*` covers only this region
(extrapolation of the surrogate); `unlabeled_*` includes it too. `plot_regime_maps.py` hatches the excluded cells.

Note: PD has only 48 points and all 20 seeds agree at every point, so every method gets close to perfect quickly;
the differences show in the first rounds and only the average over several split seeds is meaningful.

## karst

karst is not part of the repo. Build it once on MSI with `install_pnm_msi.sh`; with the framework in `~/projects`:

```bash
cd ~/projects
bash PNM_al_framework/install_pnm_msi.sh --branch rediss-lagged-precipitation   # -> ~/projects/pnm_install/...
```

The PD task looks for karst in `$KARST_DIR`, by default
`<folder containing the repo>/pnm_install/karst-3.0-fracture-redissolution_rediss-lagged-precipitation`:

- the binary `$KARST_DIR/bin/karst` (or `--karst-cmd`);
- `$KARST_DIR/src/setup.cc`, the list of config keys that karst accepts, so the key check uses the installed version.

Elsewhere set `export KARST_DIR=/path/to/karst-folder`. Without karst, everything that runs no simulation still
works (`--simulator lookup`, `status`, `benchmark.py`, plots, tests). Running a simulation without a binary stops
with an error naming `KARST_DIR`; a missing `setup.cc` only logs a warning and skips the key check.

The tests and `tools/karst_stub.py` use copies in `tests/fixtures/` (`karst_setup.cc`, `config_small_diss.txt`).
They only test the parsing rules, not which karst version is right.

## Adding a task

Create `tasks/<name>.py` defining `TASK = Task(...)` (parameter space, classes, data CSV, base config,
`overrides(params, seed) -> dict`) and register it in `tasks/__init__.py`. Override keys are checked against the key
list of `$KARST_DIR/src/setup.cc` before running; a key karst does not know is an error.

## Tests

```bash
python -m unittest discover -s tests
```

Covers the L1 replay (fake karst vs CSV only, including shuffled completion order, interruption, checkpoint and
resume, fault injection), key checks, timeouts, sbatch self-resubmission, evaluation, `--exclude` and the benchmark.

## Not verified yet / to confirm

- `setup_msi.sh` has not been run on MSI (Python module name, TabICL weight download).
- The real karst output format is inferred from the source only; after the first run on MSI keep that run folder as
  a test fixture.
- The PD setup now copies `simulation_scripts/run_rect_200x200_batch.sh` (Da = DaII / (Pe (1 + DaII)), G1 = DaII,
  200×200 base config). Still to confirm by L2: that the installed karst branch behaves like the binary that made the
  CSV (`karst-redissolution-vtk`), and whether that binary accepted the script's `d_min = 0.01` (see the original
  runs' `run_errors.txt`; the karst source we have has no `d_min` key, so it is not passed on).
- On which platform and with which karst version the original data were produced; this decides whether L2 can
  compare per seed.
