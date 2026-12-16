"""Regression AL (dissolved volume): outcome, GP gradient, batch quotas, and the loop on the fake karst."""
from __future__ import annotations

import contextlib
import io
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from helpers import REPO, STUB
from test_slurm_executor import FAKE_SBATCH, FAKE_SQUEUE

import run_al
from pnm_al.acquisition import select_with_quota
from pnm_al.karst_io import known_config_keys, read_time_evolution
from pnm_al.loop import retry_failed
from pnm_al.outcomes import OutcomeError, dissolved_volume
from pnm_al.regression import Limits, RegressionLearner, RegressionSettings
from pnm_al.runner import SlurmConfig
from pnm_al.surrogates.gp_regression import GPSurface, shrunk_sd
from tasks import get_task

HEADER = "# step time time*dt_unit Q P VA_tot VE_tot VX_tot plots percolation sim_state porosity d_in_max d_out_max\n"
DATA = get_task("pd_volume").data_csv
needs_data = unittest.skipUnless(DATA.exists(), f"{DATA.name} is not in data/")


class TestOutcome(unittest.TestCase):
    def read(self, rows: str, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "time_evolution.out").write_text(HEADER + "#  ------\n" + rows)
            return read_time_evolution(Path(tmp)), dissolved_volume(Path(tmp), 1.0)

    def test_values_of_the_installed_karst(self):            # 14 columns, as the real files
        _, v = self.read("0 0 0 400 224 39022.9 0 0 1 0 1 0.0210628 0.1 0.1\n"
                         "451 4.9 1 400 0.2 10473.2 0 0 9 0 -1 0.79096 470 26.8\n")
        self.assertAlmostEqual(v["dV"], 28549.7)
        self.assertEqual((v["porosity"], v["steps"]), (0.79096, 451))

    def test_original_karst_swaps_state_and_porosity(self):
        table, v = self.read("0 0 0 400 224 39022.9 0 0 1 0 0.0210628 1 0.1 0.1\n"
                             "6979 79.7 17.8 400 6.7 29098.4 0 0 100 0 0.270031 -1 917433 1.39436\n")
        self.assertEqual(v["porosity"], 0.270031)
        self.assertEqual(table["sim_state"].tolist(), [1, -1])

    def test_unfinished_run_has_no_value(self):
        with self.assertRaisesRegex(OutcomeError, "before the stop criterion"):
            self.read("0 0 0 400 224 39022.9 0 0 1 0 1 0.02 0.1 0.1\n9 1 1 400 222 38000 0 0 1 0 1 0.03 1e7 0.1\n")


class TestSurface(unittest.TestCase):
    def setUp(self):
        self.task = get_task("pd_volume")
        rng = np.random.default_rng(0)
        p = pd.DataFrame({"Pe": 10 ** rng.uniform(-1, 2, 40), "DaII": 10 ** rng.uniform(-3, 1, 40)})
        # f = 3000 u1 + 1500 u2 + 200 u1^2 with u1 = log10 Pe, u2 = log10 Da
        self.f = lambda q: self.task.gp_inputs(q) @ [3000, 1500] + 200 * np.log10(q["Pe"]) ** 2
        self.gp = GPSurface(self.task.gp_inputs, ["Pe", "DaII"], prior_sd=1.0).fit(p.assign(mean=self.f(p), sd=1.0, n=10))
        self.at = pd.DataFrame({"Pe": [1.0, 10.0], "DaII": [0.1, 1.0]})

    def test_gradient_is_per_decade_in_pe_and_daii(self):
        g, v = self.gp.gradient(self.at)
        # df/dp = df/du1 - df/du2, df/dd = df/du2 / (1 + DaII)
        np.testing.assert_allclose(g, [[1500, 1500 / 1.1], [1900, 1500 / 2]], rtol=0.05)
        self.assertTrue((v >= 0).all())

    def test_gradient_variance_matches_posterior_samples(self):
        h, gp = 0.02, self.gp
        pts = pd.DataFrame({"Pe": [10 ** (0.5 + h), 10 ** (0.5 - h)], "DaII": [5.0, 5.0]})
        U = self.task.gp_inputs(pts)
        _, V = gp._project(U)
        cov = gp.scale**2 * (gp._k(U[:, None], U[None]) - V.T @ V)
        expected = (cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]) / (2 * h) ** 2
        _, v = gp.gradient(pd.DataFrame({"Pe": [10**0.5], "DaII": [5.0]}), step=h)
        self.assertAlmostEqual(v[0, 0] / expected, 1.0, places=4)

    def test_seed_spread_is_shrunk(self):
        sd = shrunk_sd(np.array([np.nan, 0.0, 700.0]), np.array([1, 3, 10]), prior_sd=700, prior_dof=4, floor=150)
        np.testing.assert_allclose(sd, [700, 700 * np.sqrt(4 / 6), 700])


class TestKarstSetup(unittest.TestCase):
    def test_only_output_settings_differ_from_the_original_setup(self):
        keys = known_config_keys(REPO / "tests" / "fixtures" / "karst_setup.cc")
        params = {"Pe": 10.0, "DaII": 0.001}
        mine, original = (get_task(t).overrides(params, 21) for t in ("pd_volume", "pd"))
        self.assertLessEqual(set(mine), keys)
        self.assertEqual(set(mine.items()) - set(original.items()), {("s_save_data", -10), ("if_save_ps", False)})
        self.assertLessEqual(set(original.items()), set(mine.items()))


class TestQuota(unittest.TestCase):
    def test_reserved_places(self):
        x = np.linspace(0, 10, 101)[:, None]
        scores, sd = np.exp(-x[:, 0]), x[:, 0].copy()
        region = (x[:, 0] > 5) & (x[:, 0] < 7)
        chosen = select_with_quota(scores, sd, x, 6, 0.3, np.ones(101, bool), 1, region, 2)
        self.assertEqual([r for _, r in chosen], ["score"] * 3 + ["region"] * 2 + ["uncertainty"])
        self.assertTrue(all(region[i] for i, r in chosen if r == "region"))
        self.assertEqual(chosen[-1][0], 100)
        self.assertEqual(len({i for i, _ in chosen}), 6)

    def test_points_in_the_region_count_towards_its_quota(self):
        x = np.linspace(0, 10, 101)[:, None]
        chosen = select_with_quota(np.exp(-x[:, 0]), x[:, 0], x, 4, 0.3, np.ones(101, bool), 0, x[:, 0] < 5, 2)
        self.assertEqual([r for _, r in chosen], ["score"] * 4)


@needs_data
class TestLoop(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.saved = dict(os.environ)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.saved)
        self._tmp.cleanup()

    def learner(self, name="w", slurm=None, limits=None, cmd=STUB, **settings):
        settings = {"batch_size": 4, "seeds": [21, 22], "grid_step": 0.2} | settings
        return RegressionLearner(get_task("pd_volume"), RegressionSettings("pd_volume", **settings), self.tmp / name,
                                 karst_cmd=cmd, workers=8, slurm=slurm, limits=limits or Limits(max_rounds=2))

    def fake_slurm(self) -> SlurmConfig:
        fake = self.tmp / "fake"
        fake.mkdir()
        for name, text in [("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)]:
            (fake / name).write_text(text)
            (fake / name).chmod(0o755)
        os.environ.update(FAKE_SLURM_DIR=str(fake), FAKE_SBATCH_MODE="run")
        return SlurmConfig(REPO / "slurm" / "karst_sim.sbatch", sbatch=f"{sys.executable} {fake / 'sbatch'}",
                           squeue=str(fake / "squeue"))

    def test_import_skips_unfinished_points(self):
        w = self.learner()
        w.initialize()
        points = w.store.value_points("dV")
        self.assertEqual((len(points), set(points["n"])), (42, {10}))
        self.assertFalse(((points["Pe"] < 0.011) & (points["DaII"] > 0.0099)).any())

    def test_local_run_continues_with_a_higher_limit(self):
        self.assertEqual(self.learner(limits=Limits(max_rounds=1)).run().status, "finished")
        w = self.learner(limits=Limits(max_rounds=2))
        self.assertEqual(w.run().status, "finished")
        runs = w.store.runs.query("round > 0")
        self.assertEqual((len(runs), set(runs["status"])), (16, {"labeled"}))
        self.assertFalse(runs.duplicated(["point_id", "seed"]).any())
        self.assertTrue(w.task.in_band(runs.astype({"Pe": float, "DaII": float})).all())
        history = pd.read_csv(w.workdir / "history.csv")
        self.assertEqual(history["round"].tolist(), [0, 1, 2])
        self.assertTrue(history["prediction_error"].iloc[1:].notna().all())

    def test_slurm_arrays_select_the_same_points(self):
        self.learner("a").run()
        cfg = self.fake_slurm()
        for _ in range(5):
            result = self.learner("b", slurm=cfg).run()
            if result.status != "waiting":
                break
        self.assertEqual(result.status, "finished")
        a, b = (self.learner(n).store.runs[["run_id", "point_id", "seed", "dV"]].astype(str) for n in "ab")
        pd.testing.assert_frame_equal(a, b)

    def test_deadline_stops_before_a_round_that_does_not_fit(self):
        soon = Limits(deadline=datetime.now() + timedelta(minutes=30))
        w = self.learner(limits=soon)
        result = w.run(round_time_guess=3600)
        self.assertEqual((result.status, w.state["round"]), ("finished", 0))
        self.assertIn("deadline", result.message)

    def test_slurm_chain_needs_an_end(self):
        with self.assertRaisesRegex(ValueError, "--deadline or --max-rounds"):
            self.learner(slurm=self.fake_slurm(), limits=Limits()).run()

    def test_all_failed_stops_and_retry_repeats_the_round(self):
        with self.assertRaisesRegex(RuntimeError, "every simulation of round 1 failed"):
            self.learner(cmd="false").run()
        w = self.learner()
        points = set(w.store.runs.query("round == 1")["point_id"])
        self.assertEqual(retry_failed(w), 8)
        self.assertEqual(self.learner(limits=Limits(max_rounds=1)).run().status, "finished")
        after = self.learner().store.runs.query("round == 1")
        self.assertEqual((set(after["point_id"]), set(after["status"])), (points, {"labeled"}))

    def test_large_outputs_are_compressed(self):
        script = self.tmp / "big_karst.sh"
        script.write_text(f'#!/bin/bash\n{STUB} "$@" || exit 1\nhead -c 3000000 /dev/zero > pores.out\necho x > q.out\n')
        w = self.learner(cmd=f"bash {script}", limits=Limits(max_rounds=1), batch_size=3, seeds=[21])
        self.assertEqual(w.run().status, "finished")
        run_dir = Path(w.store.runs.query("round == 1")["run_dir"].iloc[0])
        names = {p.name for p in run_dir.iterdir()}
        self.assertLessEqual({"pores.out.gz", "q.out", "time_evolution.out", "DONE"}, names)
        self.assertNotIn("pores.out", names)

    def test_command_line(self):
        base = ["run", "--task", "pd_volume", "--workdir", str(self.tmp / "cli"), "--karst-cmd", STUB]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(run_al.main([*base, "--max-rounds", "1", "--batch-size", "4", "--seeds", "21"]), 0)
            self.assertEqual(run_al.main(["status", str(self.tmp / "cli")]), 0)
        with self.assertRaisesRegex(SystemExit, "--labeler"):
            run_al.main([*base, "--labeler", "csv"])
        with self.assertRaisesRegex(SystemExit, "--deadline"):
            run_al.main(["run", "--task", "pd", "--workdir", str(self.tmp / "c"), "--deadline", "2030-01-01"])


if __name__ == "__main__":
    unittest.main()
