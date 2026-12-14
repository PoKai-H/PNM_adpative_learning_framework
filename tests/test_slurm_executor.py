"""--executor slurm: simulations as one job array per round, the controller stops and resumes.

A fake sbatch runs the array tasks right away through slurm/karst_sim.sbatch (or leaves them queued),
a fake squeue reports whether the job is still active. The replay through this path must match the
CSV-only run exactly, like the local executor does.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from helpers import REPO, replay_learner

from pnm_al.compare import compare_workdirs
from pnm_al.runner import SlurmConfig

FAKE_SBATCH = r'''#!/usr/bin/env python3
"""Fake sbatch: FAKE_SBATCH_MODE = run (run every array task now) | queue (run nothing) | skip0 (all but task 0)."""
import os, subprocess, sys
from pathlib import Path
state = Path(os.environ["FAKE_SLURM_DIR"])
counter = state / "next_id"
job = int(counter.read_text()) if counter.exists() else 1000
counter.write_text(str(job + 1))
with open(state / "calls.txt", "a") as f:
    f.write(" ".join(sys.argv[1:]) + "\n")
args = [a for a in sys.argv[1:] if not a.startswith("-")]
array = next(a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--array="))
last = int(array.split("%")[0].split("-")[1])
mode = os.environ.get("FAKE_SBATCH_MODE", "run")
if mode != "queue":
    for task in range(last + 1):
        if mode == "skip0" and task == 0:
            continue
        env = dict(os.environ, SLURM_ARRAY_TASK_ID=str(task), SLURM_ARRAY_JOB_ID=str(job))
        subprocess.run(["bash", args[0], args[1]], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(job)
'''

FAKE_SQUEUE = '''#!/bin/bash
# fake squeue: the job is active while FAKE_SLURM_DIR/active contains its id
grep -qx "$3" "$FAKE_SLURM_DIR/active" 2>/dev/null && echo "$3"
exit 0
'''


class TestSlurmExecutor(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fake = self.tmp / "fake_slurm"
        self.fake.mkdir()
        for name, text in [("sbatch", FAKE_SBATCH), ("squeue", FAKE_SQUEUE)]:
            (self.fake / name).write_text(text)
            (self.fake / name).chmod(0o755)
        self.cfg = SlurmConfig(REPO / "slurm" / "karst_sim.sbatch", max_parallel=8,
                               sbatch=f"{sys.executable} {self.fake / 'sbatch'}", squeue=str(self.fake / "squeue"))
        self.saved = {k: os.environ.get(k) for k in ("FAKE_SLURM_DIR", "FAKE_SBATCH_MODE")}
        os.environ["FAKE_SLURM_DIR"] = str(self.fake)
        os.environ["FAKE_SBATCH_MODE"] = "run"

    def tearDown(self):
        for k, v in self.saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        self._tmp.cleanup()

    def calls(self) -> list[str]:
        path = self.fake / "calls.txt"
        return path.read_text().splitlines() if path.exists() else []

    def drive(self, workdir: Path, max_steps: int = 20):
        """What the controller chain does: run until finished, one job array per step."""
        for _ in range(max_steps):
            result = replay_learner(workdir, slurm=self.cfg).run()
            if result.status != "waiting":
                return result
        self.fail("did not finish")

    def test_replay_through_job_arrays_matches_csv_only(self):
        a, b = self.tmp / "A", self.tmp / "B"
        self.assertEqual(replay_learner(a, simulator="lookup").run().status, "finished")
        self.assertEqual(self.drive(b).status, "finished")
        comparison = compare_workdirs(a, b)
        self.assertTrue(comparison.identical, comparison.report())
        calls = self.calls()
        self.assertEqual(len(calls), 3)                                  # one array per round
        self.assertIn("--array=0-7%8", calls[0])                         # 4 points x 2 seeds
        self.assertIn("--parsable", calls[0])
        runs = replay_learner(b, slurm=self.cfg).store.runs
        sims = runs[runs["round"].astype(int) > 0]
        self.assertTrue((sims["status"] == "labeled").all())
        self.assertTrue((sims["runtime_s"].astype(str) != "").all())     # runtime from the DONE marker

    def test_active_job_is_waited_for_not_resubmitted(self):
        os.environ["FAKE_SBATCH_MODE"] = "queue"
        b = self.tmp / "B"
        first = replay_learner(b, slurm=self.cfg).run()
        self.assertEqual(first.status, "waiting")
        self.assertIn("submitted 8 simulations", first.message)
        job = (b / "sim_job_id").read_text().strip()
        (self.fake / "active").write_text(job + "\n")
        second = replay_learner(b, slurm=self.cfg).run()
        self.assertEqual(second.status, "waiting")
        self.assertIn(f"waiting for simulation job {job}", second.message)
        self.assertEqual(len(self.calls()), 1)
        status = replay_learner(b, slurm=self.cfg).summary()
        self.assertIn(f"simulation job: {job}", status)

    def test_job_ending_without_marker_fails_those_runs(self):
        os.environ["FAKE_SBATCH_MODE"] = "skip0"                          # task 0 "hit the time limit"
        b = self.tmp / "B"
        self.assertEqual(replay_learner(b, slurm=self.cfg).run().status, "waiting")
        os.environ["FAKE_SBATCH_MODE"] = "run"
        self.drive(b)
        runs = replay_learner(b, slurm=self.cfg).store.runs
        failed = runs[runs["status"] == "failed"]
        self.assertEqual(len(failed), 1)
        self.assertIn("ended without DONE/FAILED", failed["warnings"].iloc[0])
        self.assertEqual(failed["run_id"].iloc[0], "r001_p0000_s21")


class TestScriptSyntax(unittest.TestCase):
    def test_shell_scripts_parse(self):
        for script in ("tools/smoke_test.sh", "tools/interactive_test.sh", "slurm/al_controller.sbatch", "slurm/karst_sim.sbatch"):
            self.assertEqual(subprocess.run(["bash", "-n", str(REPO / script)]).returncode, 0, script)


class TestCommandLine(unittest.TestCase):
    def test_sim_sbatch_args_may_start_with_a_dash(self):
        import run_al
        for argv in (["--sim-sbatch-args", "-p msismall --time=01:00:00"],
                     ["--sim-sbatch-args=-p msismall --time=01:00:00"]):
            self.assertEqual(run_al._join_option_values(["run", *argv, "--task", "pd"]),
                             ["run", "--sim-sbatch-args=-p msismall --time=01:00:00", "--task", "pd"])


class TestControllerScript(unittest.TestCase):
    def run_controller(self, code: int, extra_env: dict | None = None):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            calls = tmp / "sbatch_calls.txt"
            fake_sbatch = tmp / "sbatch"
            fake_sbatch.write_text(f'#!/bin/bash\necho "account=${{SBATCH_ACCOUNT:-}} $@" >> {calls}\n')
            fake_sbatch.chmod(0o755)
            (tmp / "w").mkdir()
            (tmp / "w" / "sim_job_id").write_text("4242\n")
            fake_python = tmp / "python"
            fake_python.write_text(f'#!/bin/bash\necho "$@" > {tmp / "py_args.txt"}\nexit {code}\n')
            fake_python.chmod(0o755)
            env = {"PATH": "/usr/bin:/bin", "PYTHON": str(fake_python), "SBATCH": str(fake_sbatch),
                   "SLURM_SUBMIT_DIR": str(tmp), **(extra_env or {})}
            out = subprocess.run(["bash", str(REPO / "slurm" / "al_controller.sbatch"), "--task", "pd",
                                  "--workdir", "w"], env=env, capture_output=True, text=True)
            return (out.returncode, calls.read_text() if calls.exists() else "",
                    (tmp / "py_args.txt").read_text())

    def test_chains_on_the_simulation_job(self):
        rc, calls, py_args = self.run_controller(4)
        self.assertEqual(rc, 0)
        self.assertIn("--dependency=afterany:4242", calls)
        self.assertIn("slurm/al_controller.sbatch --task pd --workdir w", calls)
        self.assertIn("run --executor slurm --task pd --workdir w", py_args)

    def test_resubmits_keep_the_account(self):
        _, calls, _ = self.run_controller(4, {"SLURM_JOB_ACCOUNT": "adeshwal"})
        self.assertIn("account=adeshwal --export=ALL --dependency=afterany:4242", calls)
        _, calls, _ = self.run_controller(4, {"SLURM_JOB_ACCOUNT": "adeshwal", "SBATCH_ACCOUNT": "other"})
        self.assertIn("account=other ", calls)

    def test_stops_when_finished_or_failed(self):
        self.assertEqual(self.run_controller(0)[:2], (0, ""))
        rc, calls, _ = self.run_controller(1)
        self.assertEqual((rc, calls), (1, ""))

    def test_checkpoint_resubmits_without_dependency(self):
        rc, calls, _ = self.run_controller(3)
        self.assertEqual(rc, 0)
        self.assertNotIn("--dependency", calls)
        self.assertIn("--task pd --workdir w", calls)


if __name__ == "__main__":
    unittest.main()
