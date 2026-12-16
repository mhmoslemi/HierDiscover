"""CPU-only checks for the AC2 recovery launcher; no generated programs run."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ac2_recovery", Path(__file__).with_name("rewind-step10.py"))
recovery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recovery)

from search.sampler import PUCTSampler, State


def fixture(run):
    cfg = dict(problem="ac2", advantage_mode="hinge", parent_selection="puct", reset=False,
               puct_c=1.0, max_buffer_size=1000, topk_children_per_parent=2)
    recovery.write_json(run / "config.json", cfg)
    sampler = PUCTSampler(num_seeds=1, problem_name="ac2", topk_children=2, seed_timestep=-1)
    seed = sampler._states[0]
    seed.raw_score = seed.value = 0.66
    seed.construction = [1.0, 1.0]
    seed.code = "def construct_function(): return [1.0, 1.0]"
    sampler._record_raw_states([seed])
    for step in range(12):
        directory = run / f"step{step:02d}"
        directory.mkdir()
        parent = sampler.sample_states(1, step_idx=step)[0]
        info = sampler.last_picks_info[0]
        parent_row = dict(group=0, parent_id=parent.id, parent_timestep=parent.timestep,
                          parent_is_seed=parent.is_seed, ancestor_ids=[p["id"] for p in parent.parents],
                          parent_reward=parent.value, parent_raw_score=parent.raw_score,
                          visit_count=info["n"], q_value=info["Q"], prior=info["P"])
        if parent.is_seed:
            parent_row["seed_construction"] = parent.construction
        recovery.write_json(directory / f"step{step:02d}.parents.json",
                            dict(step=step, sampler_type="PUCTSampler", parents=[parent_row]))
        value = 0.70 + step * 0.01
        child = State.make(timestep=step, value=value, raw_score=value,
                           construction=[float(step + 2), 1.0], construction_length=2,
                           code=f"def construct_function(): return [{step + 2}.0, 1.0]")
        sampler.record_expansion(parent, count=2)
        sampler.update([(child, parent)])
        rows = [dict(group=0, rollout=0, valid=True, reward=value, raw_score=value),
                dict(group=0, rollout=1, valid=False, reward=0.0, raw_score=None)]
        for row in rows:
            stem = f"step{step:02d}_group00_rollout{row['rollout']:03d}"
            meta = dict(row, step=step, parent_id=parent.id, parent_raw_score=parent.raw_score,
                        node_id=child.id if row["valid"] else f"failed-{step}", context_short=True,
                        construction=child.construction if row["valid"] else None,
                        construction_length=2 if row["valid"] else 0)
            recovery.write_json(directory / f"{stem}.meta.json", meta)
            (directory / f"{stem}.txt").write_text(f"```python\n{child.code}\n```\n")
        summary = dict(step=step, completed=True, next_step=step + 1,
                       groups_per_step=1, group_size=2, planned_rollouts=2,
                       archive_size=sampler.archive_size(), advantage_plot_rollouts=rows,
                       hinge_frontier_after=value, step_best_raw_score=value,
                       best_seen_raw_score=value, best_seen_step=step)
        recovery.write_json(directory / f"step{step:02d}.summary.json", summary)
        recovery.write_json(directory / f"step{step:02d}.best.json",
                            dict(completed_step=step, raw_score=value, state_id=child.id))
    adapter = run / "adapter_step011"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"trained through step 11")
    torch.save(dict(version=2, next_step=12, adapter_dir=adapter.name,
                    optimizer=dict(state={0: {"step": torch.tensor(12), "exp_avg": torch.tensor([3.5])}}, param_groups=[]),
                    sampler=sampler.state_dict(), hinge_frontier=value), run / "training_state.pt")
    (run / "result.txt").write_text("later results\n")
    (run / "search_tree.json").write_text("later tree\n")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ac2-rewind-test-")
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        fixture(self.run)
        self.output = redirect_stdout(io.StringIO())
        self.output.__enter__()
        self.addCleanup(self.output.__exit__, None, None, None)

    def load(self):
        return torch.load(self.run / "training_state.pt", map_location="cpu", weights_only=False)

    def test_check_is_read_only(self):
        before = {str(p.relative_to(self.run)): p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        recovery.prepare(self.run, check_only=True)
        after = {str(p.relative_to(self.run)): p.read_bytes() for p in self.run.rglob("*") if p.is_file()}
        self.assertEqual(before, after)

    def test_prepare_keeps_learner_and_rewinds_search_and_tree(self):
        original = self.load()
        recovery.prepare(self.run)
        saved = self.load()
        self.assertEqual(saved["next_step"], 10)
        self.assertEqual(saved["adapter_dir"], "adapter_initial")
        self.assertTrue(torch.equal(saved["optimizer"]["state"][0]["step"], original["optimizer"]["state"][0]["step"]))
        self.assertTrue(torch.equal(saved["optimizer"]["state"][0]["exp_avg"], original["optimizer"]["state"][0]["exp_avg"]))
        self.assertEqual((self.run / "adapter_initial/adapter_model.safetensors").read_bytes(), b"trained through step 11")
        self.assertEqual(saved["sampler"]["T"], 20)
        self.assertEqual(len(saved["sampler"]["states"]), 11)
        self.assertTrue(all(s["timestep"] <= 9 for s in saved["sampler"]["states"]))
        self.assertAlmostEqual(saved["hinge_frontier"], 0.79)
        self.assertFalse((self.run / "step10").exists())
        receipt = recovery.read_json(self.run / recovery.RECEIPT)
        self.assertEqual(receipt["source_next_step"], 12)
        self.assertTrue((Path(receipt["backup"]) / "step11").exists())
        backup = torch.load(Path(receipt["backup"]) / "training_state.pt", weights_only=False)
        self.assertEqual(backup["next_step"], 12)
        tree = recovery.read_json(self.run / "search_tree.json")
        self.assertEqual(tree["updated_through_step"], 9)
        self.assertEqual(len(tree["nodes"]), 21)
        self.assertEqual(len((self.run / "result.txt").read_text().splitlines()), 10)

    def test_repeat_launch_does_not_rewind_again(self):
        recovery.prepare(self.run)
        saved = self.load()
        saved["next_step"] = 11
        torch.save(saved, self.run / "training_state.pt")
        before = (self.run / "training_state.pt").read_bytes()
        recovery.prepare(self.run)
        self.assertEqual(before, (self.run / "training_state.pt").read_bytes())
        self.assertEqual(len(list((self.run / "_rewind_step10").iterdir())), 1)

    def test_missing_old_archive_state_is_rejected(self):
        saved = self.load()
        saved["sampler"]["states"] = [s for s in saved["sampler"]["states"] if s["timestep"] != 0]
        torch.save(saved, self.run / "training_state.pt")
        with self.assertRaisesRegex(ValueError, "no longer complete"):
            recovery.prepare(self.run)
        self.assertTrue((self.run / "step11").exists())

    def test_active_run_is_rejected(self):
        with recovery.stopped_run(self.run):
            with self.assertRaisesRegex(RuntimeError, "still active"):
                with recovery.stopped_run(self.run):
                    self.fail("lock was not enforced")

    def test_failed_install_rolls_back(self):
        original = (self.run / "training_state.pt").read_bytes()
        rename = Path.rename

        def fail_checkpoint_install(path, destination):
            if path.name == "training_state.pt" and path.parent.name.startswith(".ac2-rewind-stage-"):
                raise OSError("simulated failed installation")
            return rename(path, destination)

        with mock.patch.object(Path, "rename", fail_checkpoint_install):
            with self.assertRaisesRegex(OSError, "simulated"):
                recovery.prepare(self.run)
        self.assertEqual((self.run / "training_state.pt").read_bytes(), original)
        self.assertTrue((self.run / "step11").exists())
        self.assertTrue((self.run / "adapter_step011").exists())
        self.assertEqual((self.run / "search_tree.json").read_text(), "later tree\n")
        self.assertFalse((self.run / recovery.PENDING).exists())
        self.assertFalse((self.run / recovery.RECEIPT).exists())


if __name__ == "__main__":
    unittest.main()
