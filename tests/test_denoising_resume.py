"""CPU regression tests for finishing an evaluated local Tabula batch."""

from contextlib import nullcontext
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import experiment_io
import orchestrator
from evaluation.resume import InfrastructureError, SavedStepPool
from generation import gen_workers
from models import model_backend
from problems.denoising import Denoising
from runtime import configuration, gpu_runtime, run_supervisor
from search.sampler import make_sampler
from training.trainers import _initialize_behavior_logprobs, importance_sampling_loss


CONFIG = Path(__file__).resolve().parents[1] / "configs/denoising.yaml"
BLOCK = "```python\ndef magic_denoise(x): return x\n```"


@pytest.fixture
def batch(tmp_path, monkeypatch):
    # The saved run predates KL resets and uses a different batch size from the YAML.
    saved = dict(problem="denoising", dataset="tabula", coder_model_name="openai/gpt-oss-120b",
                 groups_per_step=2, group_size=2, advantage_mode="hinge", context_short=False)
    (tmp_path / "config.json").write_text(json.dumps(saved))
    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", ",".join(map(str, range(200))))
    for key in ("CONFIG_SNAPSHOT", "RUN_FILE", "EVAL_FILE"):
        monkeypatch.delenv("TTT_SUPERVISOR_" + key, raising=False)
    monkeypatch.setenv("TTT_SUPERVISOR_RESTART_FILE", str(tmp_path / "restart"))
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: set(range(200)), raising=False)
    monkeypatch.setattr(os, "sched_setaffinity", lambda *args: None, raising=False)
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--config", str(CONFIG),
                                      "--hardware-profile", "B300_full_ram", "--fused-long-attention",
                                      "--resume", str(tmp_path), "--finish-pending-step"])
    cfg, _ = configuration.load_config()
    assert (cfg.groups_per_step, cfg.group_size, cfg.reset) == (2, 2, False)
    sampler = make_sampler(problem_name="denoising", num_seeds=2, seed_timestep=-1)
    parents = sampler.sample_states(2, step_idx=12)
    experiment_io.save_parent_selections(tmp_path, 12, "PUCTSampler", parents,
                                         sampler.last_picks_info, rollout_config=cfg)
    # Duplicate valid code in two groups. Group 1 finished first and owns the child.
    for index, order in enumerate((3, 1, 0, 2)):
        group, rollout = divmod(index, 2)
        valid = rollout == 0
        meta = dict(step=12, group=group, parent_group=group, rollout=rollout, n_response_tokens=2,
                    status="evaluated", evaluation_order=order, model_name=cfg.coder_model_name,
                    advantage_mode="hinge", reward=5. if valid else 0., valid=valid, parsed=True,
                    ran=valid, raw_score=.2 if valid else None, poisson=.03 if valid else None,
                    failure_kind="" if valid else "timeout", msg="ok" if valid else "Timeout",
                    sandbox_stdout=f"original {index}", output_format_issue=None)
        if valid:
            meta.update(mse=.2, mse_normalized=.5, poisson_normalized=.98)
        experiment_io.save_rollout_artifacts(
            tmp_path, 12, group, rollout, BLOCK, prompt_text=f"prompt {group}",
            response_token_ids=[10 + index, 99], behavior_logprobs=[-1., -2. - index],
            pending_meta=meta)
    return cfg, sampler, parents


@pytest.mark.parametrize("fault", ["pending", "missing", "corrupt", "length", "order", "reward"])
def test_incomplete_batch_is_preserved(tmp_path, batch, fault):
    cfg, _, _ = batch
    base = tmp_path / "step12/step12_group00_rollout000"
    path = base.with_suffix(".meta.json")
    behavior = base.with_suffix(".behavior_logprobs.zlib")
    if fault == "missing":
        behavior.unlink()
    elif fault == "corrupt":
        behavior.write_bytes(b"broken")
    elif fault == "length":
        experiment_io.save_rollout_logprobs(behavior, [-1.])
    else:
        meta = json.loads(path.read_text())
        meta.update({"pending": {"status": "evaluation_pending"}, "order": {"evaluation_order": 0},
                     "reward": {"reward": float("nan")}}[fault])
        path.write_text(json.dumps(meta))
    before = path.read_bytes()
    with pytest.raises(InfrastructureError):
        with SavedStepPool(tmp_path, 12, cfg):
            pytest.fail("incomplete batch passed validation")
    assert path.read_bytes() == before


@pytest.mark.parametrize("pending", [False, True])
def test_finish_and_retry_from_checkpoint(tmp_path, monkeypatch, batch, pending):
    cfg, sampler, parents = batch
    model = torch.nn.Linear(1, 1, bias=False)
    model.device = "cpu"
    learner = tmp_path / "adapter_step011"
    learner.mkdir()
    optimizer = torch.optim.AdamW(model.parameters())
    model.weight.sum().backward()
    optimizer.step()
    optimizer.zero_grad()
    orchestrator._save_training_checkpoint(tmp_path, 12, learner, sampler, optimizer, hinge_frontier=4.)
    directory = tmp_path / "step12"
    inputs = {p: p.read_bytes() for p in directory.iterdir() if not p.name.endswith(".meta.json")}
    evaluations = []
    if pending:
        monkeypatch.setattr(sys, "argv", [arg.replace("--finish-pending-step", "--resume-pending-evaluations")
                                          for arg in sys.argv])
        path = directory / 'step12_group00_rollout000.meta.json'
        original = json.loads(path.read_text())
        path.write_text(json.dumps(dict(original, status='evaluation_pending')))
        from threading import Event
        from concurrent.futures import ThreadPoolExecutor
        from evaluation.resume import saved_denoising_result
        scoring = Event()

        def evaluation_pool(*args, **kwargs):
            assert args[2] == 1
            def evaluate(text, parent, **options):
                evaluations.append(text)
                assert scoring.wait(5), 'Missing evaluation did not overlap reference scoring'
                return saved_denoising_result(original, BLOCK)
            return ThreadPoolExecutor(max_workers=1), evaluate, dict(
                evaluation_workers=1, evaluation_isolated=True,
                evaluation_cpu_count=1, evaluation_processes_per_cpu=1)

        from evaluation import python_environment
        monkeypatch.setattr(python_environment, 'check_evaluation_environment',
                            lambda *args: dict(python='test', prefix='test'))

    class Tokenizer:
        def encode(self, text, **kwargs):
            assert text == "<|return|>"
            return [99]

        def decode(self, ids):
            return BLOCK

        def __call__(self, text, **kwargs):
            ids = [100 + int(text.split()[-1])]
            return SimpleNamespace(input_ids=torch.tensor([ids]) if kwargs else ids)

    def forbidden(*args, **kwargs):
        pytest.fail("recovery attempted generation, evaluation or a fresh prompt")

    for method in ("compute_reward", "build_prompt", "seed_states"):
        monkeypatch.setattr(Denoising, method, forbidden)
    monkeypatch.setattr(orchestrator, "_evaluation_pool", evaluation_pool if pending else forbidden)
    monkeypatch.setattr(orchestrator, "_pin_training_process", Mock())
    monkeypatch.setattr(orchestrator, "_install_console_timestamps", Mock())
    monkeypatch.setattr(orchestrator, "_install_terminal_log", Mock())
    monkeypatch.setattr(orchestrator, "bind_setting_log", Mock())
    monkeypatch.setattr(experiment_io, "StepPlotter", Mock())
    monkeypatch.setattr(model_backend, "load_backend", Mock(return_value=SimpleNamespace(
        load=lambda: (model, Tokenizer()))))
    monkeypatch.setattr(orchestrator, "_load_adapter", Mock())
    model.save_pretrained = lambda path: Path(path).mkdir(exist_ok=True)

    def score(pairs, *, adapter_path, require_complete, **kwargs):
        assert adapter_path is None and require_complete
        assert pairs == [([100 + i // 2], [10 + i, 99]) for i in range(4)]
        if pending:
            scoring.set()
        return [[-2., -3.]] * 4

    pool = Mock(sequential=True, iter_group_jobs=forbidden, score_token_logprobs=Mock(side_effect=score))
    monkeypatch.setattr(gen_workers, "PhasedVLLMGenerationPool", Mock(return_value=pool))
    trainer = Mock()
    trainer.loading_replicas.side_effect = nullcontext
    monkeypatch.setattr(orchestrator, "ProcessDistributedTrainer", Mock(return_value=trainer))

    # A failed update must leave the evaluated batch usable for a second launch.
    trainer.train_policy.side_effect = RuntimeError("training interrupted")
    with pytest.raises(RuntimeError, match="training interrupted"):
        orchestrator.main()
    assert orchestrator._load_training_checkpoint(tmp_path)["next_step"] == 12
    assert not (tmp_path / "restart").exists()

    def train(examples, settings, step):
        assert step == 12 and len(examples) == 4
        assert not _initialize_behavior_logprobs(examples)
        opt = trainer.finish_startup.call_args.args[-1]
        assert opt.state[model.weight]["step"].item() == 1
        for i, example in enumerate(examples):
            assert example["behavior_logprobs"].tolist() == [-1., -2. - i]
            assert example["reference_logprobs"].tolist() == [-2., -3.]
            assert example["advantage"] > 0 if i % 2 == 0 else example["advantage"] < 0
            current = example["behavior_logprobs"] + model.weight.reshape(())
            loss, _ = importance_sampling_loss(current, example, settings.kl_penalty_coef)
            loss.backward()
        opt.step()
        return {"fast_trained_examples_per_gpu": [len(examples)]}

    trainer.train_policy.side_effect = train
    orchestrator.main()
    assert pool.score_token_logprobs.call_count == 2
    assert len(evaluations) == (1 if pending else 0)
    orchestrator._load_adapter.assert_called_with(model, learner)
    checkpoint = orchestrator._load_training_checkpoint(tmp_path)
    assert checkpoint["next_step"] == 13 and checkpoint["adapter_dir"] == "adapter_step012"
    assert checkpoint["optimizer"]["state"][0]["step"].item() == 2
    assert checkpoint["hinge_frontier"] == 5.
    archive = checkpoint["sampler"]
    assert archive["T"] == 4 and archive["n"] == {parent.id: 2 for parent in parents}
    child, = [s for s in archive["states"] if not s["is_seed"]]
    assert child["parents"][0]["id"] == parents[1].id
    assert child["code"] == BLOCK and child["observation"] == "original 2"
    assert child["poisson"] == .03
    meta = json.loads((directory / "step12_group01_rollout000.meta.json").read_text())
    assert meta["evaluation_order"] == 0 and meta["poisson_normalized"] == .98
    assert meta["node_id"] == child["id"]
    summary = json.loads((directory / "step12.summary.json").read_text())
    assert summary["evaluation_workers"] == 0 and summary["planned_rollouts"] == 4
    assert summary["hinge_frontier_before"] == 4. and summary["valid_fraction"] == .5
    assert (tmp_path / "restart").read_text() == run_supervisor.NEXT_STEP_RESTART
    assert not (tmp_path / "_restarted_steps").exists()
    assert all(p.read_bytes() == data for p, data in inputs.items())


def test_recovery_resources_and_next_batch(tmp_path, monkeypatch, batch):
    launch = CONFIG.parent.parent / 'run-commands/rna/resume-step16.yaml'
    saved = json.loads((tmp_path / 'config.json').read_text())
    saved.update(available_gpu_ids='0,1,2,3', training_gpu_ids='0,1,2,3',
                 gpu_ids='0,1,2,3', num_gpus=4, num_training_gpus=4,
                 budget_s=2950, sandbox_timeout_s=3000, local_eval_workers=60,
                 max_buffer_size=1000, topk_children_per_parent=2)
    (tmp_path / 'config.json').write_text(json.dumps(saved))
    # The real B300 batch predates the default YAML's 3000-entry archive.
    # Its revision records the original archive contract, even though all
    # prompts and responses have already been persisted.
    parents_path = tmp_path / 'step12/step12.parents.json'
    parents = json.loads(parents_path.read_text())
    original_revision = '6c40e82dab9d5de7416ac873ad5cd3106084aaed-archive-puct-1000-2'
    parents['rollout_config']['rollout_prompt_revision'] = original_revision
    parents_path.write_text(json.dumps(parents))
    pending_path = tmp_path / 'step12/step12_group00_rollout000.meta.json'
    pending = json.loads(pending_path.read_text())
    pending['status'] = 'evaluation_pending'
    pending_path.write_text(json.dumps(pending))
    monkeypatch.setenv('AVAILABLE_GPUS', '7')
    args = ['orchestrator.py', '--config', str(launch), '--resume', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', args + ['--resume-pending-evaluations'])
    cfg, merged = configuration.load_config()
    assert (cfg.groups_per_step, cfg.group_size) == (2, 2)  # preserve generated batch
    assert merged['_finish_pending_step'] and merged['_resume_pending_evaluations']
    assert (cfg.budget_s, cfg.sandbox_timeout_s, cfg.local_eval_workers) == (2500, 2550, 50)
    assert cfg.gpu_ids == cfg.training_gpu_ids == '7'
    assert cfg.num_gpus == cfg.num_training_gpus == 1
    assert cfg.max_buffer_size == 1000 and cfg.topk_children_per_parent == 2
    assert cfg.rollout_prompt_revision == original_revision
    with SavedStepPool(tmp_path, 12, cfg, allow_pending=True) as recovery:
        assert len(recovery.rows) == 4 and recovery.pending_count == 1
    monkeypatch.setattr(sys, 'argv', args)
    cfg, _ = configuration.load_config()
    assert (cfg.groups_per_step, cfg.group_size) == (7, 80)
    assert (cfg.budget_s, cfg.sandbox_timeout_s, cfg.local_eval_workers) == (2500, 2550, 50)
    assert cfg.rollout_prompt_revision == original_revision


def test_recovery_flag_removed_after_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, 'argv', ['orchestrator.py', '--resume-pending-evaluations',
                                     '--resume', str(tmp_path)])
    def execvpe(executable, args, env):
        assert '--resume-pending-evaluations' not in args
        assert env['TTT_SUPERVISOR_CONTINUE_STEP'] == '0'
    monkeypatch.setattr(os, 'execvpe', execvpe)
    run_supervisor.restart_training(tmp_path, continue_step=False)
