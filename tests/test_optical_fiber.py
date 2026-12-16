"""Optical candidates use the shared evaluation, archive, and training path."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from config_validation import validate_problem_config
from evaluation import optical_fiber as evaluator
from evaluation.execution import decode_output, encode_output, execute_without_scoring, score_remote_execution
from evaluation.nibi import source_bundle
from evaluation.nibi_worker import digest
from problems.base import ParentContext, RewardResult
from problems.registry import get_problem
from prompts.task import optical_fiber as task
from search.sampler import make_sampler


ROOT = Path(__file__).resolve().parents[1]


# Replace only the expensive eigensolve in a private deployment. Geometry
# generation/validation, band scheduling, mode selection, SSL, scoring and the
# main pipeline all run normally, including their subprocess boundaries.
MODE_JOB = '''import json, math, sys
job = json.load(open(sys.argv[1]))
w = job["wavelength_nm"]
loss = 1.0 + job["fiber"]["outer_radius"] - 40.0
conversion = 2 * math.pi / (w * 1e-9) * (20 / math.log(10)) * 1000
modes = [{"mode_index": i, "neff_real": neff, "neff_imag": alpha/conversion,
          "surface_overlap_um_inv": overlap, "core_fraction": .95}
         for i, neff, alpha, overlap in [(0,.9997,loss,.001), (1,.9993,100,.002)]]
json.dump({"kind":"center", "wavelength_nm":w, "modes":modes,
           "tracked_mode_index":0, "wall_s":.01,
           "adaptive":{"iterations":1,"converged":True,"note":"fixture eigensolve",
                       "final_dofs":100,"loss_trajectory_dB_km":[loss]}}, open(sys.argv[2],"w"))
print("fixture eigensolve", w)
'''


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    for dependency in ("shapely", "skfem", "gmsh", "meshio"):
        pytest.importorskip(dependency)
    worker = tmp_path / "worker"
    files = source_bundle()
    for name, content in files.items():
        path = worker / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    job = worker / evaluator.OPTICAL_PATH / "tasks/_hcf-task-localFEM-template/seed/_fem/job.py"
    job.write_text(MODE_JOB)
    monkeypatch.setattr(evaluator, "ROOT", worker)
    return worker


def response(code=task.GEOMETRY_API):
    return f"A fiber design.\n```python\n{code}\n```"


def config():
    return yaml.safe_load((ROOT / "configs/optical_fiber.yaml").read_text())


def test_optical_task_is_available_to_the_pipeline():
    problem = get_problem("optical_fiber", {"num_seed_states": 2})
    prompt = problem.build_prompt(ParentContext(raw_score=-4.0))[0]["content"]
    assert "DiscoveredTopology" in prompt
    assert "1530 nm and 1570 nm" in prompt
    assert "lower is better" in prompt
    assert len(problem.seed_states()) == 2
    assert all(seed.raw_score is None for seed in problem.seed_states())


def test_optical_preset_uses_the_normal_config_contract():
    data = config()
    validate_problem_config(data)
    assert data["evaluation"] == {"local": True, "nibi": [], "vulcan": []}
    validate_problem_config({**data, "evaluation": {"local": False, "nibi": [123], "vulcan": []}})


def test_scores_are_measured_and_order_archive_rewards():
    problem = get_problem("optical_fiber", {})
    def result(loss, homer):
        metrics = {f"band_{label}_{name}": value for label in ("1530", "1570")
                   for name, value in (("loss_dB_km", loss), ("hom_extinction_ratio_dB", homer))}
        return problem.score({"ok": True, "metrics": metrics}, "")
    perfect, good, worse = result(.01, 30), result(1, 5), result(100, 0)
    assert perfect.raw_score == pytest.approx(-19.9)
    assert perfect.reward == pytest.approx(1)
    assert perfect.reward > good.reward > worse.reward > problem.fail_score
    missing = problem.score({"ok": True, "metrics": {}}, "Final Validation Score: -19.9")
    assert not missing.valid and missing.reward == problem.fail_score


def test_generated_program_runs_and_cannot_supply_its_own_metrics(deployment):
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    code = task.GEOMETRY_API + '\nprint("Final Validation Score: -19.9")\n'
    result = problem.compute_reward(response(code), ParentContext(), 60)
    assert result.valid, result.msg + "\n" + result.stdout
    expected = []
    for wavelength in (1530, 1570):
        ssl = 100 * (1550 / wavelength)**2.5 * .001
        expected.append((1 + ssl, 10 * math.log10((100 + 2*ssl) / (1 + ssl))))
    raw = max(pair[0] for pair in expected) - min(pair[1] for pair in expected)
    assert result.raw_score == pytest.approx(raw)
    assert result.raw_score != task.TARGET
    assert result.code == code.strip()
    assert result.geometry["outer_radius"] == 40.0
    assert len(result.geometry["elements"]) == 7
    assert "band_1530" in result.stdout and "band_1570" in result.stdout


def test_invalid_geometry_is_rejected_before_physics(deployment):
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    result = problem.compute_reward(response(task.GEOMETRY_API.replace("outer_radius=40.0", "outer_radius=1.0")),
                                    ParentContext(), 60)
    assert not result.valid
    assert result.failure_kind == "constraint"
    assert "fixture eigensolve" not in result.stdout


def test_generated_code_failure_and_timeout_use_failure_reward(deployment):
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    bad = problem.compute_reward(response("raise ValueError('broken candidate')"), ParentContext(), 60)
    assert not bad.valid and bad.failure_kind == "code" and bad.reward == problem.fail_score
    timed = problem.compute_reward(response("while True: pass"), ParentContext(), 3)
    assert not timed.valid and timed.failure_kind == "timeout"


def test_candidate_must_implement_the_geometry_class_contract(deployment):
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    code = task.GEOMETRY_API + "\nDiscoveredTopology.to_params = None\n"
    result = problem.compute_reward(response(code), ParentContext(), 60)
    assert not result.valid and result.failure_kind == "code"
    assert "fixture eigensolve" not in result.stdout


def test_candidate_relative_writes_stay_in_its_sandbox(deployment, tmp_path, monkeypatch):
    controller = tmp_path / "controller"
    controller.mkdir()
    monkeypatch.chdir(controller)
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    code = task.GEOMETRY_API + '\nopen("candidate-marker", "w").write("candidate")\n'
    result = problem.compute_reward(response(code), ParentContext(), 60)
    assert result.valid, result.msg
    assert not (controller / "candidate-marker").exists()


def test_concurrent_evaluations_do_not_change_controller_or_share_files(deployment, monkeypatch):
    monkeypatch.setenv("HCF_WAVELENGTHS_NM", "1015,1550")
    monkeypatch.setenv("HCF_DISP_N_POINTS", "5")
    before = Path.cwd()
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(problem.compute_reward, response(task.GEOMETRY_API.replace(
            "outer_radius=40.0", f"outer_radius={radius}")), ParentContext(), 60)
            for radius in (40.0, 41.0)]
        first, second = [future.result() for future in futures]
    assert first.valid and second.valid, (first.msg, second.msg)
    assert first.raw_score < second.raw_score
    assert first.reward > second.reward
    assert Path.cwd() == before
    assert os.environ["HCF_WAVELENGTHS_NM"] == "1015,1550"
    assert not (before / "tmp/past_runs.jsonl").exists()


def test_remote_execution_transports_metrics_and_scores_locally(deployment):
    problem = get_problem("optical_fiber", {"sandbox_timeout_s": 60})
    execution, output = execute_without_scoring(problem, response(), ParentContext(), 60)
    assert execution.ran, execution.msg
    transported = decode_output(json.loads(json.dumps(encode_output(output))))
    result = score_remote_execution(problem, execution, transported)
    assert result.valid and result.reward > 0
    assert result.geometry["outer_radius"] == 40.0
    assert "band_1530" in result.stdout and "band_1570" in result.stdout


def test_deployed_worker_executes_an_optical_request(deployment, tmp_path):
    assert not (deployment / "figures").exists()
    directory = tmp_path / "remote-task"
    directory.mkdir()
    payload = {"config": {"problem": "optical_fiber", "eval_cpus": 1,
                           "sandbox_timeout_s": 60, "eval_memory_mb": 20480},
               "response": response(), "parent": asdict(ParentContext()), "final_answer": None}
    (directory / "request.json").write_text(json.dumps({
        "id": "step0-group0-rollout0", "allocation": "123",
        "payload": payload, "digest": digest(payload)}))
    completed = subprocess.run(
        [sys.executable, "-B", "-m", "evaluation.nibi_worker", "evaluate", str(directory)],
        cwd=deployment, capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    outcome = json.loads((directory / "outcome.json").read_text())
    execution = RewardResult(**outcome["result"])
    problem = get_problem("optical_fiber", {})
    result = score_remote_execution(problem, execution, decode_output(outcome["output"]))
    assert result.valid, result.msg
    assert result.raw_score < 0 and result.reward > 0
    assert len(result.geometry["elements"]) == 7


def test_plot_materials_preserve_ring_holes_and_paint_order():
    from analysis.plot_optical_fiber import _material_map
    from shapely.geometry import Point

    geometry = {"outer_radius": 10, "cladding_material": "glass", "elements": [
        {"type": "Circle", "cx": 0, "cy": 0, "r": 8, "material": "air"},
        {"type": "Ring", "cx": 0, "cy": 0, "r_inner": 3, "r_outer": 4, "material": "glass"},
        {"type": "Polygon", "vertices": [[0, -5], [5, -5], [5, 5], [0, 5]], "material": "air"},
    ]}
    _, _, glass = _material_map(geometry)
    assert not glass.contains(Point(0, 0))
    assert not glass.contains(Point(3.5, 0))
    assert glass.contains(Point(-3.5, 0))
    assert glass.contains(Point(9, 0))


def test_plot_uses_the_best_snapshot_even_when_a_later_rollout_is_worse(tmp_path, monkeypatch):
    from analysis import plot_optical_fiber
    from experiment_io import save_best_state_snapshot

    (tmp_path / "config.json").write_text(json.dumps({"problem": "optical_fiber"}))
    geometry = evaluator.generate_geometry(task.GEOMETRY_API)
    state = SimpleNamespace(id="winner", timestep=0, raw_score=-4.0, value=.1,
                            code="raise RuntimeError('plotting must not execute this')")
    for step in (0, 1):
        save_best_state_snapshot(tmp_path, step, state,
                                 metric_name="Final Validation Score", maximize=False)
        (tmp_path / f"step{step:02d}/rollout.meta.json").write_text(json.dumps({
            "node_id": "winner" if step == 0 else "worse", "raw_score": -4.0 + step,
            "geometry": json.dumps({**geometry, "outer_radius": 40.0 + step}),
        }))
    captured = {}
    def render(data, output, **kwargs):
        captured.update(geometry=data, **kwargs)
        return output
    monkeypatch.setattr(plot_optical_fiber, "render_geometry", render)
    plot_optical_fiber.plot_best(tmp_path, max_step=1)
    assert captured["geometry"] == geometry
    assert captured["score"] == -4.0


def test_optical_progress_plots_minimize_the_native_score(tmp_path):
    from analysis.plot_erdos_best_curve import _run_info
    (tmp_path / "config.json").write_text(json.dumps(config()))
    _, problem, metric, maximize = _run_info(tmp_path)
    assert (problem, metric, maximize) == ("optical_fiber", "Final Validation Score", False)


@pytest.mark.parametrize("advantage_mode", ["entropic", "hinge"])
def test_train_step_evaluates_archives_and_passes_advantages_to_training(
        deployment, tmp_path, monkeypatch, advantage_mode):
    import torch
    import orchestrator

    settings = config()
    settings.update(groups_per_step=1, group_size=2, num_seed_states=1,
                    sandbox_timeout_s=60, no_train=False, generation_backend="hf",
                    eval_python=sys.executable,
                    evaluation_backend="local", evaluation_gpu_id=None,
                    os_scheduled_cpu_evaluation=True, advantage_mode=advantage_mode,
                    max_new_tokens=100, max_seq_length=1000)
    cfg = SimpleNamespace(**settings)
    problem = get_problem("optical_fiber", settings)
    sampler = make_sampler(problem_name="optical_fiber", seed_states=problem.seed_states(),
                           num_seeds=1, seed_timestep=-1, max_buffer_size=20)
    texts = [response(), response(task.GEOMETRY_API.replace("outer_radius=40.0", "outer_radius=1.0"))]
    monkeypatch.setattr(orchestrator, "generate_prompt_jobs",
                        lambda *args, **kwargs: iter([(0, [(text, [11, 12, 13]) for text in texts])]))
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"]
        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=torch.tensor([[1, 2]]))
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.json").write_text(json.dumps(settings))
    class Trainer:
        examples = None
        def train_policy(self, examples, cfg, step):
            assert len(list((run / "step00").glob("*.meta.json"))) == 2
            self.examples = examples
            return {"training_seconds": 0.0}
    trainer = Trainer()
    from experiment_io import StepPlotter
    plotter = StepPlotter(run, "optical_fiber")
    try:
        stats = orchestrator.train_step(
            SimpleNamespace(set_inference_mode=lambda: None), SimpleNamespace(device=torch.device("cpu")),
            Tokenizer(), sampler, None, 0, cfg, run, problem,
            parallel_trainer=trainer, hinge_frontier=None, evaluation_complete=plotter.submit)
    finally:
        plotter.close()
    assert stats["valid_fraction"] == .5
    assert len(trainer.examples) == 2
    assert trainer.examples[0]["advantage"] > trainer.examples[1]["advantage"]
    best = sampler.best_raw_state(maximize=False)
    assert best is not None and best.code and best.value > 0
    selected = sampler.sample_states(1)[0]
    assert selected.code == best.code
    next_prompt = problem.build_prompt(ParentContext(code=selected.code, raw_score=selected.raw_score,
                                                    observation=selected.observation))[0]["content"]
    assert "band_1530" in next_prompt and "lower is better" in next_prompt
    metadata = [json.loads(path.read_text()) for path in sorted((run / "step00").glob("*.meta.json"))]
    assert [item["archive_eligible"] for item in metadata] == [True, False]
    assert all(item["included_in_policy_batch"] for item in metadata)
    assert (run / "step00/step00.best.json").is_file()
    plotted = json.loads((run / "best_optical_fiber.json").read_text())
    assert plotted["geometry"] == json.loads(metadata[0]["geometry"])
    assert plotted["raw_score"] == best.raw_score
    assert (run / "best_optical_fiber.png").is_file()
    assert (run / "best_optical_fiber.svg").is_file()
