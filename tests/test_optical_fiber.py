"""The normal optical launch starts from a valid construction, with honest scores."""

import json
from types import SimpleNamespace
import sys

import pytest

from evaluation import optical_fiber as evaluator
from evaluation.sandbox import run_code
from problems.base import ParentContext
from problems.optical_fiber import OpticalFiber
from search.sampler import PUCTSampler


def test_initial_archive_and_prompt_use_reference_without_claiming_a_score():
    problem = OpticalFiber({"num_seed_states": 8})
    seeds = problem.seed_states()
    sampler = PUCTSampler(num_seeds=8, seed_states=seeds, problem_name="optical_fiber")
    parents = sampler.sample_states(8)
    assert len(parents) == 8
    assert sampler.best_raw_state(maximize=False) is None
    for parent in parents:
        assert parent.value == 0.0 and parent.raw_score is None
        assert "SEM_TUBES" in parent.code and "WALL_SCALE = 1.26" in parent.code
        prompt = problem.build_prompt(ParentContext(code=parent.code))[0]["content"]
        assert parent.code in prompt
        assert "has not been measured" in prompt
        assert "six-tube" not in prompt
        assert "24.58" not in prompt


def test_reference_constructs_valid_geometry_and_round_trips_in_sandbox():
    pytest.importorskip("shapely")
    source = OpticalFiber({}).seed_states()[0].code
    seed_dir = evaluator.ROOT / evaluator.OPTICAL_PATH / "tasks/_hcf-task-localFEM-template/seed"
    program = f"""
import os, sys
sys.path.insert(0, {str(seed_dir)!r})
for key in list(os.environ):
    if key.startswith('HCF_'): del os.environ[key]
import hcf_validate
from _lib.ledger import design_key
{source}
def check():
    topology = DiscoveredTopology()
    fiber = topology.generate()
    restored = DiscoveredTopology.from_params(topology.to_params()).generate()
    return {{'validation': hcf_validate.validate(fiber, check_duplicate=False),
             'round_trip': design_key(fiber) == design_key(restored),
             'element_count': len(fiber.elements), 'radius': fiber.outer_radius}}
"""
    result = run_code(program, "check", 60, python_executable=sys.executable)
    assert result["ok"], result
    assert result["value"]["validation"]["ok"], result
    assert result["value"]["round_trip"]
    assert result["value"]["element_count"] == 16
    assert result["value"]["radius"] == pytest.approx(51.21906222)


def test_checkpoint_keeps_original_initialization_on_resume():
    original = PUCTSampler(num_seeds=2, problem_name="optical_fiber")
    resumed = PUCTSampler(num_seeds=8, problem_name="optical_fiber",
                          seed_states=OpticalFiber({}).seed_states())
    resumed.load_state_dict(original.state_dict())
    assert len(resumed._states) == 2
    assert all(state.code == "" for state in resumed._states)


def test_numerical_feedback_survives_prompt_truncation_without_changing_score():
    problem = OpticalFiber({})
    metrics = {}
    for label, loss, homer in (("1530", 0.8, 12), ("1570", 1.2, 8)):
        metrics.update({f"band_{label}_loss_dB_km": loss,
                        f"band_{label}_hom_extinction_ratio_dB": homer,
                        f"band_{label}_adaptive_converged": False,
                        f"band_{label}_mesh_budget_exhausted_at_iter0": True,
                        f"band_{label}_confinement_loss_dB_km": loss * .75,
                        f"band_{label}_surface_scattering_loss_dB_km": loss * .25,
                        f"band_{label}_final_dofs": 950000})
    result = problem.score({"ok": True, "metrics": metrics}, "long solver log\n" * 500)
    assert result.valid
    assert result.raw_score == pytest.approx(-6.8)
    assert result.reward == pytest.approx(1 / (1 - 6.8 + 19.9))
    assert result.metrics["band_1530_final_dofs"] == 950000
    prompt = problem.build_prompt(ParentContext(code="parent program", raw_score=result.raw_score,
                                               observation=result.stdout))[0]["content"]
    assert "has not been measured" not in prompt
    assert "band_1530: loss_dB_km=0.8" in prompt
    assert "band_1570: loss_dB_km=1.2" in prompt
    assert "CL=0.6; SSL=0.2" in prompt
    assert "converged=false" in prompt
    assert "refinement_limited=true" in prompt
    from analysis.optical_metrics import read_optical_metrics, optical_report_lines
    parsed = read_optical_metrics(stdout=result.stdout)
    assert parsed["band_1530_hom_extinction_ratio_dB"] == 12
    assert parsed["band_1530_confinement_loss_dB_km"] == .6
    assert parsed["band_1530_adaptive_converged"] is False
    assert parsed["band_1570_mesh_budget_exhausted_at_iter0"] is True
    assert "CL=0.6" in optical_report_lines(parsed)[0]


@pytest.mark.parametrize("bad", [None, float("nan"), float("inf")])
def test_both_wavelengths_still_require_finite_measurements(bad):
    metrics = {f"band_{label}_{name}": 1.0 for label in ("1530", "1570")
               for name in ("loss_dB_km", "hom_extinction_ratio_dB")}
    metrics["band_1570_loss_dB_km"] = bad
    result = OpticalFiber({}).score({"ok": True, "metrics": metrics}, "")
    assert not result.valid and result.reward == 0.0


def test_remote_deployment_contains_iteration_zero_construction():
    from evaluation.nibi import source_bundle

    bundle = source_bundle()
    key = "examples/optical_fiber/natphot2025_fig1.py"
    assert bundle[key] == OpticalFiber({}).seed_states()[0].code


def test_reporting_uses_measured_metrics_and_preserves_them_in_summaries(tmp_path):
    from analysis.optical_metrics import optical_state_metrics
    from experiment_io import append_step_result, save_final_summary

    metrics = {f"band_{band}_{name}": value for band in ("1530", "1570") for name, value in (
        ("loss_dB_km", 1.0), ("hom_extinction_ratio_dB", 10.0),
        ("confinement_loss_dB_km", .75), ("surface_scattering_loss_dB_km", .25),
        ("adaptive_converged", False), ("mesh_budget_exhausted_at_iter0", True),
        ("final_dofs", 900000))}
    state = SimpleNamespace(raw_score=-9, metrics=metrics, observation="")
    reported = optical_state_metrics(state)
    assert reported["band_1530_adaptive_converged"] is False
    assert reported["worst_loss_dB_km"] == 1
    summary = {"optical_reporting": {"step_best": reported, "best_seen": reported}}
    append_step_result(tmp_path, 0, summary)
    append_step_result(tmp_path, 0, summary)
    text = (tmp_path / "result.txt").read_text()
    assert len(text.splitlines()) == 1
    assert "best_seen_band_1530_adaptive_converged=false" in text
    assert "step_best_band_1570_confinement_loss_dB_km=0.750000000000" in text
    save_final_summary(tmp_path, .1, "", 0, best_raw_score=-9, optical_metrics=reported)
    saved = json.loads((tmp_path / "final.summary.json").read_text())
    assert saved["optical_status"] == "measured"
    assert saved["optical_metrics"] == reported
    state.raw_score = None
    assert optical_state_metrics(state) == {}
    save_final_summary(tmp_path, 0, "", 0, optical_metrics={})
    assert json.loads((tmp_path / "final.summary.json").read_text())["optical_status"] == "unmeasured"


def test_legacy_feedback_and_authoritative_structured_values():
    from analysis.optical_metrics import read_optical_metrics

    text = ("band_1530: loss_dB_km=1, HOMER_dB=2\n"
            "band_1570: loss_dB_km=3, HOMER_dB=4\n")
    legacy = read_optical_metrics(stdout=text)
    assert legacy["worst_loss_dB_km"] == 3
    assert "band_1530_adaptive_converged" not in legacy
    structured = read_optical_metrics({"band_1530_loss_dB_km": 5}, stdout=text)
    assert structured["worst_loss_dB_km"] == 5


def test_plot_sidecar_preserves_physical_metrics(tmp_path):
    pytest.importorskip("shapely")
    pytest.importorskip("matplotlib")
    from analysis.plot_optical_fiber import render_geometry

    code = OpticalFiber({}).seed_states()[0].code
    output = run_code(evaluator.geometry_program(code), "run_geometry", 60,
                      python_executable=sys.executable)
    assert output["ok"], output
    metrics = {f"band_{band}_{name}": value for band in ("1530", "1570") for name, value in (
        ("loss_dB_km", 1.0), ("hom_extinction_ratio_dB", 10.0),
        ("confinement_loss_dB_km", .75), ("surface_scattering_loss_dB_km", .25),
        ("adaptive_converged", False), ("mesh_budget_exhausted_at_iter0", True))}
    path = render_geometry(output["value"], tmp_path / "synthetic-report.png", score=-9,
                           title="Reporting test: synthetic metrics", metrics=metrics)
    assert path.is_file() and path.with_suffix(".svg").is_file()
    saved = json.loads(path.with_suffix(".json").read_text())
    assert saved["band_1530_surface_scattering_loss_dB_km"] == .25
    assert saved["band_1570_adaptive_converged"] is False
