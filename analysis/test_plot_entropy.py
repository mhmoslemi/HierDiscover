"""CPU-only checks against real compressed rollout files and the plotting CLI."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from analysis.plot_entropy import discover_runs, full_policy_sampling, load_run, main, read_step, save_plot
from experiment_io import save_rollout_logprobs


def make_run(path, **config):
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(config))
    return path


def make_step(run, index, rollouts, *, completed=True):
    directory = run / f"step{index:02d}"
    directory.mkdir()
    summary = {"completed": completed, "planned_rollouts": len(rollouts)}
    (directory / f"{directory.name}.summary.json").write_text(json.dumps(summary))
    for i, (values, extra) in enumerate(rollouts):
        base = directory / f"{directory.name}_group00_rollout{i:03d}"
        save_rollout_logprobs(str(base) + ".behavior_logprobs.zlib", values)
        meta = {"n_response_tokens": len(values), "valid": False, **extra}
        Path(str(base) + ".meta.json").write_text(json.dumps(meta))
    return directory, summary


def test_token_weighted_mean_excludes_forced_tokens_but_keeps_natural_zeros(tmp_path):
    run = make_run(tmp_path / "run")
    directory, summary = make_step(run, 0, [
        ([-1, 0, -3], {}),
        ([-2, 0, 0, -4], {"context_short": True, "injected_token_start": 1, "injected_token_end": 3}),
    ])
    result = read_step(directory, summary, {})
    assert result.entropy == pytest.approx(2)
    assert (result.tokens, result.rollouts, result.forced_tokens) == (5, 2, 2)


def test_partial_steps_are_included_in_numeric_order(tmp_path):
    run = make_run(tmp_path / "run")
    make_step(run, 100, [([-3], {})])
    make_step(run, 99, [([-2], {})])
    make_step(run, 101, [([-100], {})], completed=False)
    (run / "step102").mkdir()
    steps, skipped = load_run(run, {})
    assert [s.step for s in steps] == [99, 100, 101]
    assert [s.entropy for s in steps] == [2, 3, 100]
    assert [s.partial for s in steps] == [False, False, True]
    assert len(skipped) == 1 and skipped[0].startswith("step102:")


@pytest.mark.parametrize("summary_state", ["missing", "being_written"])
def test_rollouts_are_used_before_summary_is_ready(tmp_path, summary_state):
    run = make_run(tmp_path / "run")
    directory, _ = make_step(run, 0, [([-2, -4], {"status": "evaluation_pending"})])
    summary = directory / f"{directory.name}.summary.json"
    if summary_state == "missing":
        summary.unlink()
    else:
        summary.write_text('{"completed":')
    steps, skipped = load_run(run, {})
    assert len(steps) == 1 and steps[0].entropy == 3
    assert steps[0].partial and steps[0].rollouts == 1
    assert not skipped


@pytest.mark.parametrize("damage", ["missing_file", "corrupt_zlib", "missing_meta", "bad_count", "bad_span", "missing_span", "nan", "positive"])
def test_unusable_rollout_does_not_exclude_rest_of_step(tmp_path, damage):
    run = make_run(tmp_path / "run")
    directory, _ = make_step(run, 0, [([-1], {}), ([-2], {})])
    path = sorted(directory.glob("*.behavior_logprobs.zlib"))[0]
    meta_path = path.with_name(path.name.replace(".behavior_logprobs.zlib", ".meta.json"))
    if damage == "missing_file":
        path.unlink()
    elif damage == "corrupt_zlib":
        path.write_bytes(b"broken")
    elif damage == "missing_meta":
        meta_path.unlink()
    elif damage == "nan":
        import struct
        import zlib
        payload = bytearray(zlib.decompress(path.read_bytes()))
        struct.pack_into("<f", payload, 16, float("nan"))
        path.write_bytes(zlib.compress(payload))
    elif damage == "positive":
        save_rollout_logprobs(path, [.2])
    else:
        change = {"bad_count": {"n_response_tokens": 99},
                  "bad_span": {"injected_token_start": 0, "injected_token_end": 8},
                  "missing_span": {"context_short": True}}[damage]
        meta_path.write_text(json.dumps(change))
    make_step(run, 1, [([-3], {})])
    steps, skipped = load_run(run, {})
    assert [s.step for s in steps] == [0, 1]
    assert [s.entropy for s in steps] == [2, 3]
    assert [s.partial for s in steps] == [True, False]
    assert steps[0].rollouts == 1 and steps[0].tokens == 1
    assert len(steps[0].excluded_rollouts) == (0 if damage == "missing_file" else 1)
    assert not skipped


def test_zero_length_rollouts_do_not_bias_mean(tmp_path):
    run = make_run(tmp_path / "run")
    make_step(run, 0, [([], {}), ([-2, -4], {})])
    make_step(run, 1, [([], {})])
    steps, skipped = load_run(run, {})
    assert len(steps) == 1 and steps[0].entropy == 3
    assert steps[0].tokens == 2 and steps[0].rollouts == 2
    assert len(skipped) == 1


def test_legacy_summary_uses_metadata_count(tmp_path):
    run = make_run(tmp_path / "run")
    directory, _ = make_step(run, 0, [([-2], {})])
    assert read_step(directory, {"completed": True}, {}).entropy == 2


def test_discovery_includes_nested_runs_and_deduplicates_roots(tmp_path):
    root = tmp_path / "runs"
    direct = make_run(root / "direct")
    nested = make_run(root / "entropic-hinge-ablation" / "nested")
    assert set(discover_runs([root, nested.parent, direct])) == {direct, nested}


def test_sampling_settings_determine_honest_plot_label():
    assert full_policy_sampling({"temperature": 1, "top_p": 1, "top_k": 0})
    assert not full_policy_sampling({"temperature": .7})
    assert not full_policy_sampling({"top_p": .95})
    assert full_policy_sampling({"top_k": 50, "sampling_top_k": 0})


def test_cli_creates_nested_pdf_skips_missing_data_and_preserves_existing(tmp_path):
    root = tmp_path / "runs"
    ready = make_run(root / "entropic-hinge-ablation" / "ready")
    make_step(ready, 0, [([-2], {})])
    make_step(ready, 1, [([-1], {})], completed=False)
    (ready / "entropy.pdf").write_bytes(b"old lowercase plot must not block regeneration")
    empty = make_run(root / "without_sidecars")
    make_step(empty, 0, [])
    existing = make_run(root / "existing")
    (existing / "Entropy.pdf").write_bytes(b"keep this exact file")
    (existing / "config.json").write_text("not valid JSON; must not be read")
    script = Path(__file__).with_name("plot_entropy.py")
    first = subprocess.run([sys.executable, str(script), str(root)],
                           capture_output=True, text=True, check=True)
    pdf = ready / "Entropy.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-")
    assert "Entropy.pdf" in {path.name for path in ready.iterdir()}
    assert "PARTIAL ready/step1: using 1 saved rollouts, 1 sampled tokens" in first.stdout
    assert "1 created, 1 already exist, 1 without usable data, 0 errors" in first.stdout
    assert not (empty / "Entropy.pdf").exists()
    assert (existing / "Entropy.pdf").read_bytes() == b"keep this exact file"
    before = (pdf.read_bytes(), pdf.stat().st_mtime_ns)
    assert main([str(root), str(ready.parent)]) == 0
    assert (pdf.read_bytes(), pdf.stat().st_mtime_ns) == before
    pdf.write_bytes(b"old layout")
    assert main([str(ready), "--overwrite"]) == 0
    assert pdf.read_bytes().startswith(b"%PDF-")


@pytest.mark.parametrize("problem,seed,improved,invalid", [
    ("ac1", 8, 6, -100),
    ("ac2", 12, 14, 100),
])
def test_score_and_entropy_panels_share_steps_and_include_partial_scores(
        tmp_path, monkeypatch, problem, seed, improved, invalid):
    from matplotlib.figure import Figure

    run = make_run(tmp_path / "run", problem=problem)
    directory, summary = make_step(run, 0, [([-2], {"valid": True, "raw_score": 10})])
    summary["best_seen_raw_score"] = seed
    (directory / f"{directory.name}.summary.json").write_text(json.dumps(summary))
    make_step(run, 1, [
        ([-1], {"valid": True, "raw_score": improved}),
        ([-3], {"valid": False, "raw_score": invalid}),
    ], completed=False)
    make_step(run, 2, [([-4], {"status": "evaluation_pending"})], completed=False)
    steps, skipped = load_run(run, {"problem": problem})

    original_savefig = Figure.savefig
    def check_panels(figure, *args, **kwargs):
        best, entropy = figure.axes
        assert best.get_subplotspec().get_geometry() == (2, 1, 0, 0)
        assert entropy.get_subplotspec().get_geometry() == (2, 1, 1, 1)
        assert list(best.lines[0].get_xdata()) == [0, 1, 2]
        assert list(best.lines[0].get_ydata()) == [seed, improved, improved]
        assert list(entropy.lines[0].get_xdata()) == [0, 1, 2]
        assert list(entropy.lines[0].get_ydata()) == [2, 2, 4]
        assert best.get_xlim() == entropy.get_xlim() == (-.5, 2.5)
        assert ("lower" if problem == "ac1" else "higher") in best.get_ylabel()
        return original_savefig(figure, *args, **kwargs)
    monkeypatch.setattr(Figure, "savefig", check_panels)
    assert save_plot(run, {"problem": problem}, steps, skipped)
    assert (run / "Entropy.pdf").read_bytes().startswith(b"%PDF-")


def test_missing_root_returns_usage_error(tmp_path):
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing")])
    assert error.value.code == 2
