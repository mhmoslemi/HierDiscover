"""Evaluate the current ``topology_algorithm.py`` and print its score.

FIXED FILE — do not fork this per task variant. It contains no physics and no
objective: it wires together five modules and enforces the contract between
them. To change the simulator, replace ``solver_backend.py``; to change the
objective, replace ``score_func.py``; to change the geometry constraints,
replace ``geometry_rules.py``. This file stays as it is.

Run from the workspace root  :

    python dataset/hcf_evaluate.py

    
"""

import hashlib
import math
import pathlib
import subprocess
import sys
from collections.abc import Mapping

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import band_metrics  # noqa: E402  (sibling modules, same dataset/ dir)
from _lib import ledger as design_ledger  # noqa: E402  (moved out of the agent-facing top level)
import score_func  # noqa: E402
import solver_backend  # noqa: E402

VALIDATE_TIMEOUT_S = 300

# Fixed copy of the latest run's full output; see the module docstring.
EVAL_LOG_COPY = pathlib.Path("tmp") / ".eval.txt"


def _fail(*lines) -> int:
    print("=== EVALUATION FAILED ===")
    for line in lines:
        if line:
            print(line)
    return 1


def _check_metrics_seam() -> str | None:
    """Return an error string if the solver cannot feed the score function."""
    required = set(score_func.REQUIRED_METRICS)
    provided = set(solver_backend.PROVIDED_METRICS)
    if not required:
        return (
            "score_func.REQUIRED_METRICS is empty — declare the metric keys "
            "compute_score() reads, so a missing metric cannot pass unnoticed."
        )
    missing = sorted(required - provided)
    if missing:
        hint = ""
        # A whole band missing is a different mistake from a single metric
        # missing, and has a different fix, so say which one this is.
        missing_bands = {
            parsed[0]
            for parsed in (band_metrics.split_band_key(k) for k in missing)
            if parsed is not None
        }
        provided_bands = {
            parsed[0]
            for parsed in (band_metrics.split_band_key(k) for k in provided)
            if parsed is not None
        }
        orphan_bands = sorted(missing_bands - provided_bands)
        if orphan_bands:
            hint = (
                f" The solver provides NO metrics at all for band(s) "
                f"{orphan_bands}: the two swap points disagree about which bands "
                f"this task has. Both must resolve them through "
                f"band_metrics.wavelengths_from_env(), and both processes must "
                f"see the same {band_metrics.WAVELENGTHS_ENV_VAR}."
            )
        return (
            f"metrics contract violated: score_func ({score_func.SCORE_VERSION}) "
            f"requires {sorted(required)}, but solver_backend "
            f"({solver_backend.SOLVER_VERSION}) declares only {sorted(provided)}. "
            f"Missing: {missing}.{hint}"
        )
    return None


def _run_validation() -> tuple[int, str | None]:
    """Run dataset/hcf_validate.py; return ``(returncode, design_key)``."""
    script = pathlib.Path(__file__).resolve().parent / "hcf_validate.py"
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            timeout=VALIDATE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        print(
            f"hcf_validate.py did not finish within {VALIDATE_TIMEOUT_S} s "
            f"(pathological geometry code?)"
        )
        return 1, None
    out = proc.stdout or ""
    print(out, end="")
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    key = None
    for line in out.splitlines():
        if line.startswith("[design-key] "):
            key = line.split(None, 1)[1].strip()
            break
    return proc.returncode, key


def _required_metric_errors(metrics) -> list:
    """Every REQUIRED metric must be present and finite."""
    errors = []
    for name in score_func.REQUIRED_METRICS:
        if name not in metrics:
            errors.append(
                f"solver returned no '{name}' — it is declared in "
                f"solver_backend.PROVIDED_METRICS but missing from the result."
            )
            continue
        value = metrics[name]
        try:
            value = float(value)
        except (TypeError, ValueError):
            errors.append(f"metric '{name}' is not numeric (got {value!r})")
            continue
        if not math.isfinite(value):
            errors.append(f"metric '{name}' is not finite (got {value!r})")
    return errors


def _declared_band_labels() -> tuple[str, ...]:
    """The band labels this task declares, in the solver's own order.

    Falls back to whatever the metric keys themselves carry, so the report is
    still grouped correctly if a fork forgets to expose ``BAND_LABELS``.
    """
    labels = getattr(solver_backend, "BAND_LABELS", None)
    if labels:
        return tuple(str(label) for label in labels)
    wavelengths = getattr(solver_backend, "BAND_WAVELENGTHS_NM", None)
    if wavelengths:
        return tuple(band_metrics.band_label(w) for w in wavelengths)
    return ()


def _value_text(value) -> str:
    """Render one metric value verbatim.

    Deliberately NOT formatted to a fixed precision: the lineage report parses
    these lines, and rounding a metric on its way into the log would lose
    precision the report depends on.
    """
    return str(value)


def format_metric_blocks(
    metrics: Mapping,
    score_result: Mapping | None = None,
    *,
    labels=None,
) -> list[str]:
    """The per-band report, as a list of lines. Pure — no printing, no I/O.

    Every metric the solver returned is reported, not only the REQUIRED ones:
    the extras (mesh DOFs, convergence notes, dispersion reliability) are what
    make an evaluation log readable months later, and they cost nothing.

    *score_result* is the dict from ``score_func.compute_score()``. Its
    ``band_scores`` entry, when present, is flattened into the same
    ``band_<label>_<component>`` namespace as the metrics, so per-band score
    components are recoverable by the same parser.

    Split out of ``main()`` so the print contract can be unit-tested without a
    solver.
    """
    if labels is None:
        labels = _declared_band_labels()
    groups, shared = band_metrics.group_by_band(metrics, labels or None)

    lines: list[str] = []
    for label, band in groups.items():
        lines.append(f"=== BAND RESULTS (lambda={label.replace('p', '.')} nm) ===")
        if not band:
            # A declared band with nothing in it: say so loudly instead of
            # printing an empty block that reads like "nothing to report".
            lines.append(
                f"  (no metrics returned for band {label} — the solver declared "
                f"this band but measured nothing in it)"
            )
            continue
        for name in sorted(band):
            lines.append(f"  {band_metrics.BAND_PREFIX}{label}_{name}: {_value_text(band[name])}")

    if shared:
        lines.append("=== SHARED METRICS (not band-specific) ===")
        for name in sorted(shared):
            lines.append(f"  {name}: {_value_text(shared[name])}")

    if score_result is None:
        return lines

    band_title = " + ".join(f"{label.replace('p', '.')} nm" for label in groups) or "all bands"
    lines.append(f"=== MULTI-BAND SCORE ({band_title}) ===")
    band_scores = score_result.get("band_scores")
    for key in sorted(score_result):
        if key == "band_scores":
            continue
        lines.append(f"  {key}: {_value_text(score_result[key])}")
    if isinstance(band_scores, Mapping):
        for label in band_metrics.sort_labels(band_scores):
            components = band_scores[label]
            if not isinstance(components, Mapping):
                lines.append(f"  {band_metrics.BAND_PREFIX}{label}: {_value_text(components)}")
                continue
            for name in sorted(components):
                value = components[name]
                if isinstance(value, (Mapping, list, tuple)):
                    continue  # nested detail is not printed
                lines.append(
                    f"  {band_metrics.BAND_PREFIX}{label}_{name}: {_value_text(value)}"
                )
    return lines


def main() -> int:
    algo = pathlib.Path("topology_algorithm.py").resolve()
    if not algo.is_file():
        return _fail(
            f"topology_algorithm.py not found in {pathlib.Path.cwd()}",
            "Create it first, e.g.: cp dataset/topology_algorithm.skeleton.py topology_algorithm.py",
        )

    seam_error = _check_metrics_seam()
    if seam_error:
        return _fail(seam_error)

    # Geometry constraints + duplicate-design gate. A design that fails — or one
    # whose geometry was already evaluated — is never solved.
    rc, design_key = _run_validation()
    if rc != 0:
        return _fail("geometry validation failed (see [ERROR] lines above); no solve was run")

    payload = solver_backend.simulate(algo)
    if payload.get("log"):
        print(payload["log"], end="" if payload["log"].endswith("\n") else "\n")
    if not payload.get("ok"):
        return _fail(payload.get("error") or "solver reported failure without a reason")

    metrics = payload.get("metrics") or {}
    metric_errors = _required_metric_errors(metrics)
    if metric_errors:
        return _fail(*metric_errors)

    try:
        score_result = score_func.compute_score(metrics)
    except Exception as exc:  # a score function that cannot score must not guess
        return _fail(f"score_func.compute_score() failed: {exc}")

    try:
        final_score = float(score_result["final_score"])
    except (KeyError, TypeError, ValueError) as exc:
        return _fail(f"score_func.compute_score() returned no usable final_score: {exc}")
    if not math.isfinite(final_score):
        return _fail(f"final_score is not finite ({final_score!r})")

    print(
        f"=== {solver_backend.SOLVER_VERSION} / {score_func.SCORE_VERSION} "
        f"({'lower' if score_func.LOWER_IS_BETTER else 'higher'} is better) ==="
    )
    # The operating point belongs in every eval log, so a stage snapshot is
    # self-describing months later.
    try:
        print(solver_backend.describe().strip())
    except Exception:
        pass

    labels = _declared_band_labels()
    for line in format_metric_blocks(metrics, score_result, labels=labels):
        print(line)

    # Lineage: the eval log is matched to its stage snapshot via this digest.
    digest = hashlib.sha1(algo.read_bytes()).hexdigest()[:8]
    print(f"[design] topology digest {digest}")


    if design_key:
        try:
            design_ledger.append_entry(design_key)
        except OSError as exc:
            print(f"[ledger] WARNING: could not append {design_ledger.LEDGER_PATH}: {exc}")


    print(f"Final Validation Score: {final_score:.6f}")
    return 0


class _Tee:
    """Write to the real stream and to the log copy."""

    def __init__(self, stream, sink):
        self._stream, self._sink = stream, sink

    def write(self, text):
        self._stream.write(text)
        try:
            self._sink.write(text)
        except (OSError, ValueError):
            pass  # the copy is best effort; the evaluation itself must not fail
        return len(text)

    def flush(self):
        self._stream.flush()
        try:
            self._sink.flush()
        except (OSError, ValueError):
            pass

    def __getattr__(self, name):
        return getattr(self._stream, name)


def run_with_log_copy() -> int:
    """``main()`` with its output also written to ``tmp/.eval.txt``."""
    try:
        EVAL_LOG_COPY.parent.mkdir(parents=True, exist_ok=True)
        sink = EVAL_LOG_COPY.open("w", encoding="utf-8")
    except OSError:
        return main()
    stdout, stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = _Tee(stdout, sink), _Tee(stderr, sink)
    try:
        return main()
    finally:
        sys.stdout, sys.stderr = stdout, stderr
        sink.close()


if __name__ == "__main__":
    raise SystemExit(run_with_log_copy())
