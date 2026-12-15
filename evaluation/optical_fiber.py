"""Fixed optical benchmark, executed inside the shared subprocess sandbox."""

import importlib
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
OPTICAL_PATH = Path("requirements/optical")
# Saturation bound of the fixed objective, not a measured literature record.
TARGET = -19.9
BENCHMARK_VERSION = "localfem-1530-1570-center-ssl-converged-v2"
# Fixed, bounded numerical budget; adaptive refinement stops early on convergence.
FEM_MAX_ITERS = 6
FEM_MAX_DOFS = 1_600_000
EVALUATION_RAM_GIB = 32


def convergence_issue(metrics):
    """Require convergence for the mode whose loss is actually reported."""
    issues = []
    for label in ("1530", "1570"):
        prefix = f"band_{label}_"
        if metrics.get(prefix + "adaptive_converged") is not True:
            note = metrics.get(prefix + "adaptive_note") or "mesh convergence not established"
            issues.append(f"{label} nm: {note}")
        elif metrics.get(prefix + "mesh_budget_exhausted_at_iter0") is not False:
            issues.append(f"{label} nm: refinement budget not verified")
        elif (metrics.get(prefix + "mode_index") is None
              or metrics.get(prefix + "tracked_mode_index") is None
              or metrics[prefix + "mode_index"] != metrics[prefix + "tracked_mode_index"]):
            issues.append(f"{label} nm: reported mode differs from the convergence-tracked mode")
    return "; ".join(issues)


def source_files():
    """Include the same fixed physics code in local and remote deployments."""
    optical = ROOT / OPTICAL_PATH
    paths = list((optical / "tasks/_hcf-task-localFEM-template/seed").rglob("*.py"))
    paths.extend((optical / "FEM-solver/src").rglob("*.py"))
    paths.append(optical / "FEM-solver/pyproject.toml")
    return sorted(paths)


def require_environment():
    optical = ROOT / OPTICAL_PATH
    for relative in ("tasks/_hcf-task-localFEM-template/seed/solver_backend.py",
                     "FEM-solver/src/hcf_fem/fem_bodyfitted.py"):
        if not (optical / relative).is_file():
            raise FileNotFoundError(f"Missing fixed optical evaluator: {optical / relative}")
    for name in ("numpy", "scipy", "shapely", "skfem", "gmsh", "meshio"):
        try:
            importlib.import_module(name)
        except (ImportError, OSError) as error:
            raise RuntimeError(
                f"Optical evaluator cannot load {name}. Install its dependencies with "
                "python -m pip install -r requirements/requirements-optical.txt"
            ) from error


def score_metrics(metrics):
    losses = []
    homers = []
    for label in ("1530", "1570"):
        loss = float(metrics[f"band_{label}_loss_dB_km"])
        homer = float(metrics[f"band_{label}_hom_extinction_ratio_dB"])
        if not math.isfinite(loss) or not math.isfinite(homer):
            raise ValueError("Every wavelength must have finite loss and HOMER")
        losses.append(loss)
        homers.append(homer)
    result = max(0.1, max(losses)) - min(20.0, min(homers))
    if not math.isfinite(result):
        raise ValueError("Optical score must be finite")
    return result


def sandbox_program(source, timeout_s):
    return (
        "import os, sys\nos.chdir(os.path.dirname(__file__))\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from evaluation.optical_fiber import evaluate_program\n\n"
        "def run_optical():\n"
        f"    return evaluate_program({source!r}, {float(timeout_s)!r})\n"
    )


def geometry_program(source):
    return (
        "import os, sys\nos.chdir(os.path.dirname(__file__))\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from evaluation.optical_fiber import generate_geometry\n\n"
        f"def run_geometry():\n    return generate_geometry({source!r})\n"
    )


def generate_geometry(source):
    """Run generated code separately; only geometry data crosses back to physics."""
    seed = ROOT / OPTICAL_PATH / "tasks/_hcf-task-localFEM-template/seed"
    sys.path.insert(0, str(seed))
    from hcf_geometry import Circle, HollowCoreFiber, Polygon, Ring, TopologyGenerator

    namespace = {"__name__": "optical_candidate"}
    exec(compile(source, "<optical candidate>", "exec"), namespace)
    cls = namespace.get("DiscoveredTopology")
    if not isinstance(cls, type) or not issubclass(cls, TopologyGenerator):
        raise ValueError("Define DiscoveredTopology inheriting from TopologyGenerator")
    if not all(callable(getattr(cls, name, None))
               for name in ("generate", "to_params", "from_params")):
        raise ValueError("DiscoveredTopology must implement generate, to_params, and from_params")
    fiber = cls().generate()
    if type(fiber) is not HollowCoreFiber:
        raise ValueError("generate() must return a HollowCoreFiber")
    elements = []
    fields = {Circle: ("cx", "cy", "r"), Ring: ("cx", "cy", "r_inner", "r_outer")}
    for element in fiber.elements:
        kind = type(element)
        if kind in fields:
            values = {key: float(getattr(element, key)) for key in fields[kind]}
        elif kind is Polygon:
            values = {"vertices": [[float(x), float(y)] for x, y in element.vertices]}
        else:
            raise ValueError("Emit only Circle, Ring, and Polygon elements")
        elements.append({"type": kind.__name__, **values, "material": str(element.material)})
    return {"outer_radius": float(fiber.outer_radius),
            "cladding_material": str(fiber.cladding_material), "elements": elements}


def geometry_from_data(data):
    sys.path.insert(0, str(ROOT / OPTICAL_PATH / "tasks/_hcf-task-localFEM-template/seed"))
    from hcf_geometry import Circle, HollowCoreFiber, Polygon, Ring

    if data["cladding_material"] != "glass":
        raise ValueError("The fixed optical benchmark requires a glass cladding")
    fiber = HollowCoreFiber(outer_radius=data["outer_radius"])
    kinds = {"Circle": Circle, "Ring": Ring, "Polygon": Polygon}
    for record in data["elements"]:
        values = dict(record)
        cls = kinds[values.pop("type")]
        if values.get("material") not in {"air", "glass"}:
            raise ValueError("Optical materials must be air or glass")
        fiber.add_element(cls(**values))
    return fiber


def evaluate_program(source, timeout_s):
    """Called only in a sandbox child; never changes the controller's cwd or env."""
    try:
        require_environment()
    except (RuntimeError, OSError) as error:
        return {"ok": False, "failure_kind": "infrastructure", "error": str(error)}

    from evaluation.sandbox import run_code

    generated = run_code(
        geometry_program(source),
        "run_geometry", min(60.0, timeout_s), max_cpus=1,
    )
    if generated.get("stdout"):
        print(generated["stdout"], flush=True)
    if not generated["ok"]:
        error = str(generated.get("error", "geometry construction failed"))
        return {"ok": False, "failure_kind": "timeout" if "timeout" in error.lower() else "code",
                "error": error}

    # Freeze the benchmark independently of the launcher's or candidate's HCF settings.
    for key in list(os.environ):
        if key.startswith("HCF_"):
            del os.environ[key]
    os.environ.update({
        "HCF_ENV_FILE": "/dev/null", "HCF_WAVELENGTHS_NM": "1530,1570",
        "HCF_DISP_N_POINTS": "1", "HCF_COMSOL_SSL": "1",
        "HCF_COMSOL_SSL_ETA0": "100", "HCF_COMSOL_SSL_REFERENCE_NM": "1550",
        "HCF_COMSOL_SSL_EXPONENT": "2.5", "HCF_COMSOL_WAVELENGTH_JOBS": "1",
        "HCF_COMSOL_BAND_JOBS": "1",
        "HCF_FEM_MAX_ITERS": str(FEM_MAX_ITERS), "HCF_FEM_MAX_DOFS": str(FEM_MAX_DOFS),
        "HCF_FEM_THREADS": "1", "HCF_DEDUP": "0",
        "HCF_EVAL_TIMEOUT_S": str(max(1, math.ceil(timeout_s))),
    })
    optical = ROOT / OPTICAL_PATH
    fem_source = str(optical / "FEM-solver/src")
    sys.path.insert(0, fem_source)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        (str(ROOT), fem_source, os.environ.get("PYTHONPATH", "")))
    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="ttt-optical-") as directory:
        work = Path(directory)
        dataset = work / "dataset"
        shutil.copytree(optical / "tasks/_hcf-task-localFEM-template/seed", dataset,
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".env"))
        try:
            os.chdir(work)
            sys.path.insert(0, str(dataset))
            import hcf_validate
            import solver_backend

            try:
                fiber = geometry_from_data(generated["value"])
                validation = hcf_validate.validate(fiber, check_duplicate=False)
            except (KeyError, TypeError, ValueError) as error:
                return {"ok": False, "failure_kind": "constraint", "error": str(error)}
            if not validation["ok"]:
                return {"ok": False, "failure_kind": "constraint",
                        "error": str(validation["errors"])}

            # Simulate a fixed reconstruction, never execute generated code in the solver.
            algo = work / "topology_algorithm.py"
            algo.write_text(
                "from evaluation.optical_fiber import geometry_from_data\n"
                "class DiscoveredTopology:\n"
                f"    def generate(self):\n        return geometry_from_data({generated['value']!r})\n"
            )
            result = solver_backend.simulate(algo)
            if result.get("log"):
                print(result["log"], flush=True)
            if not result["ok"]:
                error = str(result.get("error", "FEM evaluation failed"))
                return {"ok": False, "failure_kind": "timeout" if "exceeded" in error.lower() else "constraint",
                        "error": error}
            return {"ok": True, "metrics": result["metrics"],
                    "geometry": generated["value"],
                    "design_key": validation["design_key"], "benchmark_version": BENCHMARK_VERSION}
        finally:
            os.chdir(previous_cwd)
