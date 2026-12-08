"""Validate the geometry of ``./topology_algorithm.py`` (fast, no simulation).

FIXED FILE — do not fork this per task variant.

Run from the workspace root::

    python dataset/hcf_validate.py            # validate the current design
    python dataset/hcf_validate.py --rules    # print the constraints, exit 0

``hcf_evaluate.py`` runs this automatically before solving; a design that fails
validation is never simulated, so validating first is free and evaluating a
broken design is not.

Checks, in order:

1. **Supported element types** — Circle / Ring / Polygon only. Anything else is
   a hard ERROR here and in the FEM mesher; nothing is silently dropped.
2. **Well-formed shapes** — ``hcf_geometry.basic_geometry_errors()``.
3. **The universal structural rules** — ``_lib/geometry_checks.UNIVERSAL_CHECKS``:
   tube attachment, an effective anti-resonant membrane, and the outer jacket
   bounds. Their full text is in ``UNIVERSAL_RULES_DOC``.
4. **Variant constraints** — whatever ``geometry_rules.py`` enforces here.
5. **Duplicate design** — the GEOMETRY hash is checked against every design
   already evaluated; a geometry that was already evaluated is rejected. Comment
   and docstring edits do not change the hash, and neither does changing a
   solver setting. Escape hatch: ``HCF_DEDUP=0``.

The design key is printed as ``[design-key] <hash>`` for the evaluator.

This file is deliberately thin: it is the CLI and the wiring. The rules
themselves live in ``_lib/geometry_checks.py`` (universal) and
``geometry_rules.py`` (this variant), so adding a rule never touches this file.
"""

import pathlib
import sys
import traceback

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import geometry_rules  # noqa: E402  (sibling module — the variant's own rules)
import hcf_geometry  # noqa: E402
from _lib import geometry_checks  # noqa: E402
from _lib import ledger  # noqa: E402


def rules_text() -> str:
    """Full constraint text: the universal rules plus this variant's own."""
    try:
        variant = geometry_rules.rules_doc()
    except NotImplementedError:
        variant = (
            "(geometry_rules.rules_doc() is not implemented in this task — the "
            "fork author must fill it in.)"
        )
    variant = (variant or "").strip()
    out = [geometry_checks.UNIVERSAL_RULES_DOC.rstrip(), ""]
    out.append(f"TASK-SPECIFIC RULES  [{geometry_rules.RULES_VERSION}]")
    out.append("")
    out.append(variant if variant
               else "  (this task adds no constraints beyond the universal ones)")
    return "\n".join(out)


def validate(fiber, *, check_duplicate: bool = True) -> dict:
    """Run every check against an already-generated *fiber*.

    Returns ``{"ok": bool, "design_key": str, "errors": {...}, "warnings": {...}}``
    where each value is a list of human-readable strings. The duplicate check
    populates ``errors["duplicate_design"]`` — the ``DuplicateDesignError`` from
    ``ledger.assert_new`` is caught and rendered rather than raised out of here.
    """
    key = ledger.design_key(fiber)
    _, unknown_types, _ = geometry_checks.flatten_elements(fiber.elements)

    errors = {
        "unsupported_element": [
            f"element type '{t}' is not supported. Emit Circle/Ring/Polygon "
            f"instead (use dataset/geometry_helpers.py or generate your own "
            f"vertices for a Polygon). Nothing is dropped silently: the FEM mesher "
            f"refuses this design too."
            for t in unknown_types
        ],
        "well_formed": hcf_geometry.basic_geometry_errors(fiber),
    }
    for report_key, check in geometry_checks.UNIVERSAL_CHECKS:
        errors[report_key] = list(check(fiber))
    errors["geometry_rules"] = list(geometry_rules.geometry_errors(fiber))
    errors["duplicate_design"] = []

    if check_duplicate:
        try:
            ledger.assert_new(key)
        except ledger.DuplicateDesignError as exc:
            errors["duplicate_design"] = [str(exc)]

    warnings = {"geometry_rules": list(geometry_rules.geometry_warnings(fiber))}

    return {
        "ok": not any(errors.values()),
        "design_key": key,
        "errors": errors,
        "warnings": warnings,
    }


def load_fiber(algo: pathlib.Path):
    """Build the fiber from *algo*, exec'ing the source (never importlib).

    A stale ``__pycache__`` entry can survive an edit that keeps the file size
    and lands within the same mtime second and would
    validate the OLD design.
    """
    import types

    mod = types.ModuleType("topology_algorithm")
    mod.__file__ = str(algo)
    sys.modules["topology_algorithm"] = mod
    exec(compile(algo.read_text(encoding="utf-8"), str(algo), "exec"), mod.__dict__)
    if not hasattr(mod, "DiscoveredTopology"):
        raise RuntimeError("topology_algorithm.py must define class DiscoveredTopology")
    return mod.DiscoveredTopology().generate()


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--rules":
        print(rules_text())
        return 0

    algo = pathlib.Path("topology_algorithm.py").resolve()
    if not algo.is_file():
        print(f"topology_algorithm.py not found in {pathlib.Path.cwd()}")
        return 1
    try:
        fiber = load_fiber(algo)

        # Printed before the checks so the evaluator can pick it up even from a
        # failing run's output.
        print(f"[design-key] {ledger.design_key(fiber)}")

        report = validate(fiber)
        if report["ok"]:
            print("✓ Geometry is VALID")
        else:
            print("✗ Geometry is INVALID")
            for kind, messages in report["errors"].items():
                for msg in messages:
                    print(f"  [ERROR] {kind}: {msg}")
        for kind, messages in report["warnings"].items():
            for msg in messages:
                print(f"  [WARN]  {kind}: {msg}")
        print("\nouter_radius=%.2f um, elements=%d"
              % (fiber.outer_radius, len(fiber.elements)))
        return 0 if report["ok"] else 1
    except Exception:
        print("EXCEPTION during validation:")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
