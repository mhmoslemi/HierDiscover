"""How your design becomes a FEM mesh. FIXED FILE — read `--explain` first.

    python dataset/fem_geometry.py --explain   # what the conversion does, and what it costs
    python dataset/fem_geometry.py --dump      # the converted geometry + real mesh size for ./topology_algorithm.py

Neither solves anything. ``--dump`` meshes your design once (seconds), which is
the cheapest way to find out that the model you are about to pay for is not the
model you thought you wrote, or that it is far bigger than the dof budget.

This module is the seam between the geometry DSL and the solver: it loads a
design, turns it into a solver-independent geometry spec (identical rules to
the COMSOL template's ``comsol_geometry.py``), and converts that spec into the
``hcf_fem`` package's geometry objects, which the body-fitted mesher reads.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
import types

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import hcf_geometry  # noqa: E402

# Below this, a boolean result is polygon debris rather than a real region.
_MIN_VISIBLE_AREA_UM2 = 1e-6


def load_fiber(algo_path):
    """Build the fiber from *algo_path*, exec'ing the source (never importlib).

    A stale ``__pycache__`` entry can survive an edit that keeps the file size
    and lands within the same mtime second, and would convert
    the OLD design while reporting the new one.
    """
    algo_path = pathlib.Path(algo_path).resolve()
    parent = str(algo_path.parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    module = types.ModuleType("topology_algorithm")
    module.__file__ = str(algo_path)
    sys.modules["topology_algorithm"] = module
    exec(compile(algo_path.read_text(encoding="utf-8"), str(algo_path), "exec"),
         module.__dict__)
    if not hasattr(module, "DiscoveredTopology"):
        raise RuntimeError("topology_algorithm.py must define class DiscoveredTopology")
    return module.DiscoveredTopology().generate()


def geometry_spec(fiber) -> tuple:
    """``(spec, notes)`` — the solver-independent geometry of *fiber*.

    ``spec["elements"]`` keeps the DSL objects in paint order. Elements that
    later elements paint over COMPLETELY are dropped here rather than meshed as
    invisible interfaces, and every drop is named in ``notes`` so it appears in
    the evaluation log instead of vanishing. ``spec["visible_regions"]`` holds
    each kept element's visible Shapely region, parallel to ``elements``.
    """
    known, unknown = hcf_geometry.leaves(fiber.elements)
    if unknown:
        hint = ""
        if set(unknown) <= {"Circle", "Ring", "Polygon"}:
            # Same names, different class objects: hcf_geometry got imported
            # twice under two module names, so isinstance compares copies. An
            # ad-hoc sys.path insert in the design file is the usual cause.
            hint = (
                " NOTE: those names ARE the supported primitives, so this is a "
                "double-import of hcf_geometry, not a bad shape — import it as "
                "`from hcf_geometry import ...` and do not add dataset/ to "
                "sys.path under a second name."
            )
        raise TypeError(
            f"unsupported element type(s) {unknown}: the FEM mesher takes "
            f"only Circle / Ring / Polygon. Generate vertices locally or with "
            f"dataset/geometry_helpers.py and emit a Polygon — nothing is dropped "
            f"silently here.{hint}"
        )

    visible, regions, notes = [], [], []
    occupied = None
    for element in reversed(known):
        shape = element.to_shapely()
        remaining = shape if occupied is None else shape.difference(occupied)
        occupied = shape if occupied is None else occupied.union(shape)
        if remaining.is_empty or float(remaining.area) < _MIN_VISIBLE_AREA_UM2:
            notes.append(
                f"[geometry] dropped {element!r}: completely painted over by "
                f"later elements, so it contributes nothing to the model"
            )
            continue
        visible.append(element)
        regions.append(remaining)
    visible.reverse()
    regions.reverse()

    if not visible:
        # The last element is never painted over, so this means the design added
        # no elements at all: an undifferentiated glass rod, with no air and
        # therefore no guided mode.
        raise ValueError(
            "the design added no geometry elements, so the cross-section is "
            "solid glass and has no guided mode. Add the air core first: "
            "fiber.add_element(Circle(0, 0, clad_inner, material='air'))"
        )

    spec = {
        "outer_radius_um": float(fiber.outer_radius),
        "cladding_material": fiber.cladding_material,
        "elements": visible,
        "visible_regions": regions,
        "union": occupied,
    }
    return spec, notes


def spec_to_json(spec) -> dict:
    """A serialisable snapshot of *spec*, for the provenance record."""
    return {
        "outer_radius_um": spec["outer_radius_um"],
        "cladding_material": spec["cladding_material"],
        "elements": [{"type": type(el).__name__, **el.to_dict()}
                     for el in spec["elements"]],
    }


def _is_glass(material) -> bool:
    return str(material) in hcf_geometry._GLASSY


def core_radius_estimate(spec) -> float:
    """Distance from the fiber axis to the nearest visible glass, in um.

    Seeds the adaptive solver's tracked core mode and the reported core-power
    fraction. Without it the solver falls back to "lowest-loss returned mode",
    which on a bad eigensolve is a spurious radiation mode.
    """
    from shapely.geometry import Point

    origin = Point(0.0, 0.0)
    distances = [
        float(region.distance(origin))
        for element, region in zip(spec["elements"], spec["visible_regions"])
        if _is_glass(element.material)
    ]
    if _is_glass(spec["cladding_material"]):
        disk = origin.buffer(spec["outer_radius_um"], hcf_geometry._SHAPELY_QUAD_SEGS)
        cladding = disk.difference(spec["union"])
        if not cladding.is_empty:
            distances.append(float(cladding.distance(origin)))
    positive = [d for d in distances if d > 0.0]
    if not positive:
        raise ValueError(
            "no glass with a positive distance from the axis: the centre of the "
            "fiber is glass, or there is no glass at all, so there is no hollow core")
    return min(positive)


def air_extent_radius(spec) -> float:
    """The farthest radius any visible air region reaches (the jacket's inner edge)."""
    reach = 0.0
    for element, region in zip(spec["elements"], spec["visible_regions"]):
        if _is_glass(element.material) or region.is_empty:
            continue
        geoms = getattr(region, "geoms", [region])
        for geom in geoms:
            xs, ys = geom.exterior.coords.xy
            reach = max(reach, max(math.hypot(x, y) for x, y in zip(xs, ys)))
    return reach


def to_fem_fiber(spec):
    """Convert *spec* into an ``hcf_fem.HollowCoreFiber`` (paint order preserved)."""
    from hcf_fem.geometry import Circle, HollowCoreFiber, Polygon, Ring

    def material(name):
        return "glass" if _is_glass(name) else "air"

    fiber = HollowCoreFiber(
        outer_radius=spec["outer_radius_um"],
        cladding_material=material(spec["cladding_material"]),
        core_radius=core_radius_estimate(spec),
        core_index_delta=0.0,
    )
    for el in spec["elements"]:
        if isinstance(el, hcf_geometry.Circle):
            fiber.add_element(Circle(el.cx, el.cy, el.r, material=material(el.material)))
        elif isinstance(el, hcf_geometry.Ring):
            fiber.add_element(Ring(el.cx, el.cy, el.r_inner, el.r_outer,
                                   material=material(el.material)))
        else:
            fiber.add_element(Polygon([tuple(v) for v in el.vertices],
                                      material=material(el.material)))
    return fiber


def estimated_dofs(mesh, order: int) -> int:
    """Unknowns of the mixed (Et, Ez) system on *mesh* at element *order*."""
    n_vert = int(mesh.p.shape[1])
    n_edge = int(mesh.facets.shape[1])
    n_tri = int(mesh.t.shape[1])
    if order == 2:
        return (2 * n_edge + 2 * n_tri) + (n_vert + n_edge)
    return n_edge + n_vert


def mesh_stats(spec, solver_config: dict, wavelength_nm: float) -> dict:
    """Mesh *spec* once with one band's settings and report its size. No solve."""
    from hcf_fem import BodyFittedFEMSolver

    import solver_backend

    fiber = to_fem_fiber(spec)
    band = solver_config["band_settings"][solver_backend.band_metrics.band_label(wavelength_nm)]
    fem_cfg = solver_backend.fem_config(solver_config, band, air_extent_radius(spec))
    solver = BodyFittedFEMSolver(config=fem_cfg)
    regions = solver._build_mesh(fiber, wavelength_nm * 1e-3, pml_active=True)
    mesh = regions.mesh
    return {
        "wavelength_nm": wavelength_nm,
        "triangles": int(mesh.t.shape[1]),
        "vertices": int(mesh.p.shape[1]),
        "estimated_dofs": estimated_dofs(mesh, solver_config["fem_order"]),
        "max_dofs": band["max_dofs"],
        "core_radius_um": fiber.core_radius,
        "radiation_band_from_um": air_extent_radius(spec),
    }


def explain() -> str:
    """The design agent's briefing on the geometry -> FEM mesh conversion.

    Numbers come from solver_backend.solver_config() rather than being retyped,
    so this text cannot drift from the solve it describes.
    """
    try:
        import solver_backend

        cfg = solver_backend.solver_config()
        bands = cfg["band_settings"]
        membrane = ", ".join(f"{b['membrane_mesh_size_um']:.3g}" for b in bands.values()) + " um"
        bulk = ", ".join(f"{b['bulk_mesh_size_um']:.3g}" for b in bands.values()) + " um"
        pml = ", ".join(f"{b['pml_thickness_um']:.3g}" for b in bands.values()) + " um"
        layers = cfg["fem_wall_layers"]
        order = cfg["fem_order"]
        max_dofs = ", ".join(f"{b['max_dofs']:,}" for b in bands.values())
    except Exception:  # a stub solver_backend must not break the briefing
        membrane = bulk = pml = max_dofs = "(see solver_backend.py --config)"
        layers, order = 4, 2

    return f"""Your topology_algorithm.py is meshed by gmsh's OpenCASCADE kernel and solved
with a full-vectorial finite-element mode solver (hcf_fem). Nothing is redrawn or
approximated on the way in.

ELEMENT MAPPING — curves stay curves

    Circle(cx, cy, r)              -> OCC disk                  exact arc
    Ring(cx, cy, r_in, r_out)      -> two OCC disks, fragmented exact arcs
    Polygon(vertices=[...])        -> OCC plane surface         your vertices, verbatim

  Circles and rings are ANALYTIC in the mesher: a tube wall is a true arc, not a
  polyline. Anti-resonant wall thickness is the most loss-sensitive quantity you
  control, and a faceted wall both biases the loss and inflates the mesh.

PAINT ORDER — later elements win

  Unmarked space is GLASS. Elements are painted in the order you add them; every
  mesh triangle takes the material of the LAST element that contains it. The
  cladding from your outermost element out to outer_radius is glass
  automatically — never add a jacket element for it.

  An element that a later element covers COMPLETELY contributes nothing and is
  dropped before meshing, with a note in the evaluation log. If a wall you meant
  to draw does not appear in the loss, look there first.

WHAT IT COSTS YOU

  * Thin Ring walls (<= 3 um) are split into {layers} conforming sub-layers, so a
    wall is resolved through its thickness by layer count, not by tiny triangles.
    Rings are the cheapest way to draw a membrane.
  * A Polygon costs one real geometry edge PER VERTEX and gets NO wall layering:
    a thin polygon wall is resolved by triangle size alone, which is far more
    expensive. geometry_helpers.py samples at n=96; doubling it buys nothing.
  * Mesh scales per band: {membrane} along membranes, {bulk} in the bulk, a
    {pml} cylindrical PML, and a fine radiation band in the outer jacket.
    Element order {order}. The adaptive solver re-meshes toward the walls that
    carry field, up to {max_dofs} unknowns.
  * NESTED designs (tubes inside tubes) often exceed that budget on the FIRST
    mesh. Then no refinement round runs, the metrics carry
    mesh_budget_exhausted_at_iter0=true, and the loss is a coarse screen that
    can read several times too LOW. Compare such designs with each other, not
    with refined ones.

WHAT MAKES THE MODEL FRAGILE

  * Walls that ALMOST touch. A sub-nanometre gap between two tubes is a sliver
    face that the mesher must resolve; either separate them properly or fuse
    them 0.2-0.3 um into each other. Fusing is cheaper and is legal.
  * Self-intersecting polygons — OCC cannot form a surface from one.
    hcf_validate.py rejects these before any solve is paid for.

  The converter never drops an element type it does not recognise: an unknown
  type is a hard error. If your design validates, what you wrote is what is
  solved.

CHECK IT YOURSELF, BEFORE PAYING FOR A SOLVE

    python dataset/fem_geometry.py --dump                 # converted geometry + mesh size
    HCF_COMSOL_DRY_RUN=1 python dataset/hcf_evaluate.py   # meshes every band, solves nothing
    python dataset/hcf_plot.py                            # look at the cross-section"""


def main(argv) -> int:
    parser = argparse.ArgumentParser(add_help=True, description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--explain", action="store_true",
                       help="how your geometry becomes a FEM mesh (default)")
    group.add_argument("--dump", action="store_true",
                       help="print the converted geometry and mesh size for ./topology_algorithm.py")
    args = parser.parse_args(argv)

    if args.dump:
        algo = pathlib.Path("topology_algorithm.py").resolve()
        if not algo.is_file():
            print(f"topology_algorithm.py not found in {pathlib.Path.cwd()}")
            print("Try --explain.")
            return 1
        import json

        import solver_backend

        fiber = load_fiber(algo)
        spec, notes = geometry_spec(fiber)
        for note in notes:
            print("# " + note)
        print(json.dumps(spec_to_json(spec), indent=2))
        cfg = solver_backend.solver_config()
        for wavelength in solver_backend.BAND_WAVELENGTHS_NM:
            stats = mesh_stats(spec, cfg, wavelength)
            flag = ("  <-- exceeds the dof budget: no adaptive refinement will run"
                    if stats["estimated_dofs"] > stats["max_dofs"] else "")
            print(f"# band {wavelength:g} nm: {stats['triangles']:,} triangles, "
                  f"~{stats['estimated_dofs']:,} dofs (budget {stats['max_dofs']:,}), "
                  f"core radius {stats['core_radius_um']:.4g} um{flag}")
        return 0

    print("=== Geometry -> FEM mesh conversion ===")
    print()
    print(explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
