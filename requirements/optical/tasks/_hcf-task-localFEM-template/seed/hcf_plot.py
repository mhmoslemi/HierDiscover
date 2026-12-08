"""Render the cross-section of ``./topology_algorithm.py`` to a PNG.

FIXED FILE — do not fork this per task variant.

Run from the workspace root::

    python dataset/hcf_plot.py            # writes cross_section.png
    python dataset/hcf_plot.py --out my.png

The plot is captured into the LNR stage snapshot, so regenerate it after every
successful evaluation to keep a visual record of the design. It is also the
cheapest way to catch a design that is not what you thought you wrote — look at
it before paying for a solve.

WHAT IT DRAWS. The FINAL painted material map, replayed in the same order and
with the same last-wins rule the FEM mesher uses, so a wall that a later
element erased is missing from this picture too. That is the point: if a tube
you meant to draw is not here, it will not be in the model either.

This module has no external plotting dependency beyond matplotlib — the shapes
come from each element's own ``to_shapely()``.
"""

import argparse
import pathlib
import sys
import traceback

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

import matplotlib

matplotlib.use("Agg")  # headless; must precede any pyplot import
import matplotlib.pyplot as plt  # noqa: E402

_GLASS = "#9fb6c8"
_AIR = "#ffffff"
_EDGE = "#33475b"


def _draw(ax, geometry, colour, zorder):
    """Fill one Shapely geometry, holes included."""
    if geometry is None or geometry.is_empty:
        return
    if geometry.geom_type == "Polygon":
        path = [list(geometry.exterior.coords)] + [list(r.coords) for r in geometry.interiors]
        codes, verts = [], []
        for ring in path:
            codes += [matplotlib.path.Path.MOVETO] + \
                     [matplotlib.path.Path.LINETO] * (len(ring) - 2) + \
                     [matplotlib.path.Path.CLOSEPOLY]
            verts += list(ring)
        patch = matplotlib.patches.PathPatch(
            matplotlib.path.Path(verts, codes), facecolor=colour,
            edgecolor=_EDGE, linewidth=0.4, zorder=zorder)
        ax.add_patch(patch)
    else:
        for part in getattr(geometry, "geoms", ()):
            _draw(ax, part, colour, zorder)


def render(fiber, out_path):
    from shapely.geometry import Point

    radius = float(fiber.outer_radius)
    fig, ax = plt.subplots(figsize=(6, 6))

    # The cladding disc is glass by default; elements paint over it in order.
    try:
        disc = Point(0, 0).buffer(radius, quad_segs=256)
    except TypeError:  # pragma: no cover - Shapely < 2
        disc = Point(0, 0).buffer(radius, resolution=256)
    _draw(ax, disc, _GLASS, zorder=0)

    for index, element in enumerate(fiber.elements, start=1):
        material = fiber._get_element_material(element)
        _draw(ax, element.to_shapely(), _AIR if material == "air" else _GLASS,
              zorder=index)

    ax.add_patch(plt.Circle((0, 0), radius, fill=False, edgecolor=_EDGE,
                            linewidth=1.2, zorder=len(fiber.elements) + 1))
    margin = radius * 0.04
    ax.set_xlim(-radius - margin, radius + margin)
    ax.set_ylim(-radius - margin, radius + margin)
    ax.set_aspect("equal")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_title(f"outer_radius = {radius:g} um, {len(fiber.elements)} elements")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="cross_section.png")
    args = parser.parse_args()

    algo = pathlib.Path("topology_algorithm.py").resolve()
    if not algo.is_file():
        print(f"topology_algorithm.py not found in {pathlib.Path.cwd()}")
        return 1

    try:
        # exec() from source, NOT importlib (a stale __pycache__ entry can
        # survive a same-size same-second edit and would plot the OLD design).
        import hcf_validate

        fiber = hcf_validate.load_fiber(algo)
        out = pathlib.Path(args.out).resolve()
        render(fiber, out)
        print("Saved cross-section to %s" % args.out)
        return 0
    except Exception:
        print("Plot failed:")
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
