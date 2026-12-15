"""Plot the exact evaluated optical geometry, with a magnified interface detail.

    python -m analysis.plot_optical_fiber runs/optical_fiber-...
    python -m analysis.plot_optical_fiber --file examples/optical_fiber/six_tube.py
    python -m analysis.plot_optical_fiber --json tests/optical_fiber_solution.quick.json

Saved runs use geometry from the winning rollout, without executing its code.
The --file option constructs and validates geometry only; it never runs FEM.
"""

import argparse
import json
from pathlib import Path

from analysis.optical_metrics import read_optical_metrics, optical_metric_rows
from evaluation.optical_fiber import geometry_from_data, geometry_program
from experiment_io import load_best_state_snapshot


def _material_map(geometry):
    from shapely.geometry import Point

    fiber = geometry_from_data(geometry)
    disc = Point(0, 0).buffer(fiber.outer_radius, quad_segs=256)
    glass = disc
    for element in fiber.elements:
        shape = element.to_shapely().intersection(disc)
        glass = glass.difference(shape) if element.material == "air" else glass.union(shape)
    return fiber, disc, glass


def render_geometry(geometry, output, *, score=None, title="Best optical fiber",
                    subtitle="Fiber cross-section  |  1530 / 1570 nm benchmark", caption=None,
                    metrics=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Patch, PathPatch, Rectangle
    from matplotlib.path import Path as PlotPath
    from matplotlib.ticker import MaxNLocator
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
    from shapely.geometry import Point
    from shapely.geometry.polygon import orient
    from shapely.ops import nearest_points

    fiber, disc, glass = _material_map(geometry)
    metrics = read_optical_metrics(metrics)
    if glass.is_empty:
        raise ValueError("The cross-section contains no glass")
    radius = float(fiber.outer_radius)
    ink, muted, blue, amber = "#183749", "#596e7b", "#a8d2e3", "#c58b29"
    fig = plt.figure(figsize=(12.0, 7.5), facecolor="white")
    try:
        fig.text(.065, .94, title, fontsize=23, weight="bold", color=ink)
        fig.text(.065, .898, subtitle, fontsize=12, color=muted)
        full = fig.add_axes([.065, .13, .55, .69])
        detail = fig.add_axes([.705, .445, .25, .35])

        def draw(axis):
            polygons = [glass] if glass.geom_type == "Polygon" else list(glass.geoms)
            for polygon in polygons:
                if polygon.geom_type != "Polygon":
                    continue
                polygon = orient(polygon)
                vertices, codes = [], []
                for ring in (polygon.exterior, *polygon.interiors):
                    coordinates = list(ring.coords)
                    vertices.extend(coordinates)
                    codes.extend([PlotPath.MOVETO] + [PlotPath.LINETO] * (len(coordinates) - 2)
                                 + [PlotPath.CLOSEPOLY])
                axis.add_patch(PathPatch(PlotPath(vertices, codes), facecolor=blue,
                                         edgecolor=ink, linewidth=.65))
            axis.set_aspect("equal")
            axis.set_facecolor("white")
            axis.set_xlabel("x (µm)", fontsize=11, color=muted)
            axis.set_ylabel("y (µm)", fontsize=11, color=muted)
            axis.tick_params(labelsize=10, colors=muted, length=3)
            for spine in axis.spines.values():
                spine.set_color("#ced9df")
            axis.xaxis.set_major_locator(MaxNLocator(5))
            axis.yaxis.set_major_locator(MaxNLocator(5))

        draw(full)
        full.set_xlim(-1.09 * radius, 1.09 * radius)
        full.set_ylim(-1.09 * radius, 1.09 * radius)
        full.set_title("Cross-section", loc="left", fontsize=13, weight="bold", color=ink, pad=12)
        full.add_artist(AnchoredSizeBar(full.transData, 10, "10 µm", "lower left",
                                       pad=.5, color=ink, frameon=False, size_vertical=.12,
                                       fontproperties=FontProperties(size=10)))

        # Find an actual glass–air interface in the final material map.
        boundary = glass.boundary.intersection(disc.buffer(-radius * .001))
        if boundary.is_empty:
            boundary = glass.boundary
        point = nearest_points(Point(0, 0), boundary)[1]
        half = radius * .06
        draw(detail)
        detail.set_xlim(point.x - half, point.x + half)
        detail.set_ylim(point.y - half, point.y + half)
        detail.xaxis.set_major_locator(MaxNLocator(3))
        detail.yaxis.set_major_locator(MaxNLocator(3))
        detail.set_title("Interface detail", loc="left", fontsize=13, weight="bold", color=ink, pad=12)
        for spine in detail.spines.values():
            spine.set_color(amber)
        detail.add_artist(AnchoredSizeBar(detail.transData, 1, "1 µm", "lower left",
                                         pad=.45, color=ink, frameon=False, size_vertical=.025,
                                         fontproperties=FontProperties(size=9)))
        full.add_patch(Rectangle((point.x - half, point.y - half), 2 * half, 2 * half,
                                 fill=False, edgecolor=amber, linewidth=1.5, zorder=5))

        fig.legend(handles=[Patch(facecolor=blue, edgecolor=ink, label="Silica glass"),
                            Patch(facecolor="white", edgecolor=ink, label="Air")],
                   loc="upper left", bbox_to_anchor=(.695, .355), frameon=False,
                   ncol=2, fontsize=11, handlelength=1.3, columnspacing=1.5)
        if metrics:
            fig.text(.065, .035, f"Outer diameter: {2 * radius:g} µm  |  Geometry elements: {len(fiber.elements)}",
                     fontsize=10.5, color=muted)
            table_axis = fig.add_axes([.655, .17, .33, .135])
            table_axis.axis("off")
            def component(label, name):
                value = metrics.get(f"band_{label.split()[0]}_{name}")
                return "—" if value is None else f"{value:.4g}"
            table = table_axis.table(
                cellText=[[label, component(label, "confinement_loss_dB_km"),
                           component(label, "surface_scattering_loss_dB_km"), f"{loss:.4g}", f"{homer:.4g}"]
                          for label, loss, homer in optical_metric_rows(metrics)],
                colLabels=["λ", "CL", "SSL", "Total", "HOMER"],
                colWidths=[.24, .18, .18, .18, .22], cellLoc="right", bbox=[0, 0, 1, 1],
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            fig.text(.655, .145, "CL + SSL = total loss (dB/km); HOMER in dB", fontsize=8, color=muted)
            convergence = []
            for band in ("1530", "1570"):
                flag = metrics.get(f"band_{band}_adaptive_converged")
                status = "unknown" if flag is None else ("yes" if flag else "no")
                limited = metrics.get(f"band_{band}_mesh_budget_exhausted_at_iter0")
                convergence.append(f"{band}: {status}" + (" (budget limited)" if limited else ""))
            fig.text(.655, .025, "Mesh converged · " + " / ".join(convergence), fontsize=8, color=muted)
            for (row, column), cell in table.get_celld().items():
                cell.set_edgecolor("#ced9df")
                cell.get_text().set_color(ink)
                if row in (0, 3):
                    cell.set_facecolor("#eef5f8")
                    cell.get_text().set_weight("bold")
        else:
            fig.text(.705, .245, f"Outer diameter: {2 * radius:g} µm\n"
                     f"Geometry elements: {len(fiber.elements)}",
                     fontsize=12, color=ink, linespacing=1.7)
        if caption is None:
            caption = ("Geometry example\nNo FEM score measured" if score is None else
                       f"Final Validation Score: {score:.7g}\nLower is better")
        fig.text(.705, .08 if metrics else .135, caption, fontsize=11, color=muted, linespacing=1.7)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        for path in dict.fromkeys((output, output.with_suffix(".svg"))):
            temporary = path.with_suffix(path.suffix + ".tmp")
            fig.savefig(temporary, format=path.suffix.lstrip("."), dpi=220, facecolor="white")
            temporary.replace(path)
        output.with_suffix(".json").write_text(json.dumps({
            "geometry": geometry, "raw_score": score, **metrics,
        }, indent=2, allow_nan=False) + "\n")
        return output
    finally:
        plt.close(fig)


def plot_best(run_dir, *, max_step=None, output=None):
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    if config.get("problem") != "optical_fiber":
        raise ValueError(f"{run_dir} is not an optical_fiber run")
    best = load_best_state_snapshot(run_dir, max_step=max_step)
    if best is None or best.get("raw_score") is None:
        return None
    found_dir = run_dir / f"step{best['found_step']:02d}"
    for path in sorted(found_dir.glob("*.meta.json")):
        meta = json.loads(path.read_text())
        if meta.get("node_id") != best["state_id"]:
            continue
        geometry = meta.get("geometry")
        if isinstance(geometry, str):
            geometry = json.loads(geometry)
        if not isinstance(geometry, dict):
            break
        return render_geometry(geometry, output or run_dir / "best_optical_fiber.png",
                               score=float(best["raw_score"]), metrics=read_optical_metrics(meta))
    raise ValueError("The winning rollout has no saved geometry; the plot was not regenerated")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--file", type=Path, help="construct and plot a program without FEM")
    inputs.add_argument("--json", dest="geometry_json", type=Path, help="plot saved geometry without executing code")
    parser.add_argument("--out", type=Path, help="output image; an SVG and geometry JSON are also saved")
    parser.add_argument("--max-step", type=int, default=None)
    args = parser.parse_args()
    if sum(map(bool, (args.run_dir, args.file, args.geometry_json))) != 1:
        parser.error("provide a run directory, --file, or --json")
    try:
        if args.geometry_json:
            payload = json.loads(args.geometry_json.read_text())
            output = args.out or args.geometry_json.with_suffix(".plot.png")
            if output.with_suffix(".json").resolve() == args.geometry_json.resolve():
                raise ValueError("Choose a different output name to preserve the input JSON")
            score = payload.get("raw_score")
            subtitle, caption = "Fiber cross-section from saved geometry", None
            if payload.get("benchmark_comparable") is False:
                score = None
                value = payload.get("value", {})
                subtitle = (f"{value['wavelength_nm']:g} nm  |  FEM order {value['fem_order']}"
                            "  |  Quick smoke test")
                caption = "Quick smoke test\nNot a full benchmark evaluation"
            elif score is None:
                caption = "Saved geometry\nNo benchmark score supplied"
            output = render_geometry(payload.get("geometry", payload), output, score=score,
                                     title="Optical fiber solution", subtitle=subtitle, caption=caption,
                                     metrics=read_optical_metrics(payload))
        elif args.file:
            from evaluation.sandbox import run_code

            result = run_code(geometry_program(args.file.read_text()), "run_geometry", 60, max_cpus=1)
            if not result["ok"]:
                raise ValueError(result.get("error", "geometry construction failed"))
            geometry = result["value"]
            fiber = geometry_from_data(geometry)
            from hcf_validate import validate

            validation = validate(fiber, check_duplicate=False)
            if not validation["ok"]:
                raise ValueError(str(validation["errors"]))
            output = render_geometry(geometry, args.out or args.file.with_suffix(".png"),
                                     title="Hollow-core optical fiber · Example")
        else:
            output = plot_best(args.run_dir, max_step=args.max_step, output=args.out)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(f"Saved {output}" if output is not None else "No evaluated optical geometry to plot yet")


if __name__ == "__main__":
    main()
