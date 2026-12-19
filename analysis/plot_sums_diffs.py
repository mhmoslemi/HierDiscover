"""Plot a sum–difference set: A, A+A and A−A as circles, and on the number line.

    python -m analysis.plot_sums_diffs runs/sums_diffs-...
    python -m analysis.plot_sums_diffs --json tests/fixtures/sums_diffs_best_construction.json --out best.pdf

Saved runs use the best set recorded by the run, without executing its code.
Circle areas are proportional to the set sizes, and the overlap of A+A with
A−A is to scale. The position of A inside A+A is schematic.
"""

import argparse
import json
import math
from pathlib import Path

from evaluation.sums_diffs import evaluate_solution
from experiment_io import load_best_state_snapshot


BLUE, GREY, ORANGE, INK = "#6aa9dc", "#9a9a9a", "#d9a23a", "#1f1f1f"


def _lens_area(big, small, distance):
    """Area shared by two circles whose centres are `distance` apart."""
    if distance >= big + small:
        return 0.0
    if distance <= abs(big - small):
        return math.pi * min(big, small) ** 2
    a = math.acos((distance**2 + big**2 - small**2) / (2 * distance * big))
    b = math.acos((distance**2 + small**2 - big**2) / (2 * distance * small))
    return big**2 * (a - math.sin(2 * a) / 2) + small**2 * (b - math.sin(2 * b) / 2)


def _centre_distance(big, small, shared):
    """Distance at which the two circles share the area `shared` (bisection)."""
    low, high = abs(big - small), big + small
    for _ in range(60):
        middle = (low + high) / 2
        if _lens_area(big, small, middle) > shared:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def render_set(candidate, output, *, title="Sum–difference set"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle

    values, metrics = evaluate_solution(candidate)
    sums = sorted({a + b for a in values for b in values})
    differences = sorted({a - b for a in values for b in values})
    shared = len(set(sums) & set(differences))

    # Radii in units where the area equals the number of elements.
    radius_a, radius_sum, radius_diff = (
        math.sqrt(count / math.pi) for count in (len(values), len(sums), len(differences)))
    distance = _centre_distance(radius_sum, radius_diff, shared)

    fig, (venn, line) = plt.subplots(
        2, 1, figsize=(6.4, 7.4), gridspec_kw={"height_ratios": [3.2, 1]}, facecolor="white")
    try:
        venn.add_patch(Circle((0, 0), radius_sum, facecolor=BLUE, edgecolor=BLUE, alpha=0.55, linewidth=1.5))
        venn.add_patch(Circle((distance, 0), radius_diff, facecolor=GREY, edgecolor=GREY, alpha=0.35, linewidth=1.5))
        centre_a = (-(radius_sum - radius_a) * 0.6, -0.1 * radius_sum)
        venn.add_patch(Circle(centre_a, radius_a, facecolor=ORANGE, edgecolor="#c8762a", alpha=0.95, linewidth=1.5))
        venn.text(*centre_a, f"A\n{len(values)}", ha="center", va="center", fontsize=12, weight="bold", color=INK)
        venn.text(-0.3 * radius_sum, 1.08 * radius_sum, f"A+A  {len(sums)}", ha="center", va="bottom",
                  fontsize=12, weight="bold", color="#2f6fa8")
        venn.text(distance + 0.3 * radius_diff, 1.08 * radius_diff, f"A−A  {len(differences)}", ha="center",
                  va="bottom", fontsize=12, weight="bold", color="#5c5c5c")
        left, right = -radius_sum, max(radius_sum, distance + radius_diff)
        top = max(radius_sum, radius_diff)
        pad = 0.08 * (right - left)
        venn.set_xlim(left - pad, right + pad)
        venn.set_ylim(-top - pad, 1.25 * top + pad)
        venn.set_aspect("equal")
        venn.axis("off")
        venn.set_title(f"{title}\nC(A) = {metrics['c_value']:.6f}", fontsize=14, weight="bold", color=INK)

        for row, (label, points, colour) in enumerate(
                (("A−A", differences, GREY), ("A+A", sums, BLUE), ("A", values, ORANGE))):
            line.eventplot(points, lineoffsets=row, linelengths=0.8, linewidths=0.6, colors=colour)
        line.set_yticks(range(3), ["A−A", "A+A", "A"])
        line.set_xlabel(f"integers  ({shared} shared by A+A and A−A)")
        for side in ("top", "right", "left"):
            line.spines[side].set_visible(False)
        line.tick_params(axis="y", length=0)

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(output, dpi=220, facecolor="white")
        fig.savefig(output.with_suffix(".png"), dpi=220, facecolor="white")
    finally:
        plt.close(fig)
    return metrics


def plot_best(run_dir, *, max_step=None, output=None):
    run_dir = Path(run_dir)
    snapshot = load_best_state_snapshot(run_dir, max_step=max_step)
    if snapshot is None or not snapshot.get("construction"):
        raise SystemExit(f"No saved best set in {run_dir}")
    output = output or run_dir / "sums_diffs_solution.pdf"
    metrics = render_set(snapshot["construction"], output,
                         title=f"Best set through step {snapshot['completed_step']}")
    print(f"C(A)={metrics['c_value']:.12f} |A|={metrics['set_size']} -> {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", nargs="?", type=Path)
    parser.add_argument("--json", dest="set_json", type=Path,
                        help="plot a saved set: a JSON list, or an object with a `values` list")
    parser.add_argument("--out", type=Path, help="output PDF; a PNG is saved beside it")
    parser.add_argument("--max-step", type=int, default=None)
    args = parser.parse_args()
    if args.set_json is not None:
        saved = json.loads(args.set_json.read_text())
        candidate = saved["values"] if isinstance(saved, dict) else saved
        metrics = render_set(candidate, args.out or args.set_json.with_suffix(".plot.pdf"))
        print(f"C(A)={metrics['c_value']:.12f} |A|={metrics['set_size']}")
    elif args.run_dir is not None:
        plot_best(args.run_dir, max_step=args.max_step, output=args.out)
    else:
        parser.error("give a run directory or --json")


if __name__ == "__main__":
    main()
