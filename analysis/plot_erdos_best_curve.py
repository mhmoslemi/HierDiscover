#!/usr/bin/env python3
"""Plot the best valid raw score seen through every training step.

Usage:
    python -m analysis.plot_erdos_best_curve runs/tmo123
    python3 -m analysis.plot_erdos_best_curve runs/tmo123 --out figures/progress.pdf
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

from config_validation import AHC_PROBLEMS
from evaluation.ahc_reporting import PUBLIC_CASE_COUNT, total_from_mean

# Match the numeric part of folder names such as "step03".
_STEP_RE = re.compile(r"step(\d+)")
_PRINT_TARGET_RE = re.compile(
    r"Print/SOTA target:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

# CVD-friendly palette and paper-style surface from the reference plot.
BLUE = "#2a78d6"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
INK_MUTED = "#8a8985"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"


def _finite_float(value):
    """Convert a value to a finite float, or return None if it is invalid."""
    # Convert strings and numeric values to a float.
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    # Reject NaN and infinity because they cannot be plotted as valid scores.
    return value if math.isfinite(value) else None


def _step_number(meta, path: Path):
    """Read the step from metadata, falling back to the parent folder name."""
    # Prefer the explicit step stored in the rollout metadata.
    try:
        return int(meta["step"])
    except (KeyError, TypeError, ValueError):
        # Older metadata may omit it, so extract it from a "stepXX" folder.
        match = _STEP_RE.search(path.parent.name)
        return int(match.group(1)) if match else None


def _raw_score(meta, problem):
    """Return the raw metric, including old Erdos reward-only metadata."""
    # Use the stored raw score when it is present and finite.
    raw = _finite_float(meta.get("raw_score"))
    if raw is not None:
        return raw

    # Fall back to reward for metadata written by older runs.
    reward = _finite_float(meta.get("reward"))
    if problem == "erdos" and reward is not None and reward > 0:
        # problems/erdos.py uses reward = 1 / (1e-8 + c5_bound).
        return (1.0 / reward) - 1e-8
    return None


def _run_info(run_dir):
    """Return config plus the metric name and optimization direction."""
    # Load the run configuration when it exists; otherwise use an empty config.
    config_path = Path(run_dir) / "config.json"
    try:
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        config = {}

    # Normalize the problem names before choosing the plotted metric.
    problem = str(config.get("problem", "unknown")).strip().lower()
    problem_type = str(config.get("problem_type", "")).strip().lower()

    # Return the display metric and whether larger values are better.
    if problem in ("circle_packing", "circle", "circles"):
        return config, problem, "sum of radii", True
    if problem == "hadamard":
        return config, problem, "determinant ratio", True
    if problem == "sums_diffs":
        return config, problem, "sum–difference ratio", True
    if problem in {"ahc039", "ahc058"}:
        return config, problem, "mean public-case score", True
    if problem in ("erdos", "erdos_min_overlap", "erdos_minimum_overlap"):
        return config, "erdos", "C₅ bound", False
    if problem == "optical_fiber":
        return config, problem, "Final Validation Score", False
    if problem in ("denoising", "single_cell", "single_cell_analysis", "scrna"):
        return config, problem, "MSE", False
    if problem in ("ac1", "ac2", "ac_inequalities", "autocorrelation",
                   "autocorrelation_inequalities"):
        kind = problem if problem in ("ac1", "ac2") else (problem_type or "ac1")
        return config, problem, ("lower bound" if kind == "ac2" else "upper bound"), kind == "ac2"
    if problem in ("gpu_mode", "kernel", "kernel_engineering", "trimul",
                   "mla_decode_nvidia", "mla"):
        return config, problem, "runtime (microseconds)", False

    # Unknown/custom problems still work: reward has a repository-wide
    # higher-is-better contract. The plotted metric is therefore reward.
    return config, problem, "reward", True


def _display_target(config, run_dir=None):
    """Return the display/SOTA target without changing the prompt target.

    AHC resumes may change the display reference, so prefer their latest
    logged value over the immutable starting configuration. Other older run
    snapshots may omit ``target_print``; their log supplies the fallback.
    """
    if (config.get("problem") in {"denoising", "single_cell", "single_cell_analysis", "scrna"}
            and config.get("dataset", "ttt") == "ttt"):
        from prompts.task.denoising import TARGET
        return TARGET
    target = _finite_float(config.get("target_print"))
    if run_dir is not None and (target is None or config.get("problem") in AHC_PROBLEMS):
        setting_log = Path(run_dir) / "setting.log"
        try:
            matches = _PRINT_TARGET_RE.findall(setting_log.read_text(
                encoding="utf-8", errors="replace"))
        except OSError:
            matches = []
        for value in reversed(matches):
            logged_target = _finite_float(value)
            if logged_target is not None:
                target = logged_target
                break
    if target is None:
        target = _finite_float(config.get("target"))
    return target


def _load_best_curve(run_dir, max_step=None):
    """Load curve values and optional independent TriMul reporting statistics."""
    # Validate the requested run directory.
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError(f"not a directory: {run_dir}")

    # Determine which score to read and whether to minimize or maximize it.
    config, problem, metric_name, maximize = _run_info(run_dir)

    # Collect the best valid rollout found inside each training step. These
    # files are also used to count valid evaluations and support old runs that
    # predate authoritative per-step summaries.
    best_by_step = {}
    summary_best_by_step = {}
    summary_cumulative_by_step = {}
    seen_steps = set()
    valid_count = 0
    pattern = "step*/step*_group*_rollout*.meta.json"
    for path in sorted(run_dir.glob(pattern)):
        # Skip rollout files that cannot be read or decoded.
        try:
            meta = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue

        # Skip metadata without a usable, non-negative step number.
        step = _step_number(meta, path)
        if step is None or step < 0:
            continue
        if max_step is not None and step > max_step:
            continue
        seen_steps.add(step)

        # Only valid rollouts are allowed to affect the curve.
        if not meta.get("valid"):
            continue

        # Read reward directly for custom problems, otherwise use the raw metric.
        score = (_finite_float(meta.get("reward")) if metric_name == "reward"
                 else _raw_score(meta, problem))
        if score is None:
            continue

        # Keep only the best score within this step.
        valid_count += 1
        choose = max if maximize else min
        initial = -math.inf if maximize else math.inf
        best_by_step[step] = choose(best_by_step.get(step, initial), score)

    # Completed step summaries carry the sampler's independent best-ever raw
    # record. Unlike a metadata-only cumulative minimum/maximum, this includes
    # a seed that remains unbeaten and a better stochastic realization removed
    # later by exact-code deduplication or archive pruning.
    step_key = ("step_best_reward" if metric_name == "reward"
                else "step_best_raw_score")
    cumulative_key = ("best_seen_reward" if metric_name == "reward"
                      else "best_seen_raw_score")
    for path in sorted(run_dir.glob("step*/step*.summary.json")):
        try:
            summary = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        step = _step_number(summary, path)
        if step is None or step < 0:
            continue
        if max_step is not None and step > max_step:
            continue
        seen_steps.add(step)
        step_score = _finite_float(summary.get(step_key))
        if step_score is not None:
            summary_best_by_step[step] = step_score
        cumulative_score = _finite_float(summary.get(cumulative_key))
        if cumulative_score is not None:
            summary_cumulative_by_step[step] = cumulative_score

    # Evaluation snapshots are authoritative while the adapter update is still running.
    for path in sorted(run_dir.glob("step*/step*.best.json")):
        try:
            snapshot = json.loads(path.read_text())
            step = int(snapshot["completed_step"])
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            continue
        if step < 0 or (max_step is not None and step > max_step):
            continue
        score = _finite_float(snapshot.get(
            "reward" if metric_name == "reward" else "raw_score"))
        if score is not None:
            seen_steps.add(step)
            summary_cumulative_by_step.setdefault(step, score)

    # Stop with a clear error when there is no usable completed-step data.
    if not seen_steps:
        raise ValueError(f"no completed step data found under {run_dir}/step*/")
    if not best_by_step and not summary_cumulative_by_step:
        raise ValueError(
            "the run contains no valid rollout or best-seen numeric score")

    # Prefer the saved step summary, then fall back to the rollout scan.
    steps = list(range(0, max(seen_steps) + 1))
    per_step = [
        summary_best_by_step.get(step, best_by_step.get(step, math.nan))
        for step in steps
    ]

    # Prefer each completed summary's authoritative cumulative best. Derive a
    # value only when plotting an older or partially written run without one.
    cumulative = []
    best = -math.inf if maximize else math.inf
    choose = max if maximize else min
    for step, value in zip(steps, per_step):
        saved_best = summary_cumulative_by_step.get(step)
        if saved_best is not None:
            best = saved_best
        elif math.isfinite(value):
            best = choose(best, value)
        cumulative.append(best if math.isfinite(best) else math.nan)
    reporting = None
    if (problem == "trimul" or
            (problem in ("gpu_mode", "kernel", "kernel_engineering")
             and config.get("problem_type", "trimul") == "trimul")):
        from runtime.trimul_reporting import curve_statistics

        reporting = curve_statistics(run_dir, steps)
        if reporting is not None:
            def mean(point, key):
                report = point.get(key)
                return report["mean_us"] if report and report["status"] == "complete" else math.nan

            cumulative = [mean(point, "best_seen") for point in reporting]
            per_step = [mean(point, "step_best") for point in reporting]
    return steps, cumulative, per_step, valid_count, reporting


def load_best_curve(run_dir, max_step=None):
    """Return steps, incumbent values, step-best values, and valid rollout count.

    TriMul uses independent reporting means when available. Its incumbent still
    follows the original search scores, so these means need not be monotonic.
    """
    return _load_best_curve(run_dir, max_step)[:4]


def improvement_indices(values, min_delta, maximize=False):
    """Indices where the running best improves by at least ``min_delta``."""
    # Compare each finite value with the last improvement that received a label.
    out = []
    previous_labeled = None
    for i, value in enumerate(values):
        if not math.isfinite(value):
            continue
        delta = value - previous_labeled if maximize and previous_labeled is not None else (
            previous_labeled - value if previous_labeled is not None else math.inf
        )
        if previous_labeled is None or delta >= min_delta:
            out.append(i)
            previous_labeled = value
    return out


def plateau_index(values, tol=5e-10, maximize=False):
    """First step whose value equals the final best at displayed precision."""
    # The last finite value is the final best value of the cumulative curve.
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return None
    final = finite[-1]

    # Find the earliest step that reached that final value within tolerance.
    for i, value in enumerate(values):
        reached = value >= final - tol if maximize else value <= final + tol
        if math.isfinite(value) and reached:
            return i
    return None


def halo(ax, x, y, color, base=9.5):
    """Soft glow around the point where the run reaches its final score."""
    # Draw increasingly small transparent circles behind the point.
    for mult, alpha in ((3.6, 0.06), (2.8, 0.09), (2.1, 0.14), (1.5, 0.22)):
        ax.plot([x], [y], ls="none", marker="o", ms=base * mult,
                color=color, alpha=alpha, mec="none", zorder=3)
    # Add an outline around the center of the glow.
    ax.plot([x], [y], ls="none", marker="o", ms=base * 2.05,
            mfc="none", mec=color, mew=1.3, alpha=0.55, zorder=6)


def place_labels(fig, ax, annotations, direction="up", pad=3.0):
    """Lay labels out without overlaps while preserving vertical order."""
    # Nothing needs to be adjusted when there are no labels.
    if not annotations:
        return

    # Render once so every annotation has a measurable pixel bounding box.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pixels_per_point = fig.dpi / 72.0
    boxes = [annotation.get_window_extent(renderer) for annotation in annotations]
    down = direction == "down"
    axes_box = ax.get_window_extent(renderer)
    order = sorted(range(len(annotations)), key=lambda i: boxes[i].y0,
                   reverse=down)
    placed = []

    def slide(box, go_down):
        """Move one label vertically until it no longer overlaps a placed label."""
        x0, x1 = box.x0 - pad, box.x1 + pad
        y0, y1 = box.y0, box.y1
        height = y1 - y0
        for _ in range(len(annotations) + 1):
            collision = False
            for px0, px1, py0, py1 in placed:
                if x1 > px0 and x0 < px1 and y1 + pad > py0 and y0 - pad < py1:
                    if go_down:
                        y1, y0 = py0 - pad, py0 - pad - height
                    else:
                        y0, y1 = py1 + pad, py1 + pad + height
                    collision = True
            if not collision:
                break
        return x0, x1, y0, y1

    # Place labels in vertical order, reversing the order when moving downward.
    for i in order:
        box = boxes[i]
        x0, x1, y0, y1 = slide(box, down)

        # Try the opposite direction if the first position leaves the axes.
        if ((down and y0 < axes_box.y0 + 2)
                or (not down and y1 > axes_box.y1 - 2)):
            fx0, fx1, fy0, fy1 = slide(box, not down)
            if axes_box.y0 + 2 <= fy0 and fy1 <= axes_box.y1 - 2:
                x0, x1, y0, y1 = fx0, fx1, fy0, fy1
        dx, dy = annotations[i].xyann
        annotations[i].xyann = (dx, dy + (y0 - box.y0) / pixels_per_point)
        placed.append((x0, x1, y0, y1))

    # Render again, then pull any remaining out-of-bounds label inside the axes.
    fig.canvas.draw()
    for annotation in annotations:
        box = annotation.get_window_extent(renderer)
        shift = 0.0
        if box.y1 > axes_box.y1 - 2:
            shift = (axes_box.y1 - 2) - box.y1
        elif box.y0 < axes_box.y0 + 2:
            shift = (axes_box.y0 + 2) - box.y0
        if shift:
            dx, dy = annotation.xyann
            annotation.xyann = (dx, dy + shift / pixels_per_point)
    fig.canvas.draw()


def config_caption(run_dir, valid_count, metric_name, maximize, max_step=None):
    """Compact subtitle containing the settings that define this run."""
    # Reload the config values used in the subtitle.
    config_path = Path(run_dir) / "config.json"
    try:
        config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        config = {}
    model = Path(str(config.get("model_name") or config.get("coder_model_name") or "?")).name
    groups = config.get("groups_per_step", "?")
    size = config.get("group_size", "?")
    problem = config.get("problem", "unknown")
    if problem in AHC_PROBLEMS:
        for path in sorted(Path(run_dir).glob("step*/step*.parents.json"), reverse=True):
            try:
                step = _step_number({}, path)
                if step is None or (max_step is not None and step > max_step):
                    continue
                rollout = json.loads(path.read_text())["rollout_config"]
                groups, size = rollout["groups_per_step"], rollout["group_size"]
                break
            except (OSError, ValueError, KeyError, TypeError):
                continue

    # Combine the main run settings into one line.
    budget_label = "latest: " if problem in AHC_PROBLEMS else ""
    return (f"{problem} · {metric_name} · {model} · {budget_label}{groups} groups × {size} "
            f"rollouts · {valid_count:,} valid rollouts")


def plot_best_curve(run_dir, output=None, title=None, min_label_delta=1e-5,
                    max_step=None, ahc_score="mean", target_print=None):
    """Load a run and save its best-so-far curve as a PDF."""
    # Load the problem settings and score history.
    run_dir = Path(run_dir)
    config, problem, metric_name, maximize = _run_info(run_dir)
    if ahc_score not in {"mean", "sum"}:
        raise ValueError("ahc_score must be mean or sum")
    if ahc_score == "sum" and problem not in AHC_PROBLEMS:
        raise ValueError("--ahc-score sum requires an AHC run")
    steps, cumulative, per_step, valid_count, reporting = _load_best_curve(
        run_dir, max_step=max_step)
    if not any(math.isfinite(value) for value in cumulative):
        raise ValueError("no complete best-candidate measurements to plot")
    if ahc_score == "sum":
        cumulative = [total_from_mean(value) if math.isfinite(value) else value for value in cumulative]
        per_step = [total_from_mean(value) if math.isfinite(value) else value for value in per_step]
        metric_name = f"total public-case score ({PUBLIC_CASE_COUNT} cases)"

    # Import plotting dependencies only when a plot is requested.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
        from matplotlib.ticker import FormatStrFormatter, MaxNLocator, StrMethodFormatter
    except ImportError as exc:
        raise ValueError(
            "matplotlib is required to render the plot; install it with "
            "`pip install matplotlib`"
        ) from exc

    # Optionally trim the data to the requested final training step.
    if max_step is not None:
        keep = [i for i, step in enumerate(steps) if step <= max_step]
        steps = [steps[i] for i in keep]
        cumulative = [cumulative[i] for i in keep]
        per_step = [per_step[i] for i in keep]
        if reporting is not None:
            reporting = [reporting[i] for i in keep]
        if not steps or not any(math.isfinite(v) for v in cumulative):
            raise ValueError(f"no valid score at or before step {max_step}")

    # Choose the improvements to mark and ensure the final plateau is included.
    improvements = improvement_indices(cumulative, min_label_delta, maximize)
    final_index = plateau_index(cumulative, maximize=maximize)
    if reporting is not None:
        # Mark changes of the search-selected kernel, even if its repeated mean
        # increases. Taking another cumulative minimum would select on noise.
        improvements, previous_identity = [], None
        for index, (value, point) in enumerate(zip(cumulative, reporting)):
            if not math.isfinite(value):
                continue
            report = point["best_seen"]
            identity = (report["code_sha256"], report["found_step"])
            if identity != previous_identity:
                improvements.append(index)
                previous_identity = identity
        final_index = improvements[-1] if improvements and math.isfinite(cumulative[-1]) else None
    if final_index is not None and final_index not in improvements:
        improvements = sorted(improvements + [final_index])

    # Create the figure and apply the shared visual style.
    fig, ax = plt.subplots(figsize=(14.5, 6.4), dpi=150, facecolor="none")
    fig.subplots_adjust(left=0.075, right=0.982, top=0.84, bottom=0.13)
    ax.set_facecolor("none")
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_SOFT, labelsize=9)

    # Remove missing values before drawing the line and its point markers.
    finite_points = [(step, value) for step, value in zip(steps, cumulative)
                     if math.isfinite(value)]
    xs = [point[0] for point in finite_points]
    ys = [point[1] for point in finite_points]
    line_x, line_y = (steps, cumulative) if reporting is not None else (xs, ys)
    ax.plot(line_x, line_y, color=BLUE, linewidth=2.2, solid_capstyle="round", zorder=4)
    ax.plot(xs, ys, ls="none", marker="o", ms=4.8, color=BLUE,
            mec=SURFACE, mew=1.0, zorder=5)
    uncertainty_limits = []
    std_bars = None
    if reporting is not None:
        errors = [(step, value, point["best_seen"]["std_us"])
                  for step, value, point in zip(steps, cumulative, reporting)
                  if math.isfinite(value)]
        # Small timing deviations can fit entirely inside the highlighted
        # markers. Draw opaque, contrasting caps above those markers/halos,
        # while keeping the vertical extent exactly mean +/- one measured SD.
        std_bars = ax.errorbar(
            [x for x, _, _ in errors], [y for _, y, _ in errors],
            yerr=[std for _, _, std in errors], fmt="none", ecolor=INK_SOFT,
            elinewidth=1.8, capsize=6, capthick=1.8, zorder=6.5,
            label="±1 standard deviation")
        uncertainty_limits = [bound for _, y, std in errors for bound in (y - std, y + std)]

    # Plot the problem's display-only SOTA threshold when configured. Fall
    # back to the prompt target for older run directories. Never hard-code an
    # Erdos value here: this renderer is shared by Erdos, AC1, and AC2.
    target = (_display_target(config, run_dir) if target_print is None
              else _finite_float(target_print))
    if ahc_score == "sum":
        target = total_from_mean(target)

    # Draw the target as a dashed horizontal reference line.
    if target is not None:
        ax.axhline(target, color=INK_MUTED, linewidth=1.2,
                   linestyle=(0, (5, 4)), zorder=2)
        target_label = f"{target:,.0f}" if ahc_score == "sum" else f"{target:.9f}"
        ax.text(steps[0] + 0.15, target, f"target  {target_label}",
                va="top" if problem in AHC_PROBLEMS else "bottom",
                ha="left", fontsize=9, color=INK_SOFT, zorder=3)

    # Mark meaningful improvements and create labels for selected points.
    annotations = []
    for order, index in enumerate(improvements):
        x, y = steps[index], cumulative[index]
        if index == final_index:
            halo(ax, x, y, BLUE)
        ax.plot([x], [y], ls="none", marker="o", ms=9.5, color=BLUE,
                mec=SURFACE, mew=1.4, zorder=6)
        # Label the first, every third substantial improvement, and the final
        # plateau. Every improvement still receives the enlarged marker.
        if order != 0 and order % 3 != 0 and index != final_index:
            continue
        label = (f"{y:.3f} ± {reporting[index]['best_seen']['std_us']:.3f}"
                 if reporting is not None else f"{y:,.0f}" if ahc_score == "sum" else f"{y:.9f}")
        annotation = ax.annotate(
            label, xy=(x, y), xycoords="data",
            xytext=(7, 12), textcoords="offset points",
            fontsize=8.4, color=INK, ha="left", va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc=SURFACE, ec=BLUE,
                      lw=0.7, alpha=0.92),
            arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.7, alpha=0.75,
                            shrinkA=0, shrinkB=3),
            zorder=7,
        )
        annotations.append(annotation)

    # Include both curve values and the target when calculating y-axis limits.
    values_for_limits = list(ys) + uncertainty_limits
    if target is not None:
        values_for_limits.append(target)
    
    low, high = min(values_for_limits), max(values_for_limits)
    span = max(high - low, 1e-5)
    ceiling = high + 0.18 * span
    if problem in AHC_PROBLEMS and target is not None and target >= max(ys):
        ceiling = target
    ax.set_ylim(low - 0.09 * span, ceiling)
    # ax.set_ylim(0.38085, high + 0.18 * span)
    ax.set_xlim(min(steps) - 0.6, max(steps) + 0.6)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=12))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}") if ahc_score == "sum"
                                else FormatStrFormatter("%.6f"))

    # Add axis labels and the run summary above the chart.
    ax.set_xlabel("training step", fontsize=10.5, color=INK, labelpad=8)
    direction_word = "highest" if maximize else "lowest"
    ylabel = ("best-ever kernel mean runtime (microseconds)" if reporting is not None
              else f"{direction_word} {metric_name} seen so far")
    ax.set_ylabel(ylabel,
                  fontsize=10.5, color=INK, labelpad=8)
    # fig.suptitle(title or f"{problem}: best-so-far score vs. training step",
                #  x=0.075, ha="left", y=0.95, fontsize=14,
                #  color=INK, fontweight="bold")
    caption = config_caption(run_dir, valid_count, metric_name, maximize, max_step=max_step)
    if reporting is not None and not math.isfinite(cumulative[-1]):
        caption += " · latest best: reporting unavailable"
    fig.text(0.075, 0.86, caption,
             ha="left", fontsize=14, color=INK)

    # Build the legend for the best-so-far curve and optional target line.
    handles = [
        Line2D([], [], color=BLUE, lw=2.2, marker="o", ms=6,
               mec=SURFACE, mew=1.0,
               label=("best-ever kernel mean (10 evaluations)" if reporting is not None
                      else f"{direction_word} valid {metric_name} so far")),
    ]
    if std_bars is not None:
        handles.append(std_bars)
    if target is not None:
        handles.append(Line2D([], [], color=INK_MUTED, lw=1.2,
                              ls=(0, (5, 4)), label="target"))
    ax.legend(handles=handles, loc="upper right", frameon=True, fontsize=9.5,
              facecolor=SURFACE, edgecolor=GRID, borderpad=0.7)

    # Reposition annotations after every label has been created.
    place_labels(fig, ax, annotations)

    default_name = "best_so_far_sum.pdf" if ahc_score == "sum" else "best_so_far.pdf"
    pdf_path = Path(output).with_suffix(".pdf") if output else run_dir / default_name
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
    plt.close(fig)

    print(f"read {valid_count} valid rollouts across steps 0-{steps[-1]}")
    if final_index is not None:
        final_step, final_best = steps[final_index], cumulative[final_index]
        print(f"best {metric_name} = {final_best:.9f} by step {final_step}")
    else:
        print("latest best kernel reporting unavailable; showing earlier completed measurements")
    print(f"wrote {pdf_path}")
    return pdf_path


def main():
    """Parse command-line options and generate the requested curve."""
    # Define the positional run directory and optional plot settings.
    parser = argparse.ArgumentParser(
        description="Plot the cumulative best valid score for any problem."
    )
    parser.add_argument("run_dir", help="run directory containing stepXX folders")
    parser.add_argument("--out", default=None, help="output PDF path")
    parser.add_argument("--title", default=None, help="custom plot title")
    parser.add_argument("--min-label-delta", type=float, default=1e-5,
                        help="minimum score change to mark as an improvement")
    parser.add_argument("--max-step", type=int, default=None,
                        help="plot only through this step")
    parser.add_argument("--ahc-score", choices=("mean", "sum"), default="mean",
                        help="AHC display units; sum writes best_so_far_sum.pdf by default.")
    parser.add_argument("--target-print", type=float, default=None,
                        help="override the display reference in raw/mean score units")
    args = parser.parse_args()

    # Generate the plot and present input/data errors through argparse.
    try:
        plot_best_curve(args.run_dir, output=args.out, title=args.title,
                        min_label_delta=args.min_label_delta,
                        max_step=args.max_step, ahc_score=args.ahc_score,
                        target_print=args.target_print)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    # Run the command-line entry point only when this file is executed directly.
    main()
