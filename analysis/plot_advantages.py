#!/usr/bin/env python3
"""Plot entropic and applied advantages from saved rollout metadata.

Writes evolution, distribution, reward mapping, and per-step snapshots to
<run>/adv_plots/. --max-step includes only completed steps through that step.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Running as a script puts analysis/ first on the path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config_validation import ADVANTAGE_MODES  # noqa: E402

# ---- palette (dataviz reference instance, light surface) --------------------
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
C_TTT, C_CONTEXT, C_ALL = "#2a78d6", "#eb6834", "#1baf7a"   # blue, orange, aqua
GROUP_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
ADVANTAGE_SERIES = (("ttt", C_TTT, "Entropic"), ("adv", C_ALL, "Applied"))

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "text.color": INK,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "legend.frameon": False,
    "font.size": 9, "lines.linewidth": 2.0,
})


# ---- loading ----------------------------------------------------------------
def load_run(run, *, max_step=None):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    steps, skipped = {}, []
    for directory in sorted(run.glob("step*")):
        match = re.fullmatch(r"step(\d+)", directory.name)
        if match is None or not directory.is_dir():
            continue
        step = int(match.group(1))
        if max_step is not None and step > max_step:
            continue
        summary_path = directory / f"{directory.name}.summary.json"
        try:
            summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
            if max_step is not None and not summary.get("completed", False):
                skipped.append(step)
                continue
            metas = summary.get("advantage_plot_rollouts")
            if metas is None:
                metas = [json.loads(path.read_text()) for path in sorted(directory.glob("*.meta.json"))]
        except (OSError, json.JSONDecodeError):
            skipped.append(step)
            continue
        if (not metas or len(metas) != summary.get("planned_rollouts", len(metas))
                or any(meta.get("advantage") is None for meta in metas)):
            skipped.append(step)
            continue

        def f(key):
            return np.array([m.get(key) for m in metas], dtype=float)

        advantages = f("advantage")
        if not np.isfinite(advantages).any():
            skipped.append(step)
            continue
        mode = metas[0].get("advantage_mode") or cfg.get("advantage_mode", "entropic")
        if mode not in ADVANTAGE_MODES:
            raise ValueError(f"advantage_mode must be one of {ADVANTAGE_MODES}")
        steps[step] = dict(
            group=f("group").astype(int), rollout=f("rollout").astype(int),
            reward=f("reward"), raw=f("raw_score"),
            valid=np.array([bool(m["valid"]) for m in metas]),
            ttt=f("ttt_advantage"),
            adv=advantages,
            best_seen=summary.get("best_seen_raw_score"), maximize=summary.get("result_maximize"),
            advantage_mode=mode,
            hinge_frontier=summary.get("hinge_frontier_before"),
            hinge2_kappa_above=summary.get("hinge2_kappa_above", cfg.get("hinge2_kappa_above", 0.25)),
            hinge2_kappa_below=summary.get("hinge2_kappa_below", cfg.get("hinge2_kappa_below", 1.0)),
        )
    return cfg, steps, skipped


# ---- helpers ----------------------------------------------------------------
def style_axis(ax, xlabel=None, ylabel=None, title=None, zero=False):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if zero:
        ax.axhline(0, color=AXIS, lw=1, zorder=0)


def per_step(steps, fn):
    xs = sorted(steps)
    return np.array(xs), np.array([fn(steps[x]) for x in xs])


def finite_values(values):
    return values[np.isfinite(values)]


def statistic(values, fn):
    values = finite_values(values)
    return fn(values) if values.size else np.nan


def available_series(step_data):
    step_data = tuple(step_data)
    modes = {step["advantage_mode"] for step in step_data}
    applied_label = {"hinge": "Hinge", "hinge2": "Hinge2"}.get(next(iter(modes))) if len(modes) == 1 else None
    return [(key, color, applied_label if applied_label and key == "adv" else label)
            for key, color, label in ADVANTAGE_SERIES
            if any(np.isfinite(step[key]).any() for step in step_data)]


def corr(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    return corr(pct_rank(a[mask]), pct_rank(b[mask]))


def pct_rank(x):
    """Percentile rank of each value among x (0 = lowest, 1 = highest; ties share a rank)."""
    x = np.asarray(x, dtype=float)
    ranks = np.full(x.shape, np.nan)
    finite = np.isfinite(x)
    values = x[finite]
    if values.size:
        _, indices, counts = np.unique(values, return_inverse=True, return_counts=True)
        ranks[finite] = (counts.cumsum() - 0.5 * counts)[indices] / len(values)
    return ranks


def mark_regimes(ax, steps):
    """Dotted vertical lines where the number of rollouts per step changes."""
    prev = None
    for x in sorted(steps):
        n = len(steps[x]["adv"])
        if prev is not None and n != prev:
            ax.axvline(x - 0.5, color=AXIS, lw=0.8, ls=":", zorder=0)
        prev = n


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with TemporaryDirectory(dir=path.parent, prefix=".plot-") as directory:
            pending = Path(directory) / path.name
            fig.savefig(pending, bbox_inches="tight")
            pending.replace(path)
    finally:
        plt.close(fig)
    print("wrote", path)


# ---- figure 1: evolution ----------------------------------------------------
def fig_evolution(steps, out):
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))
    series = available_series(steps.values())

    ax = axs[0, 0]
    for k, c, lab in series:
        x, y = per_step(steps, lambda s, k=k: statistic(s[k], np.mean))
        ax.plot(x, y, color=c, label=lab, marker="o", ms=3)
    style_axis(ax, "step", "mean advantage",
               "Mean advantage per step", zero=True)
    ax.legend()
    mark_regimes(ax, steps)

    ax = axs[0, 1]
    for k, c, lab in series:
        x, y = per_step(steps, lambda s, k=k: statistic(s[k], np.std))
        ax.plot(x, y, color=c, label=lab, marker="o", ms=3)
    style_axis(ax, "step", "std of advantage",
               "Spread (std) of advantage per step")
    ax.legend()
    mark_regimes(ax, steps)

    ax = axs[1, 0]
    for k, c, lab in series:
        x, y = per_step(steps, lambda s, k=k: statistic(s[k], lambda v: (v > 0).mean()))
        ax.plot(x, y, color=c, label=lab, marker="o", ms=3)
    ax.axhline(0.5, color=AXIS, lw=1, ls="--")
    ax.set_ylim(0, 1)
    style_axis(ax, "step", "fraction of rollouts", "Fraction with positive advantage")
    ax.legend()
    mark_regimes(ax, steps)

    ax = axs[1, 1]
    x, y = per_step(steps, lambda s: s["reward"].mean())
    ax.plot(x, y, color=C_TTT, label="mean reward", marker="o", ms=3)
    x, y = per_step(steps, lambda s: s["reward"].max())
    ax.plot(x, y, color=C_CONTEXT, label="best reward", marker="o", ms=3)
    x, y = per_step(steps, lambda s: s["valid"].mean())
    ax.plot(x, y, color=C_ALL, label="valid fraction", marker="o", ms=3)
    style_axis(ax, "step", None, "Context: reward and validity")
    ax.legend()
    mark_regimes(ax, steps)

    for ax in axs.flat:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    fig.suptitle("Advantage evolution across steps   "
                 "(dotted lines = rollouts-per-step changed)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out / "1_evolution.pdf")


# ---- figure 2: distribution heatmaps ----------------------------------------
def fig_distribution(steps, out):
    series = available_series(steps.values())
    xs = sorted(steps)
    fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 5.2),
                            sharey=True, squeeze=False)
    axs = axes[0]
    allv = finite_values(np.concatenate([steps[x][k] for x in xs for k, _, _ in series]))
    lo, hi = np.percentile(allv, [0.3, 99.7])
    if lo == hi:
        padding = max(0.5, abs(lo) * 0.01)
        lo, hi = lo - padding, hi + padding
    edges = np.linspace(lo, hi, 61)
    for ax, (k, _, lab) in zip(axs, series):
        H = np.full((len(edges) - 1, xs[-1] - xs[0] + 1), np.nan)
        for x in xs:
            v = finite_values(steps[x][k])
            if v.size:
                H[:, x - xs[0]] = np.histogram(np.clip(v, lo, hi), edges)[0] / len(v)
        im = ax.imshow(np.sqrt(H), origin="lower", aspect="auto", cmap=SEQ,
                       vmin=0, vmax=1,
                       extent=[xs[0] - 0.5, xs[-1] + 0.5, lo, hi],
                       interpolation="nearest")
        ax.plot(xs, [statistic(steps[x][k], np.mean) for x in xs], color=C_CONTEXT, lw=1.8,
                marker="o", ms=3, label="mean")
        ax.plot(xs, [statistic(steps[x][k], np.median) for x in xs], color=C_ALL, lw=1.8,
                marker="x", ms=3, ls="--", label="median")
        ax.axhline(0, color=INK, lw=0.6, alpha=0.5)
        ax.grid(False)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style_axis(ax, "step", None, lab)
    axs[0].set_ylabel("advantage value (ends clipped to 0.3/99.7 pct)")
    axs[0].legend(loc="upper left")
    cb = fig.colorbar(im, ax=axs, shrink=0.8, pad=0.01)
    cb.set_label("sqrt(fraction of that step's rollouts in bin)")
    fig.suptitle("Distribution of each advantage, step by step",
                 x=0.01, ha="left", fontsize=12, fontweight="bold")
    save(fig, out / "2_distribution_over_steps.pdf")


# ---- figure 3: reward -> advantage per step ---------------------------------
def fig_reward_map(steps, sel, out):
    sel = [s for s in sel if s in steps]
    series = available_series(steps.values())
    fig, axes = plt.subplots(1, len(series), figsize=(5.4 * len(series), 5.3),
                            sharex=True, squeeze=False)
    axs = axes[0]
    norm = {s: i / max(1, len(sel) - 1) for i, s in enumerate(sel)}
    for ax, (k, _, lab) in zip(axs, series):
        for s in sel:
            d = steps[s]
            m = d["valid"]
            ax.scatter(d["reward"][m], d[k][m], s=10, alpha=0.55, lw=0,
                       color=SEQ(0.15 + 0.85 * norm[s]), label=f"step {s}")
            ax.scatter(d["reward"][~m], d[k][~m], s=14, marker="x", lw=0.8,
                       color=SEQ(0.15 + 0.85 * norm[s]), alpha=0.8)
        style_axis(ax, "reward (x = invalid)", None,
                   lab, zero=True)
    axs[0].set_ylabel("advantage")
    axs[0].legend(markerscale=2, ncol=2)
    fig.suptitle("Reward to advantage mapping per step (light = early, dark = late)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, out / "3_reward_to_advantage.pdf")


# ---- per-step snapshot ------------------------------------------------------
def lower_is_better(steps):
    """Direction of the raw score, read from the data: reward falls as raw rises."""
    for step in steps.values():
        if isinstance(step["maximize"], bool):
            return not step["maximize"]
    raw = np.concatenate([s["raw"][s["valid"]] for s in steps.values()])
    rew = np.concatenate([s["reward"][s["valid"]] for s in steps.values()])
    return spearman(raw, rew) < 0


def best_so_far(steps):
    """Per step: best valid raw score seen in steps 0..step (direction-aware)."""
    minimize = lower_is_better(steps)
    xs, best, cur = sorted(steps), [], np.nan
    for x in xs:
        d = steps[x]
        if d["best_seen"] is not None and np.isfinite(d["best_seen"]):
            cur = d["best_seen"]
            best.append(cur)
            continue
        raw = d["raw"][d["valid"] & np.isfinite(d["raw"])]
        if raw.size:
            step_best = raw.min() if minimize else raw.max()
            if np.isnan(cur) or (step_best < cur if minimize else step_best > cur):
                cur = step_best
        best.append(cur)
    return np.array(xs), np.array(best), minimize


def fig_snapshot(step, steps, out):
    d = steps[step]
    ng = len(np.unique(d["group"]))
    gcol = np.array([GROUP_COLORS[g % len(GROUP_COLORS)] for g in d["group"]])
    v = d["valid"]
    series = available_series((d,))
    # Rows show reward mapping, best raw score, and reward rank.
    H, rh = 13.9, 2.91                 # figure height / panel height, inches
    y1, y2, y3 = 9.86, 5.35, 0.84      # bottom edge of each row, inches
    top_count = len(series)
    bottom_count = 2
    columns = max(top_count, bottom_count)
    fig = plt.figure(figsize=(5 * columns, H))
    L, R, gap = 0.045, 0.94, 0.055
    w = (R - L - (columns - 1) * gap) / columns
    top = [fig.add_axes([L + i * (w + gap), y1 / H, w, rh / H]) for i in range(top_count)]
    bot = [fig.add_axes([x, y2 / H, w, rh / H]) for x in np.linspace(L, R - w, bottom_count)]
    rank = [fig.add_axes([L + i * (w + gap), y3 / H, w, rh / H]) for i in range(len(series))]

    # Show the sibling baseline and the applied advantage against reward.
    for ax, (k, _, lab) in zip(top, series):
        ax.scatter(d["reward"][v], d[k][v], c=gcol[v], s=22, alpha=0.8, lw=0)
        ax.scatter(d["reward"][~v], d[k][~v], c=gcol[~v], s=26, marker="x", lw=1)
        style_axis(ax, "reward (x = invalid)", "advantage",
                   f"{lab} vs reward", zero=True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLORS[g % len(GROUP_COLORS)],
                          label=f"g{g}") for g in np.unique(d["group"])]
    top[len(series) - 1].legend(handles=handles, ncol=2, fontsize=7.5, title="group",
                                title_fontsize=8, loc="upper left")

    xs_all, best, minimize = best_so_far(steps)
    upto = xs_all <= step
    i = int(np.flatnonzero(upto)[-1])
    ax = bot[-2]
    ax.plot(xs_all[upto], best[upto], color=C_TTT, marker="o", ms=3,
            drawstyle="steps-post")
    ax.plot(step, best[i], "o", color=C_TTT, ms=8)
    best_label = f"raw {best[i]:.5g}" if np.isfinite(best[i]) else "raw unavailable"
    style_axis(ax, "step", "best raw score so far",
               f"Best through step {step}   ({best_label})")

    ax = bot[-1]
    ax.plot(xs_all, best, color=C_TTT, alpha=0.35, drawstyle="steps-post")
    ax.plot(xs_all[upto], best[upto], color=C_TTT, drawstyle="steps-post")
    ax.axvline(step, color=INK2, lw=1, ls=":")
    ax.plot(step, best[i], "o", color=C_TTT, ms=8)
    best_label = f"raw {best[-1]:.5g}" if np.isfinite(best[-1]) else "raw unavailable"
    style_axis(ax, "step", "best raw score so far",
               f"Best across plotted steps   ({best_label})")
    for ax in bot:
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    # row 3: same three plots, x = reward rank within the step, y = symlog advantage
    rk = pct_rank(d["reward"])
    for ax, (k, _, lab) in zip(rank, series):
        ax.scatter(rk[v], d[k][v], c=gcol[v], s=22, alpha=0.8, lw=0)
        ax.scatter(rk[~v], d[k][~v], c=gcol[~v], s=26, marker="x", lw=1)
        if np.nanmax(np.abs(d[k])) > 1.0:   # symlog only where the tail exceeds +-1
            ax.set_yscale("symlog", linthresh=1.0)
            lo, hi = ax.get_ylim()
            ticks = [q for q in (-8, -4, -2, -1, 0, 1, 2, 4, 8, 16)
                     if lo <= q <= hi]
            if len(ticks) >= 3:
                ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlim(-0.03, 1.03)
        style_axis(ax, "reward rank within step (0 = worst, 1 = best; x = invalid)",
                   "advantage (symlog above +-1)", f"{lab} vs reward rank", zero=True)

    step_best = statistic(d["raw"][v], np.min if minimize else np.max)
    best_text = f"{step_best:.5g}" if np.isfinite(step_best) else "unavailable"
    fig.suptitle(
        f"Step {step}: {len(d['adv'])} rollouts, {ng} groups, valid {v.mean():.0%}, "
        f"best raw {best_text}, mean reward {d['reward'].mean():.2f}",
        x=L, y=(y1 + rh + 0.8) / H, ha="left", fontsize=12,
        fontweight="bold")
    save(fig, out / "step_snapshots" / f"step_{step:02d}.pdf")


def fig_methods(step, steps, out):
    """Plot the available advantage series of one step side by side."""
    d = steps[step]
    v = d["valid"]
    gcol = np.array([GROUP_COLORS[g % len(GROUP_COLORS)] for g in d["group"]])
    series = available_series((d,))
    fig, axs = plt.subplots(1, len(series), figsize=(5.4 * len(series), 5.3), dpi=150, squeeze=False)
    frontier = d["hinge_frontier"]
    xlabel = "reward (x = invalid)" if frontier is None else "reward (x = invalid, dashed = frontier)"
    for ax, (key, _, label) in zip(axs[0], series, strict=True):
        values = d[key]
        ax.scatter(d["reward"][v], values[v], c=gcol[v], s=22, alpha=0.8, lw=0)
        ax.scatter(d["reward"][~v], values[~v], c=gcol[~v], s=26, marker="x", lw=1)
        if frontier is not None:
            ax.axvline(frontier, color=INK2, lw=1, ls="--")
        style_axis(ax, xlabel, "advantage", f"{label} vs reward", zero=True)
    handles = [plt.Line2D([], [], marker="o", ls="", color=GROUP_COLORS[g % len(GROUP_COLORS)],
                          label=f"g{g}") for g in np.unique(d["group"])]
    axs[0, -1].legend(handles=handles, ncol=2, title="group", loc="upper left")
    fig.suptitle(f"Step {step}: {len(d['adv'])} rollouts, valid {v.mean():.0%}",
                 x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.tight_layout()
    save(fig, out / "methods_png" / f"step_{step:02d}.png")


# ---- main -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--out", default=None, help="default: <run_dir>/adv_plots")
    ap.add_argument("--max-step", type=int, default=None,
                    help="include only checkpointed steps up to this step")
    ap.add_argument("--compare-steps", type=int, nargs="*", default=None,
                    help="steps overlaid in figure 3 (default: ~7 evenly spaced)")
    ap.add_argument("--snapshots", type=int, nargs="*", default=None,
                    help="steps to snapshot (default: all completed steps)")
    ap.add_argument("--no-snapshots", action="store_true")
    a = ap.parse_args()

    _, steps, skipped = load_run(a.run_dir, max_step=a.max_step)
    if not steps:
        raise SystemExit("no completed steps with advantage fields found")
    if skipped:
        print("skipped (incomplete) steps:", skipped)
    print(f"{len(steps)} steps loaded")
    out = Path(a.out) if a.out else Path(a.run_dir) / "adv_plots"

    fig_evolution(steps, out)
    fig_distribution(steps, out)
    xs = sorted(steps)
    sel = a.compare_steps or sorted({xs[int(i)] for i in
                                     np.linspace(0, len(xs) - 1, 7)})
    fig_reward_map(steps, sel, out)
    if not a.no_snapshots:
        for s in (a.snapshots if a.snapshots is not None else xs):
            if s in steps:
                fig_snapshot(s, steps, out)
                fig_methods(s, steps, out)


if __name__ == "__main__":
    main()
