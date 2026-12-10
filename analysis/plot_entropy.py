#!/usr/bin/env python3
"""Create missing Entropy.pdf files from saved rollout log-probabilities, on CPU.

    python3 -m analysis.plot_entropy
    python3 analysis/plot_entropy.py /path/to/runs [/another/root/or/run]

Recursively discovers runs, including entropic-hinge-ablation. Existing
Entropy.pdf files are skipped; old lowercase entropy.pdf files do not block
generation. Partial steps use whatever valid rollout files are available,
even before a step summary exists. No models or checkpoints are loaded.

The plotted value is mean sampled-token surprisal, a Monte Carlo estimate of
token entropy when sampling matches the policy whose log-probabilities were
saved. It is not full-vocabulary entropy evaluated at every token position.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import textwrap
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from experiment_io import load_rollout_logprobs
from generation.short_context import validate_injected_span


@dataclass(frozen=True)
class StepEntropy:
    step: int
    entropy: float
    rollouts: int
    tokens: int
    forced_tokens: int
    partial: bool = False
    excluded_rollouts: tuple[str, ...] = ()


def discover_runs(roots):
    seen = set()
    for root in roots:
        for directory, subdirs, files in os.walk(root):
            subdirs.sort()
            if "config.json" not in files:
                continue
            subdirs.clear()
            run = Path(directory).resolve()
            if run not in seen:
                seen.add(run)
                yield run


def read_json(path):
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in {path.name}")
    return value


def read_step(directory, summary, config):
    files = sorted(directory.glob(f"{directory.name}_group*_rollout*.behavior_logprobs.zlib"))
    if not files:
        raise ValueError("no saved behavior log-probabilities")
    expected = summary.get("planned_rollouts")
    if expected is None:
        rows = summary.get("advantage_plot_rollouts")
        expected = len(rows) if rows is not None else len(list(directory.glob("*.meta.json")))
    surprisal_sum = 0.0
    token_count = forced_count = rollout_count = 0
    excluded = []
    for path in files:
        try:
            meta_path = path.with_name(path.name.removesuffix(".behavior_logprobs.zlib") + ".meta.json")
            meta = read_json(meta_path)
            values = np.asarray(load_rollout_logprobs(path), dtype=np.float64)
            if meta.get("n_response_tokens", len(values)) != len(values):
                raise ValueError("token count mismatch")
            if np.any(values > 1e-5):
                raise ValueError("positive log-probability")
            if meta.get("context_short", config.get("context_short", False)):
                if not {"injected_token_start", "injected_token_end"} <= meta.keys():
                    raise ValueError("missing forced-token boundaries")
            start, end = meta.get("injected_token_start"), meta.get("injected_token_end")
            span = validate_injected_span(
                None if start is None and end is None else (start, end), len(values))
        except (OSError, ValueError, zlib.error) as error:
            excluded.append(f"{path.name}: {error}")
            continue
        rollout_count += 1
        if span is not None:
            start, end = span
            surprisal_sum -= float(values[:start].sum() + values[end:].sum())
            token_count += len(values) - (end - start)
            forced_count += end - start
        else:
            surprisal_sum -= float(values.sum())
            token_count += len(values)
    if not token_count:
        raise ValueError("no sampled tokens")
    return StepEntropy(int(directory.name[4:]), surprisal_sum / token_count,
                       rollout_count, token_count, forced_count,
                       summary.get("completed") is not True or len(files) != expected or bool(excluded),
                       tuple(excluded))


def load_run(run, config):
    steps, skipped = [], []
    directories = sorted(
        (p for p in run.iterdir() if p.is_dir() and re.fullmatch(r"step\d+", p.name)),
        key=lambda p: int(p.name[4:]))
    for directory in directories:
        path = directory / f"{directory.name}.summary.json"
        try:
            summary = read_json(path)
        except (OSError, ValueError):
            # A running step may not have written its summary yet.
            summary = {}
        try:
            steps.append(read_step(directory, summary, config))
        except (OSError, ValueError, zlib.error) as error:
            skipped.append(f"{directory.name}: {error}")
    return steps, skipped


def full_policy_sampling(config):
    return (config.get("temperature", 1) == 1
            and config.get("top_p", 1) == 1
            and config.get("sampling_top_k", config.get("top_k", 0)) in (None, 0, -1)
            and config.get("sampling_min_p", config.get("min_p", 0)) in (None, 0)
            and config.get("repetition_penalty", 1) == 1)


def has_entropy_pdf(run):
    # Path.exists() also matches the old lowercase filename on macOS.
    return any(path.name == "Entropy.pdf" for path in run.iterdir())


def save_plot(run, config, steps, skipped):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    output = run / "Entropy.pdf"
    if has_entropy_pdf(run):
        return False
    estimate = full_policy_sampling(config)
    title = "Estimated token entropy" if estimate else "Mean sampled-token surprisal"
    fig, ax = plt.subplots(figsize=(9, 5.2))
    try:
        fig.subplots_adjust(left=.11, right=.97, bottom=.24, top=.77)
        fig.suptitle(title, fontsize=17, fontweight="bold", y=.97)
        fig.text(.5, .90, textwrap.fill(run.name, 85), ha="center", va="top", fontsize=10)
        ax.plot([s.step for s in steps], [s.entropy for s in steps],
                color="#236b9b", linewidth=2, marker="o", markersize=4)
        partial = [s for s in steps if s.partial]
        if partial:
            ax.scatter([s.step for s in partial], [s.entropy for s in partial],
                       facecolors="white", edgecolors="#c66b10", linewidths=1.8,
                       s=55, zorder=3, label="Partial step (available rollouts)")
            ax.legend(fontsize=9)
        ax.set_xlabel("Saved step index (starts at 0)")
        ax.set_ylabel("Estimated entropy (nats/token)" if estimate else "Surprisal (nats/token)")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        if len(steps) == 1:
            ax.set_xlim(steps[0].step - .5, steps[0].step + .5)
        totals = (f"{len(steps)} steps ({len(partial)} partial) | {sum(s.rollouts for s in steps):,} rollouts | "
                  f"{sum(s.tokens for s in steps):,} sampled tokens")
        note = ("Monte Carlo estimate from saved chosen-token log-probabilities."
                if estimate else "Sampling settings differ from the full policy; this is a surprisal curve.")
        fig.text(.11, .12, totals, fontsize=9)
        fig.text(.11, .075, note, fontsize=9, color="#555555")
        fig.text(.11, .035, f"Forced tokens excluded: {sum(s.forced_tokens for s in steps):,}. "
                 f"Unusable rollouts skipped: {sum(len(s.excluded_rollouts) for s in steps)}. "
                 f"Steps without usable data: {len(skipped)}.",
                 fontsize=8, color="#555555")
        with TemporaryDirectory(prefix=".entropy-", dir=run) as temp:
            temporary_pdf = Path(temp) / "Entropy.pdf"
            fig.savefig(temporary_pdf, format="pdf")
            try:
                # Publish a complete PDF without replacing one from another invocation.
                os.link(temporary_pdf, output)
            except FileExistsError:
                if has_entropy_pdf(run):
                    return False
                lowercase = run / "entropy.pdf"
                if not lowercase.is_file() or not output.samefile(lowercase):
                    raise
                # On case-insensitive filesystems, replace the old lowercase PDF.
                os.replace(temporary_pdf, output)
                lowercase.rename(output)
        return True
    finally:
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="*", type=Path,
                        help="Run directories or roots to scan (default: this checkout's runs/)")
    args = parser.parse_args(argv)
    roots = args.roots or [ROOT / "runs"]
    for root in roots:
        if not root.is_dir():
            parser.error(f"directory does not exist: {root}")
    counts = Counter()
    for run in discover_runs(roots):
        if has_entropy_pdf(run):
            counts["existing"] += 1
            print(f"SKIP {run}: Entropy.pdf already exists", flush=True)
            continue
        try:
            config = read_json(run / "config.json")
            steps, skipped = load_run(run, config)
            if not steps:
                counts["no_data"] += 1
                print(f"SKIP {run}: no usable logprob steps", flush=True)
                if skipped:
                    print(f"  {skipped[0]}" + (f" (+{len(skipped)-1} other excluded steps)" if len(skipped)>1 else ""))
                continue
            for reason in skipped:
                print(f"  SKIP {run.name}/{reason}", flush=True)
            for step in steps:
                if step.partial:
                    print(f"  PARTIAL {run.name}/step{step.step}: using {step.rollouts} saved rollouts, "
                          f"{step.tokens:,} sampled tokens", flush=True)
                for reason in step.excluded_rollouts:
                    print(f"  SKIP {run.name}/{reason}", flush=True)
            created = save_plot(run, config, steps, skipped)
            counts["created" if created else "existing"] += 1
            print(f"{'CREATED' if created else 'SKIP existing'} {run / 'Entropy.pdf'} "
                  f"({len(steps)} steps)", flush=True)
        except (OSError, ValueError) as error:
            counts["errors"] += 1
            print(f"ERROR {run}: {error}", file=sys.stderr, flush=True)
    print(f"Done: {counts['created']} created, {counts['existing']} already exist, "
          f"{counts['no_data']} without usable data, {counts['errors']} errors.")
    return 1 if counts["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
