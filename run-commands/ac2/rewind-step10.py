#!/usr/bin/env python3
"""Restore AC2's completed step-9 search while retaining the current learner."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
NEXT_STEP = 10
KIND = "ac2-search-through-step9-v1"
RECEIPT = "ac2-step10-recovery.json"
PENDING = ".ac2-step10-recovery.pending.json"


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, data):
    with path.open("w") as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def fingerprint(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def completed_history(run):
    history = []
    for step in range(NEXT_STEP):
        directory = run / f"step{step:02d}"
        summary = read_json(directory / f"step{step:02d}.summary.json")
        selection = read_json(directory / f"step{step:02d}.parents.json")
        rows = summary["advantage_plot_rollouts"]
        parents = selection["parents"]
        groups, size = int(summary["groups_per_step"]), int(summary["group_size"])
        if (summary.get("completed") is not True or summary.get("next_step") != step + 1
                or selection.get("step") != step or selection.get("sampler_type") != "PUCTSampler"
                or len(parents) != groups or len(rows) != groups * size
                or {p["group"] for p in parents} != set(range(groups))
                or {(r["group"], r["rollout"]) for r in rows}
                != {(g, r) for g in range(groups) for r in range(size)}):
            raise ValueError(f"Incomplete search history in {directory}")
        history.append((summary, parents, rows))
    return history


def make_sampler(cfg, snapshot):
    from search.sampler import make_sampler as factory

    sampler = factory(
        parent_selection="puct", num_seeds=1, problem_name="ac2",
        puct_c=cfg["puct_c"], max_buffer_size=cfg["max_buffer_size"],
        topk_children=cfg["topk_children_per_parent"],
    )
    sampler.load_state_dict(snapshot)
    if sampler.archive_size() != len(snapshot["states"]):
        raise ValueError("Loading the recovered archive unexpectedly pruned historical states")
    return sampler


def rollout_state(run, step, row, parent, states):
    from generation.output_validation import ttt_ac1_program, ttt_ac1_python_block
    from search.sampler import State

    stem = f"step{step:02d}_group{row['group']:02d}_rollout{row['rollout']:03d}"
    path = run / f"step{step:02d}" / f"{stem}.meta.json"
    meta = read_json(path)
    if not meta.get("valid") or meta.get("raw_score") != row["raw_score"]:
        raise ValueError(f"Summary and rollout disagree: {path}")
    if meta["node_id"] in states:
        return states[meta["node_id"]]
    construction = meta["construction"]
    if isinstance(construction, str):
        construction = json.loads(construction)
    if not construction or len(construction) != meta.get("construction_length", len(construction)):
        raise ValueError(f"Missing saved construction: {path}")
    text = path.with_name(stem + ".txt").read_text()
    if meta.get("context_short"):
        code = ttt_ac1_program(ttt_ac1_python_block(text))
    else:
        from evaluation.reward import extract_python_code
        code = extract_python_code(text)
    if not code:
        raise ValueError(f"Missing saved program: {path}")
    ancestors = [parent["parent_id"], *parent["ancestor_ids"]]
    return asdict(State(
        id=meta["node_id"], timestep=step, value=meta["reward"], code=code,
        raw_score=meta["raw_score"], construction=construction,
        construction_length=len(construction), observation=meta.get("sandbox_stdout", ""),
        previous_raw_score=meta.get("parent_raw_score"), poisson=meta.get("poisson"),
        parents=[{"id": sid, "timestep": states[sid]["timestep"]} for sid in ancestors],
    ))


def recover_search(run, payload, cfg):
    history = completed_history(run)
    saved = payload["sampler"]
    if saved.get("selection_mode") != "puct" or saved.get("archive_problem") != "ac2":
        raise ValueError("Expected an AC2 PUCT checkpoint")
    seed_ids = set(saved["seed_ids"])
    retained = [dict(s) for s in saved["states"] if s["id"] in seed_ids or s["timestep"] < NEXT_STEP]
    states = {s["id"]: s for s in retained}
    if not seed_ids.issubset(states):
        raise ValueError("The current checkpoint is missing historical seeds")

    # States cannot be inserted into an earlier timestep during normal training.
    # Equality with EVERY completed archive size proves that the current archive
    # still contains the entire old archive, rather than a pruned subset of it.
    for step, (summary, _, _) in enumerate(history):
        count = sum(s["id"] in seed_ids or s["timestep"] <= step for s in retained)
        if count != summary["archive_size"]:
            raise ValueError(
                f"Step {step} archive is no longer complete in this checkpoint "
                f"({count} retained versus {summary['archive_size']} saved). "
                "Refusing a partial rewind; full rollout replay would be required.")

    visits, child_values, total = {}, {}, 0
    best_rows = {}
    for step, (summary, parents, rows) in enumerate(history):
        by_group = {p["group"]: p for p in parents}
        for parent in parents:
            sid = parent["parent_id"]
            if sid not in states or states[sid]["timestep"] != parent["parent_timestep"]:
                raise ValueError(f"Missing historical parent {sid} at step {step}")
            ancestors = [p["id"] for p in states[sid]["parents"]]
            if ancestors != parent["ancestor_ids"]:
                raise ValueError(f"Parent ancestry differs at step {step}: {sid}")
            if parent["parent_is_seed"]:
                states[sid].update(construction=parent["seed_construction"],
                                   raw_score=parent["parent_raw_score"], value=parent["parent_reward"])
            elif states[sid]["raw_score"] != parent["parent_raw_score"]:
                raise ValueError(f"Parent score differs at step {step}: {sid}")
            if visits.get(sid, 0) != parent["visit_count"]:
                raise ValueError(f"Historical PUCT visit count differs at step {step}: {sid}")
        for parent in parents:
            count = int(summary["group_size"])
            for sid in [parent["parent_id"], *parent["ancestor_ids"]]:
                visits[sid] = visits.get(sid, 0) + count
            total += count
        for row in rows:
            if not row["valid"]:
                continue
            raw, value = float(row["raw_score"]), float(row["reward"])
            if not math.isfinite(raw) or not math.isfinite(value):
                raise ValueError(f"Nonfinite historical reward at step {step}")
            parent = by_group[row["group"]]
            sid = parent["parent_id"]
            child_values[sid] = max(child_values.get(sid, value), value)
            for key, better in (("best_raw_min", min), ("best_raw_max", max)):
                if key not in best_rows or better(raw, best_rows[key][0]) != best_rows[key][0]:
                    best_rows[key] = (raw, step, row, parent)

    snapshot = dict(saved, states=retained, n=visits, m=child_values, T=total)
    for key, (_, step, row, parent) in best_rows.items():
        snapshot[key] = rollout_state(run, step, row, parent, states)
    seeds = [states[sid] for sid in saved["seed_ids"]]
    for key, better in (("best_raw_min", min), ("best_raw_max", max)):
        candidates = [*seeds, snapshot[key]]
        snapshot[key] = better(candidates, key=lambda s: s["raw_score"])
    best = snapshot["best_raw_max"]
    best9 = read_json(run / "step09/step09.best.json")
    frontier = history[-1][0]["hinge_frontier_after"]
    if (best["id"] != best9["state_id"] or best["raw_score"] != best9["raw_score"]
            or frontier != best["value"] or best["id"] not in states):
        raise ValueError("Recovered best construction/frontier disagrees with completed step 9")
    sampler = make_sampler(cfg, snapshot)

    # The old step-10 selection is an independent record of the exact boundary.
    # Check its IDs and PUCT statistics, but never replay its generated children.
    selection_path = run / "step10/step10.parents.json"
    if selection_path.exists():
        expected = read_json(selection_path)["parents"]
        picks = sampler.sample_states(len(expected), step_idx=NEXT_STEP)
        if [s.id for s in picks] != [p["parent_id"] for p in expected]:
            raise ValueError("Recovered PUCT does not reproduce the original step-10 parent selection")
        for info, parent in zip(sampler.last_picks_info, expected):
            for key, field in (("n", "visit_count"), ("Q", "q_value"), ("P", "prior")):
                if not math.isclose(info[key], parent[field], rel_tol=1e-12, abs_tol=1e-12):
                    raise ValueError(f"Recovered PUCT {key} differs from the saved step-10 selection")
    report = dict(
        kind=KIND, completed_step=9, next_step=NEXT_STEP,
        source_next_step=int(payload["next_step"]), source_adapter=payload["adapter_dir"],
        learner_completed_step=int(payload["next_step"]) - 1,
        archive_size=len(retained), archive_by_step=dict(sorted(Counter(s["timestep"] for s in retained).items())),
        total_expansions=total, best_raw_score=best["raw_score"], hinge_frontier=frontier,
    )
    return snapshot, history, report


def load_learner(run):
    import torch

    cfg = read_json(run / "config.json")
    if (cfg.get("problem") != "ac2" or cfg.get("advantage_mode") != "hinge"
            or cfg.get("parent_selection") != "puct" or cfg.get("reset", False)):
        raise ValueError("Expected a fixed-reference AC2 hinge run using PUCT")
    path = run / "training_state.pt"
    before = fingerprint(path)
    payload = torch.load(str(path), map_location="cpu", weights_only=False, mmap=True)
    if (payload.get("version") != 2 or "reference_reset" in payload
            or type(payload.get("next_step")) is not int or payload["next_step"] < NEXT_STEP
            or not payload.get("optimizer", {}).get("state")):
        raise ValueError("Expected a trained checkpoint at step 10 or later")
    adapter = run / payload["adapter_dir"]
    if adapter.parent != run or not all((adapter / name).is_file() for name in (
            "adapter_config.json", "adapter_model.safetensors")):
        raise ValueError("The checkpoint's matching adapter is missing")
    return cfg, payload, adapter, before


def rebuild_tree(run, history, snapshot):
    """Read the small metadata headers without decoding millions of heights."""
    decoder = json.JSONDecoder()
    nodes = {s["id"]: {"parent_id": None, "child_ids": [], "raw_problem_score": s["raw_score"]}
             for s in snapshot["states"] if s["id"] in snapshot["seed_ids"]}
    for step, (_, parents, rows) in enumerate(history):
        by_group = {p["group"]: p for p in parents}
        for row in sorted(rows, key=lambda r: (r["group"], r["rollout"])):
            path = run / f"step{step:02d}" / f"step{step:02d}_group{row['group']:02d}_rollout{row['rollout']:03d}.meta.json"
            with path.open() as handle:
                prefix = handle.read(16384)
            header = {}
            for field in ("node_id", "parent_id", "step", "group", "rollout", "valid", "raw_score"):
                match = re.search(r'(?m)^\s*"' + field + r'"\s*:\s*', prefix)
                if match is None:
                    header = read_json(path)
                    break
                header[field], _ = decoder.raw_decode(prefix, match.end())
            parent_id = by_group[row["group"]]["parent_id"]
            if (header["step"] != step or header["group"] != row["group"]
                    or header["rollout"] != row["rollout"] or header["parent_id"] != parent_id
                    or header["valid"] != row["valid"] or header["raw_score"] != row["raw_score"]):
                raise ValueError(f"Rollout tree disagrees with completed history: {path}")
            sid = header["node_id"]
            if sid in nodes or parent_id not in nodes:
                raise ValueError(f"Duplicate node or missing ancestor: {path}")
            nodes[sid] = {"parent_id": parent_id, "child_ids": [],
                          "raw_problem_score": row["raw_score"] if row["valid"] else 0.0}
            nodes[parent_id]["child_ids"].append(sid)
    if not {s["id"] for s in snapshot["states"]}.issubset(nodes):
        raise ValueError("Recovered archive contains nodes absent from the step-0–9 tree")
    return {"updated_through_step": 9, "root_ids": list(snapshot["seed_ids"]), "nodes": nodes}


@contextmanager
def stopped_run(run):
    with (run / ".resume.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("This run is still active. Let its step finish, then stop it before launching this script.") from error
        yield


def prepare(run, *, check_only=False):
    import torch

    if (run / PENDING).exists():
        raise RuntimeError(f"An interrupted preparation needs recovery; see {run / PENDING}")
    cfg, payload, adapter, before = load_learner(run)
    if (run / RECEIPT).exists():
        if read_json(run / RECEIPT).get("kind") != KIND:
            raise ValueError("Unrecognized recovery receipt")
        print(f"[resume] already prepared; continuing checkpoint step {payload['next_step']} (no second rewind)", flush=True)
        return
    snapshot, history, report = recover_search(run, payload, cfg)
    tree = rebuild_tree(run, history, snapshot)
    report["tree_nodes"] = len(tree["nodes"])
    print(f"[resume] keep learner through step {report['learner_completed_step']} ({adapter.name}); "
          f"restore {report['archive_size']} archived states, {report['total_expansions']} expansions; "
          f"best/frontier={report['best_raw_score']:.15f}; next step=10", flush=True)
    print(f"[resume] archive entries by originating step: {report['archive_by_step']}", flush=True)
    if fingerprint(run / "training_state.pt") != before:
        raise RuntimeError("Checkpoint changed during inspection; retry after stopping the run")
    if check_only:
        print("[resume] read-only verification passed; no run files changed", flush=True)
        return

    needed = before[2] + sum(p.stat().st_size for p in adapter.rglob("*") if p.is_file()) + 1024 ** 3
    if shutil.disk_usage(run).free < needed:
        raise RuntimeError(f"Need approximately {needed / 1024 ** 3:.1f} GiB free to stage the recovered checkpoint and adapter")
    backup_root = run / "_rewind_step10"
    backup_root.mkdir(exist_ok=True)
    backup = backup_root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    staging = Path(tempfile.mkdtemp(prefix=".ac2-rewind-stage-", dir=run))
    moved, installed = [], []
    try:
        shutil.copytree(adapter, staging / "adapter_initial")
        report.update(backup=str(backup), learner_adapter="adapter_initial")
        payload.update(next_step=NEXT_STEP, adapter_dir="adapter_initial", sampler=snapshot,
                       hinge_frontier=report["hinge_frontier"], search_recovery=report)
        with (staging / "training_state.pt").open("wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        from experiment_io import append_step_result
        for step, (summary, _, _) in enumerate(history):
            append_step_result(staging, step, summary)
        write_json(staging / "search_tree.json", tree)
        write_json(staging / RECEIPT, report)
        if fingerprint(run / "training_state.pt") != before:
            raise RuntimeError("Checkpoint changed during preparation")
        backup.mkdir()
        shutil.copy2(run / "config.json", backup / "config.json")
        write_json(run / PENDING, report)
        stale_names = {
            "training_state.pt", "result.txt", "search_tree.json", "parent_child_tree.pdf",
            "best_so_far.pdf", "adv_plots", "plots.log", "setting.log", "temirnal.log",
            "runtime.json", "shared_eval", ".remote_step_restart.json", ".fast_trainer",
            "final.summary.json", "best_code.py", "best_construction.json", "adapter_initial",
        }
        for path in sorted(run.iterdir()):
            step = re.fullmatch(r"step(\d+)", path.name)
            if (path.name in stale_names or (step and int(step[1]) >= NEXT_STEP)
                    or re.fullmatch(r"adapter_step\d+", path.name)
                    or path.name.startswith(("ac2_solution", "ac2_self_convolution", "vllm.log"))):
                path.rename(backup / path.name)
                moved.append(path.name)
        for name in ("adapter_initial", "result.txt", "search_tree.json", "training_state.pt", RECEIPT):
            (staging / name).rename(run / name)
            installed.append(name)
        (run / PENDING).unlink()
    except BaseException:
        for name in reversed(installed):
            (run / name).rename(staging / name)
        for name in reversed(moved):
            (backup / name).rename(run / name)
        (run / PENDING).unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(staging)
    print(f"[resume] preparation complete; previous checkpoint, adapters and later history backed up in {backup}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check", action="store_true", help="Read-only verification, without preparing or launching")
    args = parser.parse_args()
    run = args.run.resolve()
    if args.check:
        prepare(run, check_only=True)
    else:
        with stopped_run(run):
            prepare(run)


if __name__ == "__main__":
    main()
