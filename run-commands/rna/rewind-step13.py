#!/usr/bin/env python3
"""Prepare the one-time RNA search rewind, retaining the latest committed learner."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "runs/denoising-hinge-1211-0937-triout100"
DESTINATION = SOURCE.with_name(SOURCE.name + "-rewind13-3000s")
RESTART_STEP = 13
SETTINGS = dict(groups_per_step=10, group_size=80, local_eval_workers=60,
                sandbox_timeout_s=3000, budget_s=2950)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


@contextmanager
def exclusive_lock(path, mode):
    with path.open(mode) as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"A process is using {path}. Stop that process before retrying.") from error
        yield


def make_sampler(cfg):
    from search.sampler import make_sampler as create

    return create(problem_name="denoising", parent_selection="puct", num_seeds=0,
                  puct_c=cfg["puct_c"], max_buffer_size=cfg["max_buffer_size"],
                  topk_children=cfg["topk_children_per_parent"])


def check_parents(sampler, path, step):
    saved = read_json(path)
    rows = saved["parents"]
    require(saved["step"] == step and saved["sampler_type"] == "PUCTSampler",
            f"Unexpected selection event in {path}")
    parents = sampler.sample_states(len(rows), step_idx=step)
    require(len(parents) == len(rows), f"Parent count differs at step {step}")
    for group, (parent, row, info) in enumerate(zip(parents, rows, sampler.last_picks_info)):
        actual = dict(group=group, parent_id=parent.id, parent_timestep=parent.timestep,
                      parent_reward=parent.value, parent_raw_score=parent.raw_score,
                      parent_is_seed=parent.is_seed, ancestor_ids=[p["id"] for p in parent.parents],
                      visit_count=info["n"], q_value=info["Q"], prior=info["P"],
                      exploration_bonus=info["bonus"], selection_score=info["score"])
        for key, value in actual.items():
            expected = row[key]
            matches = (math.isclose(float(value), float(expected), rel_tol=1e-10, abs_tol=1e-12)
                       if key in {"q_value", "prior", "exploration_bonus", "selection_score"}
                       else value == expected)
            require(matches, f"PUCT reconstruction differs at step {step}, group {group}, {key}")
    return parents


def reconstruct_search(source, cfg, saved_sampler, read_code, *, restart_step=RESTART_STEP):
    """Replay original completion order, including failures, duplicates and pruning."""
    from search.sampler import State

    require(saved_sampler.get("archive_problem") == "denoising"
            and saved_sampler.get("selection_mode") == "puct", "Expected the RNA PUCT checkpoint")
    seed_ids = set(saved_sampler["seed_ids"])
    seeds = [deepcopy(row) for row in saved_sampler["states"] if row["id"] in seed_ids]
    require(len(seeds) == len(seed_ids) == cfg["num_seed_states"], "Missing original seed states")
    require(all(row["is_seed"] and row["timestep"] < 0 and not row["parents"] for row in seeds),
            "Unexpected RNA seed history")
    sampler = make_sampler(cfg)
    sampler.load_state_dict(dict(version=1, archive_problem="denoising", selection_mode="puct",
                                 states=seeds, seed_ids=sorted(seed_ids), n={}, m={}, T=0,
                                 best_raw_min=None, best_raw_max=None))
    replayed = 0
    for step in range(restart_step):
        directory = source / f"step{step:02d}"
        summary = read_json(directory / f"step{step:02d}.summary.json")
        require(summary.get("completed") and summary["next_step"] == step + 1,
                f"Step {step} was not completed")
        parents = check_parents(sampler, directory / f"step{step:02d}.parents.json", step)
        groups, size = summary["groups_per_step"], summary["group_size"]
        require(len(parents) == groups, f"Saved group count differs at step {step}")
        rows = [(path, read_json(path)) for path in sorted(directory.glob("*rollout*.meta.json"))]
        require(len(rows) == groups * size == summary["planned_rollouts"],
                f"Missing rollout metadata at step {step}")
        require({row["evaluation_order"] for _, row in rows} == set(range(len(rows))),
                f"Invalid completion order at step {step}")
        require({(row["group"], row["rollout"]) for _, row in rows}
                == {(g, r) for g in range(groups) for r in range(size)},
                f"Invalid rollout identities at step {step}")
        for path, row in sorted(rows, key=lambda pair: pair[1]["evaluation_order"]):
            parent = parents[row["group"]]
            require(row["step"] == step and row["parent_id"] == parent.id
                    and row["parent_raw_score"] == parent.raw_score
                    and row["parent_timestep"] == parent.timestep,
                    f"Wrong saved parent in {path}")
            sampler.record_expansion(parent)
            if row["archive_eligible"]:
                require(row["valid"] and row["parsed"] and row["ran"], f"Invalid archive entry in {path}")
                code = read_code(path, row)
                require(bool(code), f"Cannot recover evaluated code from {path}")
                child = State(id=row["node_id"], timestep=step, value=row["reward"],
                              code=code, raw_score=row["raw_score"], construction=[],
                              observation=row.get("sandbox_stdout") or "", poisson=row["poisson"])
                sampler.update([(child, parent)], prune=False)
        sampler.flush()
        replayed += len(rows)
        require(sampler.archive_size() == summary["archive_size"],
                f"Reconstructed archive size differs at step {step}")
        best = sampler.best_raw_state(maximize=False)
        saved_best = read_json(directory / f"step{step:02d}.best.json")
        require((best.id, best.raw_score, best.value, best.code)
                == (saved_best["state_id"], saved_best["raw_score"], saved_best["reward"], saved_best["code"]),
                f"Reconstructed best candidate differs at step {step}")
        print(f"Verified step {step} with {len(rows)} evaluations and {sampler.archive_size()} archived states",
              flush=True)
    old_parents = check_parents(sampler, source / f"step{restart_step:02d}/step{restart_step:02d}.parents.json",
                               restart_step)
    require(sampler.state_dict()["T"] == replayed, "Expansion total differs")
    frontier = summary["hinge_frontier_after"]
    require(frontier == sampler.best_raw_state(maximize=False).value, "Hinge frontier differs")
    picks = sampler.sample_states(SETTINGS["groups_per_step"], step_idx=restart_step)
    require(len(picks) == SETTINGS["groups_per_step"], "Archive cannot supply ten parents")
    require([p.id for p in picks[:len(old_parents)]] == [p.id for p in old_parents],
            "Increasing to ten groups changed the original parent prefix")
    preview = [dict(group=i, parent_id=p.id, parent_raw_score=p.raw_score,
                    visit_count=info["n"], q_value=info["Q"], prior=info["P"],
                    exploration_bonus=info["bonus"], selection_score=info["score"])
               for i, (p, info) in enumerate(zip(picks, sampler.last_picks_info))]
    return sampler.state_dict(), frontier, preview


def code_reader(model_path, *, tokenizer=None):
    from experiment_io import load_rollout_token_ids
    from generation.output_validation import ttt_ac1_response_code

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)

    def decode(path, row):
        tokens = load_rollout_token_ids(path.with_suffix("").with_suffix(".tokens.zlib"))
        require(len(tokens) == row["n_response_tokens"], f"Token count differs for {path}")
        return ttt_ac1_response_code(tokenizer, tokens)

    return decode


def load_checkpoint(source):
    import torch

    return torch.load(source / "training_state.pt", map_location="cpu", weights_only=False, mmap=True)


def create_branch(source, destination, *, read_code=None, restart_step=RESTART_STEP):
    """Write only into a new directory, publishing it after the checkpoint is complete."""
    import torch
    import yaml
    from config_validation import (COMMON_REQUIRED_KEYS, COMMON_OPTIONAL_KEYS, PROBLEM_REQUIRED_KEYS,
                                   PROBLEM_OPTIONAL_KEYS, validate_problem_config)
    from experiment_io import append_step_result

    require(not destination.exists(), f"Destination already exists at {destination}")
    cfg = read_json(source / "config.json")
    require(cfg.get("problem") == "denoising" and cfg.get("dataset") == "tabula"
            and cfg.get("advantage_mode") == "hinge" and cfg.get("parent_selection") == "puct",
            "This one-time script requires the saved Tabula hinge PUCT run")
    require(not cfg.get("reset", False), "This run used a fixed base KL reference")
    require(cfg.get("evaluation_backend") == "local", "Expected local RNA evaluation")
    checkpoint_path = source / "training_state.pt"
    original = fingerprint(checkpoint_path)
    payload = load_checkpoint(source)
    require(payload.get("version") == 2 and "reference_reset" not in payload,
            "Expected the original version 2 checkpoint with a fixed base KL reference")
    require(payload["next_step"] >= restart_step, "Learner checkpoint predates the requested rewind")
    model_step = payload["next_step"] - 1
    completed = read_json(source / f"step{model_step:02d}/step{model_step:02d}.summary.json")
    require(completed["completed"] and completed["next_step"] == payload["next_step"]
            and completed["adapter_dir"] == payload["adapter_dir"], "Learner checkpoint is not committed")
    adapter_name = payload["adapter_dir"]
    require(Path(adapter_name).name == adapter_name, "Expected an adapter inside the source run")
    adapter = source / adapter_name
    weights = adapter / "adapter_model.safetensors"
    adapter_before = fingerprint(weights)
    require((adapter / "adapter_config.json").is_file(), "Missing learner adapter configuration")
    print(f"Keeping model and optimizer from completed step {model_step}", flush=True)
    sampler, frontier, preview = reconstruct_search(
        source, cfg, payload["sampler"], read_code or code_reader(cfg["coder_model_name"]),
        restart_step=restart_step)
    branch_config = dict(cfg, **SETTINGS, hardware_profile="B300_full_ram", reset=False,
                         evaluation={"local": True, "nibi": [], "vulcan": []}, reward_workers=1)
    # config.json carries resolved runtime fields that the launch YAML does not accept.
    allowed = (COMMON_REQUIRED_KEYS | COMMON_OPTIONAL_KEYS | PROBLEM_REQUIRED_KEYS["denoising"]
               | PROBLEM_OPTIONAL_KEYS["denoising"])
    launch = {key: value for key, value in branch_config.items() if key in allowed}
    validate_problem_config(launch)
    history = [source / f"step{step:02d}" for step in range(restart_step)]
    needed = checkpoint_path.stat().st_size + sum(
        path.stat().st_size for directory in [adapter, *history] for path in directory.rglob("*") if path.is_file())
    require(shutil.disk_usage(destination.parent).free > needed + 1024 ** 3,
            f"Need approximately {needed / 1024 ** 3 + 1:.1f} GiB free to create the independent run")
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.preparing-", dir=destination.parent))
    try:
        print(f"Copying steps 0 through {restart_step - 1} and the learner into the new run", flush=True)
        for directory in history:
            shutil.copytree(directory, staging / directory.name)
            step = int(directory.name[4:])
            append_step_result(staging, step, read_json(directory / f"step{step:02d}.summary.json"))
        # A separate directory also prevents later adapter pruning from touching the source.
        shutil.copytree(adapter, staging / "adapter_initial")
        write_json(staging / "config.json", branch_config)
        (staging / "rewind-launch.yaml").write_text(yaml.safe_dump(launch, sort_keys=False))
        rewritten = dict(payload, next_step=restart_step, adapter_dir="adapter_initial",
                         sampler=sampler, hinge_frontier=frontier)
        print("Saving the checkpoint with the original optimizer tensors", flush=True)
        with (staging / "training_state.pt").open("wb") as handle:
            torch.save(rewritten, handle)
            handle.flush()
            os.fsync(handle.fileno())
        restored = load_checkpoint(staging)
        require(restored["next_step"] == restart_step and restored["sampler"] == sampler
                and restored["adapter_dir"] == "adapter_initial" and restored["hinge_frontier"] == frontier,
                "Checkpoint verification failed")
        require(fingerprint(checkpoint_path) == original and fingerprint(weights) == adapter_before,
                "Source checkpoint changed during preparation")
        receipt = dict(version=1, source=str(source), model_completed_step=model_step,
                       source_adapter=adapter_name, search_completed_step=restart_step - 1,
                       restart_step=restart_step, settings=SETTINGS, source_checkpoint=list(original),
                       optimizer_preserved=True, expansions=sampler["T"], archive_size=len(sampler["states"]),
                       hinge_frontier=frontier, parents=preview)
        write_json(staging / "rewind.json", receipt)
        require(not destination.exists(), f"Destination appeared during preparation at {destination}")
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(f"Prepared {destination}. Next step {restart_step}, model trained through {model_step}.", flush=True)


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    require(source != destination and not destination.is_relative_to(source)
            and not source.is_relative_to(destination), "Source and destination must be separate run directories")
    require(destination.parent.is_dir(), f"Missing run parent directory {destination.parent}")
    with exclusive_lock(destination.parent / f".{destination.name}.prepare.lock", "a"):
        if destination.exists():
            receipt = read_json(destination / "rewind.json")
            require(receipt.get("version") == 1 and receipt.get("source") == str(source)
                    and receipt.get("restart_step") == RESTART_STEP and receipt.get("settings") == SETTINGS,
                    "Existing destination is not this prepared rewind")
            payload = load_checkpoint(destination)
            require(payload["next_step"] >= RESTART_STEP, "Existing rewind checkpoint moved backwards")
            require((destination / payload["adapter_dir"] / "adapter_model.safetensors").is_file(),
                    "Existing rewind learner is missing")
            import yaml
            launch = yaml.safe_load((destination / "rewind-launch.yaml").read_text())
            require(all(launch.get(key) == value for key, value in SETTINGS.items()),
                    "Prepared launch settings have changed")
            print(f"Reusing prepared run at step {payload['next_step']} in {destination}", flush=True)
            return
        # The source's existing resume lock is opened read-only.
        with exclusive_lock(source / ".resume.lock", "rb"):
            create_branch(source, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    args = parser.parse_args()
    prepare(args.source, args.destination)


if __name__ == "__main__":
    main()
