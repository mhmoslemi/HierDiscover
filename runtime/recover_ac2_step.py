"""Record one explicitly skipped AC2 evaluation without rerunning its batch."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

if not __package__ and __file__ != "<stdin>":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def recover(run, step, group, rollout, *, apply=False):
    from experiment_io import load_rollout_logprobs, load_rollout_token_ids, _atomic_write_bytes

    run = Path(run).resolve()
    config = json.loads((run / "config.json").read_text())
    if config.get("problem") != "ac2":
        raise ValueError("This recovery only supports AC2")
    directory = run / f"step{step:02d}"
    if (directory / f"step{step:02d}.summary.json").exists():
        raise ValueError("Refusing to change a step that already has a training summary")
    settings = json.loads((directory / f"step{step:02d}.parents.json").read_text())["rollout_config"]
    groups, size = settings["groups_per_step"], settings["group_size"]
    if not (0 <= group < groups and 0 <= rollout < size):
        raise ValueError("Requested rollout is outside the saved batch")
    target = directory / f"step{step:02d}_group{group:02d}_rollout{rollout:03d}.meta.json"
    original = target.read_bytes()
    selected = json.loads(original)
    recovered = selected.get("manual_recovery", {}).get("kind") == "skip_stalled_ac2_scoring"
    orders = set()
    count = 0
    for g in range(groups):
        for r in range(size):
            base = directory / f"step{step:02d}_group{g:02d}_rollout{r:03d}"
            path = base.with_suffix(".meta.json")
            meta = json.loads(path.read_text())
            if (meta.get("step"), meta.get("group"), meta.get("rollout"), meta.get("parent_group")) != (step, g, r, g):
                raise ValueError(f"Mismatched rollout coordinates: {path}")
            for suffix in (".txt", ".prompt.txt"):
                if not base.with_suffix(suffix).is_file():
                    raise ValueError(f"Missing saved rollout artifact: {base}{suffix}")
            tokens = load_rollout_token_ids(base.with_suffix(".tokens.zlib"))
            behavior = load_rollout_logprobs(base.with_suffix(".behavior_logprobs.zlib"))
            if not tokens or len(tokens) != meta["n_response_tokens"] or len(tokens) != len(behavior):
                raise ValueError(f"Incomplete saved policy inputs: {path}")
            if path == target:
                if not recovered and meta.get("status") != "evaluation_pending":
                    raise ValueError("Only an explicitly pending rollout can be marked invalid")
                continue
            if meta.get("status") != "evaluated" or type(meta.get("reward")) not in (float, int):
                raise ValueError(f"Another rollout has no completed reward: {path}")
            order = meta.get("evaluation_order")
            if type(order) is not int or order in orders:
                raise ValueError(f"Missing or duplicate evaluation order: {path}")
            orders.add(order)
            count += 1
    if orders != set(range(groups * size - 1)):
        raise ValueError("The other evaluations must have a complete, contiguous completion order")
    if recovered:
        if selected.get("valid") is not False or selected.get("reward") != config["fail_score"]:
            raise ValueError("Recorded recovery no longer matches the invalid outcome")
        return {"step": step, "completed": count + 1, "already_recovered": True}
    replacement = dict(selected, status="evaluated", reward=float(config["fail_score"]),
                       raw_score=None, valid=False, parsed=True, ran=True, poisson=None,
                       failure_kind="timeout", sandbox_stdout="", evaluation_order=count,
                       msg="Manually invalidated at user request: AC2 scoring stalled after its sandbox exited.",
                       manual_recovery={"kind": "skip_stalled_ac2_scoring",
                                        "time_utc": datetime.now(timezone.utc).isoformat(),
                                        "original_sha256": hashlib.sha256(original).hexdigest()})
    if apply:
        with (run / ".resume.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if target.read_bytes() != original:
                raise ValueError("Rollout changed during recovery; nothing was overwritten")
            backup = directory / "recovery" / target.name
            if backup.exists() and backup.read_bytes() != original:
                raise ValueError("Recovery backup already exists with different contents")
            _atomic_write_bytes(backup, original)
            _atomic_write_bytes(target, (json.dumps(replacement, indent=2) + "\n").encode())
    return {"step": step, "preserved_evaluations": count, "invalidated": [group, rollout],
            "applied": apply, "rollouts": groups * size}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run")
    parser.add_argument("--step", type=int, required=True)
    parser.add_argument("--group", type=int, required=True)
    parser.add_argument("--rollout", type=int, required=True)
    parser.add_argument("--apply", action="store_true", help="write the invalid outcome and preserve the original metadata")
    args = parser.parse_args()
    print(json.dumps(recover(args.run, args.step, args.group, args.rollout, apply=args.apply), indent=2))


if __name__ == "__main__":
    main()
