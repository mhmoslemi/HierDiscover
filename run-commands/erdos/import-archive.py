#!/usr/bin/env python3
"""Import verified saved constructions into a stopped Erdős checkpoint on CPU."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_RUN = ROOT / "runs/erdos-hinge-1206-1426-triout100"


def fingerprint(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def import_candidates(run, bundle_path):
    import torch
    from problems.erdos import verify_c5_solution
    from search.sampler import State, make_sampler

    checkpoint = run / "training_state.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}; run this where the full checkpoint exists")
    config = json.loads((run / "config.json").read_text())
    if config.get("problem") != "erdos" or config.get("advantage_mode") != "hinge":
        raise ValueError("Expected the stopped Erdős hinge run")
    bundle_bytes = bundle_path.read_bytes()
    bundle = json.loads(bundle_bytes)
    bundle_id = hashlib.sha256(bundle_bytes).hexdigest()
    if bundle.get("version") != 1 or bundle.get("problem") != "erdos":
        raise ValueError("Unsupported import bundle")
    original = fingerprint(checkpoint)
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    if payload.get("version") not in (2, 3, 4) or not all(key in payload for key in (
            "sampler", "optimizer", "adapter_dir", "next_step", "hinge_frontier")):
        raise ValueError("Expected a complete hinge training checkpoint")
    adapter = run / payload["adapter_dir"]
    if adapter.parent != run or not adapter.is_dir() or not any(adapter.iterdir()):
        raise ValueError(f"Missing checkpoint adapter: {adapter}")
    if bundle_id in payload.get("manual_archive_imports", []):
        print("This exact candidate bundle is already imported; checkpoint unchanged.")
        return

    sampler = make_sampler(
        parent_selection=payload["sampler"].get("selection_mode", "puct"),
        num_seeds=1, problem_name="erdos", puct_c=config["puct_c"],
        max_buffer_size=config["max_buffer_size"],
        topk_children=config["topk_children_per_parent"],
    )
    sampler.load_state_dict(payload["sampler"])
    before = sampler.state_dict()
    old_best = sampler.best_raw_state(maximize=False).raw_score
    existing = {tuple(state.construction): state.id for state in sampler._states
                if state.construction}
    states, receipt_rows = [], []
    for candidate in bundle["candidates"]:
        values = [float(value) for value in candidate["construction"]]
        if not 1 <= len(values) <= 5000 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"Invalid construction: {candidate['source']}")
        raw = float(verify_c5_solution(values, float(candidate["raw_score"]), len(values)))
        if not math.isfinite(raw) or raw <= 0 or not candidate["code"].strip():
            raise ValueError(f"Invalid candidate: {candidate['source']}")
        state = State.make(
            timestep=int(payload["next_step"]) - 1, value=1.0 / raw,
            raw_score=raw, code=candidate["code"], construction=values,
            construction_length=len(values), observation=candidate.get("stdout", ""),
        )
        state.id = str(uuid.uuid5(uuid.NAMESPACE_URL, bundle_id + candidate["source"]))
        duplicate_id = existing.get(tuple(values))
        if duplicate_id is None:
            states.append(state)
            existing[tuple(values)] = state.id
        receipt_rows.append({"source": candidate["source"], "kind": candidate["kind"],
                             "duplicate_of": duplicate_id, "state": asdict(state)})

    # Imported solutions are independent roots, without fabricated parent visits.
    sampler.import_legacy_states(states)
    after = sampler.state_dict()
    for key in ("n", "m", "T"):
        if before[key] != after[key]:
            raise RuntimeError(f"Import unexpectedly changed search statistics: {key}")
    retained = {state.id for state in sampler._states}
    for row in receipt_rows:
        row["retained"] = (row["duplicate_of"] or row["state"]["id"]) in retained
    for row in receipt_rows:
        if row["kind"] == "donor" and not row["retained"]:
            raise RuntimeError(f"Donor candidate was pruned; checkpoint unchanged: {row['source']}")
    best = sampler.best_raw_state(maximize=False)
    old_frontier = payload["hinge_frontier"]
    payload["hinge_frontier"] = max(float(old_frontier) if old_frontier is not None else -math.inf,
                                    float(best.value))
    payload["sampler"] = after
    payload["manual_archive_imports"] = [*payload.get("manual_archive_imports", []), bundle_id]
    if fingerprint(checkpoint) != original:
        raise RuntimeError("Checkpoint changed during import; refusing to overwrite it")
    backup = run / f"training_state.before-archive-import-{uuid.uuid4().hex[:12]}.pt"
    os.link(checkpoint, backup)
    if fingerprint(backup) != original:
        raise RuntimeError("Checkpoint changed during backup; refusing to overwrite it")
    receipt = run / "manual_candidates" / f"erdos-import-{bundle_id[:16]}.json"
    receipt.parent.mkdir(exist_ok=True)
    receipt.write_text(json.dumps({"bundle_id": bundle_id, "backup": backup.name,
        "next_step": payload["next_step"], "best_before": old_best,
        "best_after": best.raw_score, "hinge_frontier_before": old_frontier,
        "hinge_frontier_after": payload["hinge_frontier"], "candidates": receipt_rows},
        indent=2, allow_nan=False) + "\n")
    fd, name = tempfile.mkstemp(prefix=".archive-import-", suffix=".pt", dir=run)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if fingerprint(checkpoint) != original:
            raise RuntimeError("Checkpoint changed while saving; refusing to overwrite it")
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Imported {len(states)} unique candidates; {sum(s.id in retained for s in states)} retained.")
    print(f"Best raw: {old_best:.15f} -> {best.raw_score:.15f}; next step: {payload['next_step']}")
    print(f"LoRA and optimizer preserved. Backup: {backup}\nReceipt: {receipt}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).with_name("archive-candidates.json"))
    args = parser.parse_args()
    run = args.run_dir.resolve()
    with ExitStack() as stack:
        for name in (".resume.lock", "manual-archive.lock"):
            handle = stack.enter_context((run / name).open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError("Stop this run's trainer/importer before modifying its checkpoint")
        import_candidates(run, args.bundle)


if __name__ == "__main__":
    main()
