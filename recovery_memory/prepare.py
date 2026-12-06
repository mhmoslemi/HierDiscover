#!/usr/bin/env python3
"""Collect saved memory failures and their original inputs; never execute them."""

import ast
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from evaluation.reward import extract_python_code
from generation.output_validation import ttt_ac1_program, ttt_ac1_python_block

RUNS = {
    name: ROOT / "runs" / f"{name}-hinge-1206-1426-triout100"
    for name in ("ac1", "erdos")
}
MEMORY = re.compile(
    r"bad_alloc|MemoryError|out.of.memory|cannot allocate|unable to allocate|"
    r"arraymemoryerror|oom.kill|cannot mmap|memory limit", re.I)


def load(path):
    return json.loads(path.read_text())


def construction(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, list) or not value:
        raise ValueError("Original parent construction is missing")
    values = [float(x) for x in value]
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite parent construction")
    return values


def main():
    if (HERE / "manifest.json").exists():
        raise SystemExit("manifest.json already exists; keep the original recovery snapshot")
    jobs, runs = [], {}
    for name, run in RUNS.items():
        cfg = load(run / "config.json")
        nodes = {}
        rows = []
        for path in sorted(run.glob("step*/*.meta.json")):
            meta = load(path)
            rows.append((path, meta))
            if meta.get("node_id") and meta.get("construction"):
                nodes[meta["node_id"]] = meta
        steps = sorted({int(meta["step"]) for _, meta in rows})[-10:]
        selected = []
        for path, meta in rows:
            if int(meta["step"]) not in steps or meta.get("valid") is not False:
                continue
            msg = str(meta.get("msg") or "")
            if not (MEMORY.search(msg) or (msg.strip() == "run_failed:" and
                    MEMORY.search(str(meta.get("sandbox_stdout") or "")))):
                continue
            selected.append((path, meta))
        runs[name] = {"source_run": str(run.relative_to(ROOT)), "steps": steps,
                      "completed_steps": [s for s in steps if
                          (run / f"step{s:02d}" / f"step{s:02d}.summary.json").exists()],
                      "config": cfg, "count": len(selected)}
        valid = [(p, m) for p, m in rows if m.get("valid") is True
                 and m.get("raw_score") is not None and math.isfinite(m["raw_score"])]
        if valid:
            best_path, best_meta = min(valid, key=lambda row: row[1]["raw_score"])
            runs[name]["baseline_best"] = {
                "raw_score": best_meta["raw_score"],
                "source_meta": str(best_path.relative_to(ROOT))}
        for path, meta in selected:
            step, group = int(meta["step"]), int(meta["group"])
            selections = load(path.parent / f"step{step:02d}.parents.json")["parents"]
            parent_row = next(row for row in selections if int(row["group"]) == group)
            parent_meta = nodes.get(parent_row["parent_id"], {})
            original = meta.get("parent_construction") or parent_row.get("seed_construction")
            values = construction(original or parent_meta.get("construction"))
            parent = {"code": "", "construction": values,
                      "value": meta.get("parent_value", parent_row["parent_reward"]),
                      "raw_score": meta.get("parent_raw_score", parent_row["parent_raw_score"]),
                      "observation": parent_meta.get("sandbox_stdout", ""),
                      "previous_raw_score": None, "poisson": parent_meta.get("poisson")}
            response_path = path.with_name(path.name.replace(".meta.json", ".txt"))
            response = response_path.read_text()
            code = (ttt_ac1_program(ttt_ac1_python_block(response))
                    if cfg.get("ac1_ttt_rollouts") else extract_python_code(response))
            if not code:
                raise ValueError(f"Missing saved Python program: {response_path}")
            ast.parse(code, filename=str(response_path))
            stem = path.name.removesuffix(".meta.json")
            directory = HERE / "inputs" / name / stem
            directory.mkdir(parents=True)
            shutil.copy2(path, directory / "original.meta.json")
            shutil.copy2(response_path, directory / "response.txt")
            (directory / "program.py").write_text(code)
            (directory / "parent.json").write_text(json.dumps(parent, allow_nan=False))
            hashes = {filename: hashlib.sha256((directory / filename).read_bytes()).hexdigest()
                      for filename in ("program.py", "parent.json", "response.txt", "original.meta.json")}
            jobs.append({"id": f"{name}/{stem}", "problem": name, "step": step,
                         "group": group, "rollout": int(meta["rollout"]),
                         "source_meta": str(path.relative_to(ROOT)),
                         "input_dir": str(directory.relative_to(HERE)), "sha256": hashes})
        print(f"{name}: steps {steps}; {len(selected)} memory-failed programs copied")
    manifest = {"version": 1, "runs": runs, "jobs": jobs}
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
    print(f"Prepared {len(jobs)} programs; no candidates executed.")


if __name__ == "__main__":
    main()
