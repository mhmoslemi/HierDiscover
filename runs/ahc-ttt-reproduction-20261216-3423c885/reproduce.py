"""Score the unmodified published TTT answers with this checkout's AHC evaluator."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import yaml


root = Path(sys.argv[1]).resolve()
directory = Path(__file__).resolve().parent
cpu_ids = [int(value) for value in sys.argv[2].split(",")]
os.sched_setaffinity(0, set(cpu_ids))
sys.path.insert(0, str(root))

from evaluation.ahc import AHCEvaluator
from evaluation.ahc_assets import SOURCE, cache_directory, prepare_case_inputs
from problems.base import ParentContext
from problems.registry import get_problem


source = json.loads((directory / "source.json").read_text())
original_cache = cache_directory()
private_cache = directory / "cache"
cache_manifest = json.loads((SOURCE / "cache_manifest.json").read_text())["problems"]
for name in ("ahc039", "ahc058"):
    for relative in cache_manifest[name]["files"]:
        target = private_cache / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original_cache / relative, target)
    prepare_case_inputs(name, private_cache)
os.environ["ALE_BENCH_CACHE"] = str(private_cache)

summary = {}
for name in ("ahc039", "ahc058"):
    cfg = yaml.safe_load((root / "configs" / f"{name}.yaml").read_text())
    code = (directory / f"{name}.cpp").read_text()
    digest = hashlib.sha256(code.encode()).hexdigest()
    assert digest == source["files"][f"{name}.cpp"]["sha256"]
    record = {"problem": name, "source_sha256": digest, "config": cfg,
              "cpu_ids": cpu_ids, "candidate_workers": 1,
              "published_total": source["published_totals"][name]}
    evaluator = None
    started = time.monotonic()
    print(json.dumps({"event": "starting", "problem": name, "budget_s": cfg["budget_s"],
                      "eval_cpus": cfg["eval_cpus"], "cpu_ids": cpu_ids}), flush=True)
    try:
        evaluator = AHCEvaluator(sys.executable, name, cpu_ids, 1,
                                 budget_s=cfg["budget_s"], eval_cpus=cfg["eval_cpus"])
        print(json.dumps({"event": "ready", "problem": name,
                          "worker_log": str(evaluator.log_path)}), flush=True)
        problem = get_problem(name, cfg)
        problem._evaluator = evaluator
        result = problem.compute_reward(f"```cpp\n{code}\n```", ParentContext(), cfg["sandbox_timeout_s"])
        record["result"] = asdict(result)
        record["identity"] = evaluator.identity
        cases = result.metrics.get("ahc_case_results", [])
        total = sum(case["absolute_score"] for case in cases)
        record["summary"] = {"valid": result.valid, "cases": len(cases), "total": total,
                             "mean": result.raw_score, "reward": result.reward,
                             "status_counts": result.metrics.get("ahc_status_counts", {}),
                             "published_total": record["published_total"],
                             "difference": total - record["published_total"],
                             "difference_percent": 100 * (total / record["published_total"] - 1),
                             "message": result.msg}
    except Exception as error:
        record["summary"] = {"error": f"{type(error).__name__}: {error}"}
        traceback.print_exc()
    finally:
        if evaluator is not None:
            try:
                evaluator.close()
            except Exception as error:
                record["cleanup_error"] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
        record["wall_seconds"] = time.monotonic() - started
        (directory / f"{name}.result.json").write_text(json.dumps(record, indent=2) + "\n")
        summary[name] = {**record["summary"], "wall_seconds": record["wall_seconds"]}
        (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({"event": "finished", "problem": name, **summary[name]}), flush=True)
