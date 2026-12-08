#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

export AVAILABLE_GPUS=4,5,6,7
run_dir=runs/circle_packing-hinge-1206-1425-triout32
config_path=$(mktemp)
trap 'rm -f "$config_path"' 0
export TTT_CONFIG="$config_path"

python3 - "$run_dir" "$config_path" 50 "$@" <<'PY'
import json
import os
from pathlib import Path
import sys

from config_validation import (
    COMMON_OPTIONAL_KEYS, COMMON_REQUIRED_KEYS,
    PROBLEM_OPTIONAL_KEYS, PROBLEM_REQUIRED_KEYS, validate_problem_config,
)
from runtime.hardware_profiles import generation_cpu_ids

run_dir, config_path, offset = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
if not (run_dir / "training_state.pt").is_file():
    sys.exit(f"Restore training_state.pt and its LoRA adapter in {run_dir} before resuming.")

saved = json.loads((run_dir / "config.json").read_text())
allowed = (COMMON_REQUIRED_KEYS | COMMON_OPTIONAL_KEYS
           | PROBLEM_REQUIRED_KEYS["circle_packing"] | PROBLEM_OPTIONAL_KEYS["circle_packing"])
config = {key: value for key, value in saved.items() if key in allowed}
config.update(hardware_profile="B300_full_ram", num_steps=12, local_eval_workers=50,
              evaluation={"local": True, "nibi": [], "vulcan": []})
validate_problem_config(config, source=config_path)

# Reserve inference cores, then give each run 50 distinct one-CPU evaluation slots.
cpus = sorted(os.sched_getaffinity(0))
inference = generation_cpu_ids("B200_full_ram", 4, cpu_ids=cpus)
evaluation = [cpu for cpu in cpus if cpu not in set(inference)]
if len(evaluation) < 100:
    sys.exit(f"Both runs need 100 evaluation CPUs after inference reservations; found {len(evaluation)}.")
selected = evaluation[offset:offset + 50]
launch_cpus = sorted(inference + selected)
reserved = generation_cpu_ids("B200_full_ram", 4, cpu_ids=launch_cpus)
if set(launch_cpus) - set(reserved) != set(selected):
    sys.exit("CPU topology changed the inference reservation; cannot isolate 50 evaluation CPUs.")
os.sched_setaffinity(0, launch_cpus)
config_path.write_text(json.dumps(config, indent=2) + "\n")
print(f"Resuming {run_dir.name}: GPUs {os.environ['AVAILABLE_GPUS']}; "
      f"50 local evaluation CPUs {selected}; steps 6–11; no per-evaluation RAM cap.", flush=True)
os.execvpe("sh", ["sh", "run-commands/circle_packing/hinge.sh",
                 "--resume", str(run_dir), "--hardware-profile", "B300_full_ram",
                 "--coder-model-name", "/home/mhm/models/gpt-oss-120b",
                 "--evaluation-backend", "local", "--num-steps", "12", *sys.argv[4:]],
            os.environ)
PY
