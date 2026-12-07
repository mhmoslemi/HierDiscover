#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."
export AVAILABLE_GPUS=5
export CUDA_VISIBLE_DEVICES=5
export TTT_LAUNCH_ADVANTAGE_DEFAULT=hinge
export TRIOUT=100
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python3 - <<'PY'
import hashlib
from pathlib import Path
import torch

run = Path("runs/erdos-hinge-1206-1426-triout100")
payload = torch.load(str(run / "training_state.pt"), map_location="cpu", weights_only=False, mmap=True)
bundle_id = hashlib.sha256(Path("run-commands/erdos/archive-candidates.json").read_bytes()).hexdigest()
if bundle_id not in payload.get("manual_archive_imports", []):
    raise SystemExit("Run sh run-commands/erdos/prepare-b200-gpu5.sh before resuming this checkpoint")
if not (run / payload["adapter_dir"]).is_dir():
    raise SystemExit("The checkpoint's saved LoRA adapter directory is missing")
print(f"Prepared archive confirmed; resuming step {payload['next_step']} on GPU 5 with 8 x 24 rollouts.", flush=True)
PY
exec python3 runtime/run_supervisor.py -- python3 orchestrator.py \
    --config configs/erdos-b200-vulcan.yaml \
    --resume runs/erdos-hinge-1206-1426-triout100 \
    --hardware-profile B200_full_ram \
    --coder-model-name "${CODER_MODEL_PATH:-/root/nas/Mohammad/models/gpt-oss-120b}" \
    --groups-per-step 8 --group-size 24 --eval-cpus 2 \
    --evaluation-backend vulcan --vulcan-jobs "${VULCAN_JOBS:-2734895}" \
    --vulcan-python "${VULCAN_PYTHON:-/home/mmoslem3/scratch/unsloth_env/bin/python}" \
    --vulcan-memory-mb "${VULCAN_MEMORY_MB:-20480}" \
    --fused-long-attention "$@"



