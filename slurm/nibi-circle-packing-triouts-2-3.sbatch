#!/bin/bash -l
#SBATCH --job-name=circle-packing-triouts-2-3
#SBATCH --account=def-bghaddar
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=75
#SBATCH --gpus-per-node=h100:2
#SBATCH --mem=512G
#SBATCH --chdir=/home/mmoslem3/scratch/HierDiscover
#SBATCH --output=/home/mmoslem3/scratch/HierDiscover/slurm-%x-%j.out

set -euo pipefail
module load cuda/13.2
source /home/mmoslem3/scratch/unsloth_env/bin/activate

export TTT_CONFIG=configs/circle_packing.yaml
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AVAILABLE_GPUS="${CUDA_VISIBLE_DEVICES:?Slurm did not assign GPUs}"

exit_status=0
for triout in 2 3; do
    for mode in entropic hinge; do
        printf '\nStarting circle packing triout %s (%s) on GPUs %s\n' "$triout" "$mode" "$AVAILABLE_GPUS"
        TRIOUT="$triout" bash ./slurm/nibi-ac1-start.sh "$mode" --num-steps 4 ||
            exit_status=$?
    done
done
exit "$exit_status"
