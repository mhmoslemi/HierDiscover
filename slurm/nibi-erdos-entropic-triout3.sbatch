#!/bin/bash -l
#SBATCH --job-name=erdos-entropic-triout3
#SBATCH --account=def-boyuwang
#SBATCH --time=0-12:00:00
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

# The shared Nibi launcher selects the task through TTT_CONFIG.
export TTT_CONFIG=configs/erdos.yaml
export TRIOUT=3
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export AVAILABLE_GPUS="${CUDA_VISIBLE_DEVICES:?Slurm did not assign GPUs}"

exec bash ./slurm/nibi-ac1-start.sh entropic "$@"
