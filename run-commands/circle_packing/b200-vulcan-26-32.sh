#!/bin/sh
set -eu
CDPATH= cd -- "$(dirname -- "$0")/../.."

export AVAILABLE_GPUS=5
for circles in 26 32; do
    if [ "$circles" = 26 ]; then
        steps=4
        target=2.636
    else
        steps="${C32_STEPS:-4}"
        target=2.940
    fi
    echo "Starting C$circles: $steps steps, GPU 5, Vulcan allocation 2734895"
    TRIOUT="$circles" sh run-commands/circle_packing/hinge.sh \
        --hardware-profile B200_full_ram \
        --num-circles "$circles" --num-steps "$steps" --target "$target" \
        --evaluation-backend vulcan --vulcan-jobs 2734895 \
        --vulcan-host "${VULCAN_HOST:-Vulcan}" \
        --vulcan-python "${VULCAN_PYTHON:-/home/mmoslem3/scratch/unsloth_env/bin/python}" \
        --vulcan-root "${VULCAN_ROOT:-/home/mmoslem3/scratch/hierdiscover-vulcan}"
done
