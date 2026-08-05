#!/usr/bin/env bash
# Full evaluation: 15 corruptions × (PASCAL-C + COCO-C) + FoggyCityscapes
# Usage:
#   GPUS=0,1,2,3 bash run_eval.sh                # Swin-T (default)
#   MODEL=swinB GPUS=0,1,2,3 bash run_eval.sh    # Swin-B
#   CORRUPT=Fog GPUS=0 bash run_eval.sh          # single corruption
set -euo pipefail
cd "$(dirname "$0")"

MODEL="${MODEL:-swinT}"
GPUS="${GPUS:-0}"
METHOD="GDINO_IOU_VISTOKEN"
CORRUPTIONS="Brit Contr Defoc Elast Fog Frost Gauss Glass Impul Jpeg Motn Pixel Shot Snow Zoom"

run_one() {
    local cfg="$1" out="$2"
    echo "=== $out ($MODEL, $METHOD) ==="
    CUDA_VISIBLE_DEVICES="$GPUS" python main_gdino.py \
        --config-file "$cfg" \
        --model "$MODEL" \
        --method "$METHOD" \
        --output_dir "$out"
}

# PASCAL-C
for c in $CORRUPTIONS; do
    run_one "configs/GDINO/GDINO_PASCAL_C_${c}.yaml" "output/PASCAL_${c}"
done

# COCO-C
for c in $CORRUPTIONS; do
    run_one "configs/GDINO/GDINO_COCO_C_${c}.yaml" "output/COCO_${c}"
done

# FoggyCityscapes
run_one "configs/GDINO/GDINO_cityscape.yaml" "output/foggy"

echo "=== All done ==="
