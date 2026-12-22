#!/usr/bin/env bash
# Gradient scale: the FP16 attack with a constant gradient factor that lifts underflowing input gradients,
# on ImageNet ResNet-50 and WRN-50-2, against the FP32 and the unscaled FP16 attack (run here when missing). The factor
# is the model's FP16 gradient-scale window, estimated from the first 128 test images.
source "$(dirname "$0")/common.sh"

for model in Salman2020Do_R50 Salman2020Do_50_2; do
  selected "$model" || continue
  window="$OUT/imagenet/$model/scale-window.json"
  if [[ ! -f "$window" ]]; then
    lowprec scale-window --model "$model" --dataset imagenet --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" \
      --n-examples 128 --out "$window"
  fi
  scale=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['fp16_grad_scale'])" "$window")
  echo "== imagenet $model: gradient factor $scale"
  attack imagenet "$model" fp32 native
  attack imagenet "$model" fp16 native
  attack imagenet "$model" fp16 native -scaled --grad-scale "$scale" --grad-check
  against_fp32 imagenet "$model" fp16-native fp16-native-scaled
done
