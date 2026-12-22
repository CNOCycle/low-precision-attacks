# Settings and helpers shared by the experiment scripts. Override any setting with an environment variable:
#
#   OUT          output folder (default: results)
#   MODEL_DIR    weights folder (default: models)
#   DATA_DIR     CIFAR download folder, and for ImageNet the folder that holds val/ (default: data)
#   N_EXAMPLES   attack only the first N test images (default: the full test set)
#   BATCH_SIZE   images per batch (default: lowprec's per-dataset default)
#   ONLY         run only the models whose RobustBench name contains this text
#
# Every run writes OUT/<dataset>/<model>/<precision>-<approach>/{result.json,per_example.npz}. A run whose result.json
# exists is skipped, so an interrupted script continues where it stopped.

set -euo pipefail

OUT=${OUT:-results}
MODEL_DIR=${MODEL_DIR:-models}
DATA_DIR=${DATA_DIR:-data}
N_EXAMPLES=${N_EXAMPLES:-}
BATCH_SIZE=${BATCH_SIZE:-}
ONLY=${ONLY:-}

# The eleven models of the main evaluation (RobustBench L-infinity identifiers).
CIFAR10_MODELS="Chen2021LTD_WRN34_10 Addepalli2022Efficient_RN18 Engstrom2019Robustness Debenedetti2022Light_XCiT-S12"
CIFAR100_MODELS="Chen2021LTD_WRN34_10 Addepalli2022Efficient_RN18 Debenedetti2022Light_XCiT-S12"
IMAGENET_MODELS="Xu2024MIMIR_Swin-L Salman2020Do_R18 Salman2020Do_R50 Salman2020Do_50_2"

selected() { [[ -z "$ONLY" || "$1" == *"$ONLY"* ]]; }

# Every (dataset, model) pair of the main evaluation, one per line; with "cifar" only the seven CIFAR pairs.
pairs() {
  local m
  for m in $CIFAR10_MODELS; do echo "cifar10 $m"; done
  for m in $CIFAR100_MODELS; do echo "cifar100 $m"; done
  if [[ "${1:-all}" != cifar ]]; then for m in $IMAGENET_MODELS; do echo "imagenet $m"; done; fi
}

# attack DATASET MODEL PRECISION APPROACH [TAG [extra lowprec attack options]]: one run, skipped when it exists.
attack() {
  local dataset=$1 model=$2 precision=$3 approach=$4 tag=${5:-}
  shift 4; [[ $# -gt 0 ]] && shift
  selected "$model" || return 0
  local out="$OUT/$dataset/$model/$precision-$approach$tag"
  if [[ -f "$out/result.json" ]]; then echo "done: $out"; return 0; fi
  lowprec attack --model "$model" --dataset "$dataset" --precision "$precision" --approach "$approach" \
    --model-dir "$MODEL_DIR" --data-dir "$DATA_DIR" ${N_EXAMPLES:+--n-examples "$N_EXAMPLES"} \
    ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"} --out "$out" "$@"
}

# against_fp32 DATASET MODEL RUN...: missed and gained successes of the runs against the model's FP32 attack.
against_fp32() {
  local dataset=$1 model=$2; shift 2
  selected "$model" || return 0
  local base="$OUT/$dataset/$model" runs=() run
  for run in "$@"; do runs+=("$base/$run"); done
  echo "== $dataset $model"
  lowprec compare "${runs[@]}" --reference "$base/fp32-native"
}
