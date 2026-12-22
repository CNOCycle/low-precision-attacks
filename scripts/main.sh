#!/usr/bin/env bash
# Main results (and the per-model results of the appendix): ST and ST-K against the FP32 attack, DW on XCiT-S12,
# and the seed-to-seed spread of the FP32 attack. It also runs its references: the FP32 attack and Verify in each
# low-precision format (LOW_PRECISIONS drops TF32 on GPUs older than Ampere: LOW_PRECISIONS="fp16 bf16").
# The attack time of every run is attack_seconds in its result.json; the speedup is the FP32 run's time
# divided by the run's time, both measured on the same GPU.
source "$(dirname "$0")/common.sh"
LOW_PRECISIONS=${LOW_PRECISIONS:-tf32 fp16 bf16}

# References: the FP32 attack and Verify (all eleven models)
pairs | while read -r dataset model; do
  attack "$dataset" "$model" fp32 native
  for p in $LOW_PRECISIONS; do attack "$dataset" "$model" "$p" verify; done
done

# ST at every update and in the last 20 updates (all eleven models, FP16 and BF16)
pairs | while read -r dataset model; do
  for p in fp16 bf16; do attack "$dataset" "$model" "$p" st; attack "$dataset" "$model" "$p" st20; done
done
# ST in the last 40 updates (CIFAR models)
pairs cifar | while read -r dataset model; do
  for p in fp16 bf16; do attack "$dataset" "$model" "$p" st40; done
done
# DW: depthwise convolutions in FP32, BF16 on XCiT-S12 (the only evaluated model with depthwise convolutions)
for dataset in cifar10 cifar100; do
  for approach in st-dw st20-dw st40-dw; do attack "$dataset" Debenedetti2022Light_XCiT-S12 bf16 "$approach"; done
done
# FP32 attack with another seed: the seed-to-seed spread (CIFAR models)
pairs cifar | while read -r dataset model; do attack "$dataset" "$model" fp32 native -seed1 --seed 1; done

pairs | while read -r dataset model; do
  runs=()
  for p in $LOW_PRECISIONS; do runs+=("$p-verify"); done
  for p in fp16 bf16; do runs+=("$p-st20" "$p-st"); done
  [[ $dataset != imagenet ]] && runs+=(fp16-st40 bf16-st40 fp32-native-seed1)
  [[ $model == Debenedetti2022Light_XCiT-S12 ]] && runs+=(bf16-st-dw bf16-st20-dw bf16-st40-dw)
  against_fp32 "$dataset" "$model" "${runs[@]}"
done
