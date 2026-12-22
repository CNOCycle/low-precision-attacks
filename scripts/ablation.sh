#!/usr/bin/env bash
# Ablation: how many final updates need FP32 values (ST-K, FP16, CIFAR models), and ST in the first 20
# updates instead of the last (ST-F20). It reuses the FP32, ST, ST-20, ST-40 and DW runs of main.sh: run main.sh first.
source "$(dirname "$0")/common.sh"

pairs cifar | while read -r dataset model; do
  for approach in st10 st60 st80 st-first20; do attack "$dataset" "$model" fp16 "$approach"; done
  against_fp32 "$dataset" "$model" fp16-st10 fp16-st20 fp16-st40 fp16-st60 fp16-st80 fp16-st fp16-st-first20
done
for dataset in cifar10 cifar100; do
  selected Debenedetti2022Light_XCiT-S12 || continue
  against_fp32 "$dataset" Debenedetti2022Light_XCiT-S12 bf16-st bf16-st-dw bf16-st20 bf16-st20-dw bf16-st40 bf16-st40-dw
done
