#!/usr/bin/env bash
# Download and load the pre-trained models of the paper into MODEL_DIR (default: models), through RobustBench, then
# check every checkpoint against scripts/weights.sha256.
#
# Weights already on disk: place them in RobustBench's layout, MODEL_DIR/<dataset>/Linf/<model>.pt; they are loaded and
# checked as they are, and nothing is downloaded. (A single checkpoint elsewhere can also be passed to any lowprec
# command with --weights FILE --sha256 HEX.)
set -euo pipefail
MODEL_DIR=${MODEL_DIR:-models}

lowprec download --model-dir "$MODEL_DIR" --dataset cifar10 \
  --models Chen2021LTD_WRN34_10 Addepalli2022Efficient_RN18 Engstrom2019Robustness Debenedetti2022Light_XCiT-S12
lowprec download --model-dir "$MODEL_DIR" --dataset cifar100 \
  --models Chen2021LTD_WRN34_10 Addepalli2022Efficient_RN18 Debenedetti2022Light_XCiT-S12
lowprec download --model-dir "$MODEL_DIR" --dataset imagenet \
  --models Xu2024MIMIR_Swin-L Salman2020Do_R18 Salman2020Do_R50 Salman2020Do_50_2

# Check the checkpoints against the released digests
python3 - "$MODEL_DIR" "$(dirname "$0")/weights.sha256" <<'PY'
import sys
from pathlib import Path
from lowprec.models import file_sha256
root, failed = Path(sys.argv[1]), 0
for line in Path(sys.argv[2]).read_text().split('\n'):
    if not line.strip():
        continue
    digest, name = line.split()
    ok = (root / name).is_file() and file_sha256(root / name) == digest
    failed += not ok
    print('{}: {}'.format(name, 'OK' if ok else 'FAILED'))
sys.exit(1 if failed else 0)
PY
