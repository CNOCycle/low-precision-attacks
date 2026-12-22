# When Low Precision Weakens Adversarial Attacks: Analysis and Targeted Corrections

Code for the paper **When Low Precision Weakens Adversarial Attacks: Analysis and Targeted Corrections**
([arXiv:2612.03977](https://arxiv.org/abs/2612.03977)), and
`lowprec`, a small PyTorch package for running adversarial attacks in FP16, BF16 or TF32 without losing attack
strength.

Running an attack in FP16 or BF16 makes robustness evaluation much cheaper, but it also makes the attack weaker: APGD
takes every decision (did the loss rise, which point is the best so far, is the image broken) from rounded logits, and
the low-precision attack overstates robustness. Checking the final adversarial examples in FP32 does not detect the
images it never broke. The paper splits the loss gap into an evaluation term and a search-path term, locates where
rounding enters the attack, and evaluates two targeted corrections:

- **ST** gives the attack true-FP32 logit *values* while its gradient stays in low precision (straight-through).
  **ST-K** applies the correction only in the last K updates of each APGD run.
- **DW** runs the operators in front of sensitive normalizations (here: depthwise convolutions) in FP32, for the few
  BF16 models whose gradient is misdirected.

Correcting the attack's values only in its last updates retains most of the low-precision speedup while keeping the
attack success rate close to FP32. Correcting them at every update matches FP32 on almost all evaluated models, at the
cost of most of the speedup.

## Installation

Python 3.9 or newer. Install PyTorch and torchvision for your CUDA version from
[pytorch.org](https://pytorch.org/get-started/locally/), then:

```sh
pip install git+https://github.com/CNOCycle/low-precision-attacks.git      # the lowprec package only

git clone https://github.com/CNOCycle/low-precision-attacks.git            # or, to reproduce the paper
cd low-precision-attacks
pip install -e .
```

`lowprec` installs [RobustBench](https://github.com/RobustBench/robustbench) (pinned), which brings the model zoo,
the data loaders and [AutoAttack](https://github.com/fra31/auto-attack).

## Pre-trained models and data

All models are L-infinity entries of the RobustBench model zoo, loaded as released:

| Model | Data | RobustBench identifier |
| --- | --- | --- |
| ResNet-18 | CIFAR-10, CIFAR-100 | `Addepalli2022Efficient_RN18` |
| ResNet-50 | CIFAR-10 | `Engstrom2019Robustness` |
| WRN-34-10 | CIFAR-10, CIFAR-100 | `Chen2021LTD_WRN34_10` |
| XCiT-S12 | CIFAR-10, CIFAR-100 | `Debenedetti2022Light_XCiT-S12` |
| ResNet-18 | ImageNet | `Salman2020Do_R18` |
| ResNet-50 | ImageNet | `Salman2020Do_R50` |
| WRN-50-2 | ImageNet | `Salman2020Do_50_2` |
| Swin-L | ImageNet | `Xu2024MIMIR_Swin-L` |

```sh
bash scripts/download_weights.sh          # all models into ./models (MODEL_DIR=... to change), checked by SHA-256
```

Weights already on disk are used without downloading: put them in RobustBench's layout,
`MODEL_DIR/<dataset>/Linf/<model>.pt`, and pass `--model-dir MODEL_DIR` (or `MODEL_DIR=...` to the scripts), or pass one
checkpoint file directly with `--weights FILE`. `--sha256 HEX` checks a file before it is loaded (the digests are in
[`scripts/weights.sha256`](scripts/weights.sha256)), and `--no-download` turns a missing file into an error instead of
a download.

CIFAR-10 and CIFAR-100 are downloaded into `./data` on first use. ImageNet results use RobustBench's fixed
5,000-image evaluation subset of the validation set: place the ImageNet validation images in RobustBench's layout,
`DATA_DIR/val/<wnid>/<image>.JPEG`, and pass `--data-dir DATA_DIR` (or `DATA_DIR=...` to the scripts).

## Usage

The corrections are in [`src/lowprec/st.py`](src/lowprec/st.py) (ST, ST-K, ST-FK) and
[`src/lowprec/depthwise.py`](src/lowprec/depthwise.py) (DW). ST is a wrapper around the model the attack sees:

```python
from lowprec import StraightThroughModel, wrap_precision

low = wrap_precision(model, 'bf16')            # the model under BF16 autocast, FP32 logits out
attack_model = StraightThroughModel(low, model)
# forward: low(x) + (model(x) - low(x)).detach()  -> FP32 values, BF16 gradient
```

`run_attack` runs APGD-CE and targeted APGD (AutoAttack's standard settings) with an approach, and `compare` pairs two
runs image by image. A complete example: attack a robust CIFAR-10 ResNet-18 on 500 test images in BF16, natively and with
ST, and compare both with the FP32 attack (a few minutes on one GPU):

```python
from lowprec import compare, run_attack
from lowprec.data import load_dataset
from lowprec.models import load_model

model = load_model('Addepalli2022Efficient_RN18', 'cifar10')     # downloads into ./models on first use
images, labels = load_dataset('cifar10', n_examples=500)         # downloads into ./data on first use
eps = 8 / 255

_, fp32 = run_attack(model, images, labels, eps, precision='fp32', approach='native')
for approach in ('native', 'st', 'st20'):
    result, outcomes = run_attack(model, images, labels, eps, precision='bf16', approach=approach)
    paired = compare(outcomes, fp32)   # missed and gained successes against the FP32 attack, net change, sign-test p
    print('bf16 {:7s} robust {:.1%}  missed {:3d}  gained {:3d}  net {:+d}  (p={:.2g})'.format(
        approach, result['robust_acc'], paired['missed'], paired['gained'], paired['net'], paired['p']))
```

The same from the command line:

```sh
lowprec attack --model Addepalli2022Efficient_RN18 --dataset cifar10 --precision fp32 --approach native --out runs/fp32
lowprec attack --model Addepalli2022Efficient_RN18 --dataset cifar10 --precision bf16 --approach st20   --out runs/bf16-st20
lowprec compare runs/bf16-st20 --reference runs/fp32
```

| Approach | The attack sees |
| --- | --- |
| `native` | the model at `--precision` |
| `verify` | as `native`, with AutoAttack's success bookkeeping in FP32 |
| `st` | FP32 logit values with the low-precision gradient, at every call |
| `st<K>` | ST in the last K of the 100 updates of each APGD run (ST-K), e.g. `st20` |
| `st-first<K>` | ST in the first K updates (a placement control) |
| suffix `-dw` | depthwise convolutions in FP32 (DW), e.g. `st20-dw` |

Other commands: `lowprec scale-window` (the FP16 gradient-scale window) and `lowprec download`. `lowprec COMMAND --help`
lists their options. New attack variants can add their own names with `lowprec.register_approach`.

## Reproducing the paper

Each script runs the attacks of one or more tables and prints the missed and gained successes against the FP32
attack; the values to compare with are in the paper's tables. All runs use the full test sets (10,000 CIFAR images,
the 5,000-image ImageNet subset), APGD-CE and targeted APGD with nine target classes, 100 updates and seed 0.

| Result | Script | Runs |
| --- | --- | --- |
| Main results and attack times | `scripts/main.sh` | FP32, Verify, ST, ST-20, ST-40, DW and the FP32 seed spread |
| Which updates need FP32 values | `scripts/ablation.sh` | ST-K for K = 10 to 100, ST-F20; DW on XCiT-S12 |
| FP16 gradient scale | `scripts/grad_scale.sh` | FP16 with a gradient factor on ImageNet ResNet-50 and WRN-50-2 |

Run them in this order from the repository folder; later scripts reuse earlier runs, and a finished run is skipped when
a script is started again. Environment variables change the defaults:

```sh
ONLY=Addepalli N_EXAMPLES=200 bash scripts/main.sh          # quick check: one model, 200 images
LOW_PRECISIONS="fp16 bf16" bash scripts/main.sh             # GPUs without TF32 (before Ampere)
OUT=results DATA_DIR=/data/imagenet BATCH_SIZE=128 bash scripts/main.sh
```

`ONLY=TEXT` limits every script to the models whose RobustBench identifier contains `TEXT`, on each dataset the model
is evaluated on (for example `ONLY=Salman2020Do_R50`, or `ONLY=XCiT` for XCiT-S12 on CIFAR-10 and CIFAR-100); a script
whose models do not match does nothing.

Each run writes `result.json` (accuracies, settings, `attack_seconds`) and `per_example.npz` (the FP32 predictions of
every clean and adversarial image) under `OUT/<dataset>/<model>/<precision>-<approach>/`. Speedups compare the attack
times of runs on the same GPU. Robust accuracy can differ slightly with the batch size and the GPU, within the
seed-to-seed spread that `main.sh` measures.

## Repository layout

```
src/lowprec/   the package: precision wrappers, ST, DW, attack runner, comparison, FP16 gradient scale, CLI
scripts/       weight download and one script per group of the paper's tables
```

## Citation

If you use this code, please cite the preprint ([arXiv:2612.03977](https://arxiv.org/abs/2612.03977)):

```bibtex
@article{chen2026lowprecision,
  title   = {When Low Precision Weakens Adversarial Attacks: Analysis and Targeted Corrections},
  author  = {Chen, Erh-Chung and Lee, Che-Rung},
  journal = {arXiv preprint arXiv:2612.03977},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).

## Acknowledgements

The attacks are those of [AutoAttack](https://github.com/fra31/auto-attack); models and data loaders come from
[RobustBench](https://github.com/RobustBench/robustbench).
