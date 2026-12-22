"""Command line: ``lowprec attack | compare | scale-window | download``."""

import argparse
import json
import platform
import sys
from pathlib import Path

DEFAULT_BATCH = {'cifar10': 256, 'cifar100': 256, 'imagenet': 64}


def _model_options(parser, precision=True):
    parser.add_argument('--model', required=True, help='RobustBench model name, e.g. Addepalli2022Efficient_RN18')
    parser.add_argument('--dataset', required=True, choices=('cifar10', 'cifar100', 'imagenet'))
    parser.add_argument('--model-dir', default='models',
                        help='weights folder in RobustBench layout, <dir>/<dataset>/Linf/<model>.pt (default: models)')
    parser.add_argument('--weights', default=None,
                        help='a checkpoint file on disk (RobustBench release of --model); nothing is downloaded')
    parser.add_argument('--sha256', default=None, help='expected SHA-256 of the checkpoint, checked before loading')
    parser.add_argument('--no-download', action='store_true', help='fail instead of downloading a missing checkpoint')
    parser.add_argument('--data-dir', default='data', help='dataset folder; for ImageNet the folder holding val/ (default: data)')
    parser.add_argument('--n-examples', type=int, default=None, help='attack the first N test images (default: all)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='images per batch (default: {}); lower it when the GPU runs out of memory'.format(
                            ', '.join('{} {}'.format(k, v) for k, v in DEFAULT_BATCH.items())))
    parser.add_argument('--seed', type=int, default=0, help='random seed (default: 0)')
    if precision:
        parser.add_argument('--precision', default='fp32', choices=('fp32', 'tf32', 'fp16', 'bf16'),
                            help='format the attack runs in (default: fp32)')


def build_parser():
    parser = argparse.ArgumentParser(prog='lowprec', description='Low-precision adversarial attacks and their corrections.')
    commands = parser.add_subparsers(dest='command', required=True)

    attack = commands.add_parser('attack', help='attack a RobustBench model and save its per-image outcomes')
    _model_options(attack)
    attack.add_argument('--approach', default='native',
                        help='native, verify, st, st<K>, st-first<K>, each optionally with -dw (default: native)')
    attack.add_argument('--attacks', default='fast', choices=('fast', 'standard'),
                        help='fast: APGD-CE then targeted APGD; standard: the full AutoAttack suite (default: fast)')
    attack.add_argument('--grad-scale', type=float, default=1.0, help='fp16 only: factor on the gradient (default: 1)')
    attack.add_argument('--grad-check', action='store_true', help='count zero and non-finite input-gradient entries')
    attack.add_argument('--out', required=True, help='output folder for result.json and per_example.npz')

    compare = commands.add_parser('compare', help='missed and gained successes of runs against a reference run')
    compare.add_argument('runs', nargs='+', help='output folders (or per_example.npz files) of the runs')
    compare.add_argument('--reference', required=True, help='output folder of the reference run, usually the fp32 attack')
    compare.add_argument('--json', action='store_true', help='print JSON lines instead of a table')

    window = commands.add_parser('scale-window', help='the fp16 gradient-scale window of a model')
    _model_options(window, precision=False)
    window.add_argument('--out', default=None, help='output JSON file (default: print only)')

    download = commands.add_parser('download', help='download and load RobustBench models')
    download.add_argument('--dataset', required=True, choices=('cifar10', 'cifar100', 'imagenet'))
    download.add_argument('--models', nargs='+', required=True, help='RobustBench model names')
    download.add_argument('--model-dir', default='models')
    return parser


def _environment():
    import torch

    from . import __version__
    info = {'lowprec': __version__, 'torch': torch.__version__, 'python': platform.python_version()}
    if torch.cuda.is_available():
        info['gpu'] = torch.cuda.get_device_name(0)
    return info


def _load(args):
    from .data import load_dataset
    from .models import load_model

    model = load_model(args.model, args.dataset, args.model_dir, weights=args.weights, sha256=args.sha256,
                       download=not args.no_download)
    images, labels = load_dataset(args.dataset, args.n_examples, args.data_dir, model_name=args.model)
    return model, images, labels


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1) + '\n')


def cmd_attack(args):
    import numpy as np

    from .attack import EPS, run_attack
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, images, labels = _load(args)
    result, outcomes = run_attack(model, images, labels, EPS[args.dataset], precision=args.precision,
                                  approach=args.approach, batch_size=args.batch_size or DEFAULT_BATCH[args.dataset],
                                  seed=args.seed, attacks=args.attacks, grad_scale=args.grad_scale,
                                  grad_check=args.grad_check, verbose=True, log_path=str(out / 'autoattack.log'))
    result = {'model': args.model, 'dataset': args.dataset, **result, 'environment': _environment()}
    np.savez_compressed(out / 'per_example.npz', **outcomes)
    _write_json(out / 'result.json', result)
    print('{model} {dataset} {precision} {approach}: clean {clean_acc:.2%}, robust {robust_acc:.2%} '
          '({n_robust}/{n_examples}), attack {attack_seconds:.0f} s'.format(**result))
    return 0


def cmd_compare(args):
    from .compare import compare
    rows = [dict(run=run, **compare(run, args.reference)) for run in args.runs]
    if args.json:
        for row in rows:
            print(json.dumps(row))
        return 0
    print('| run | counted | missed | gained | net | sign-test p |')
    print('|---|---:|---:|---:|---:|---:|')
    for row in rows:
        print('| {run} | {counted} | {missed} | {gained} | {net:+d} | {p:.3g} |'.format(**row))
    return 0


def cmd_scale_window(args):
    import torch

    from .loss_scale import scale_window
    from .precision import true_fp32
    model, images, labels = _load(args)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    with true_fp32():
        window = scale_window(model.to(device), images, labels, device)
    window = {'model': args.model, 'dataset': args.dataset, **window}
    if args.out:
        _write_json(args.out, window)
    print('fp16_grad_scale {:g} (window {} to {}, defined {}, degenerate images {})'.format(
        window['fp16_grad_scale'], window['s_low'], window['s_high'], window['defined'], window['degenerate']))
    return 0


def cmd_download(args):
    from .models import file_sha256, load_model, weights_path
    for name in args.models:
        model = load_model(name, args.dataset, args.model_dir)
        path = weights_path(name, args.dataset, args.model_dir)
        digest = file_sha256(path) if path.is_file() else 'n/a'
        print('{} {}: {:,} parameters, {} (sha256 {})'.format(
            args.dataset, name, sum(p.numel() for p in model.parameters()), path, digest))
    return 0


COMMANDS = {'attack': cmd_attack, 'compare': cmd_compare, 'scale-window': cmd_scale_window,
            'download': cmd_download}


def main(argv=None):
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    return COMMANDS[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
