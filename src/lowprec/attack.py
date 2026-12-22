"""Run an L-infinity AutoAttack evaluation of a model in a chosen precision and approach.

The attack is upstream AutoAttack with its standard settings. ``attacks='fast'`` runs APGD-CE (one restart) and then
targeted APGD (nine target classes, one restart), 100 updates each; ``'standard'`` runs the full standard suite. The
reported accuracies always come from true FP32 on the unwrapped model, whatever precision the attack used.
"""

import time

import torch

from .approaches import parse_approach
from .depthwise import restore_depthwise
from .precision import AUTOCAST_DTYPES, fp32_logits, true_fp32, wrap_precision

EPS = {'cifar10': 8 / 255, 'cifar100': 8 / 255, 'imagenet': 4 / 255}
FAST_ATTACKS = ('apgd-ce', 'apgd-t')


def build_adversary(attack_model, eps, seed=0, attacks='fast', device=None, verbose=False, log_path=None):
    """Upstream AutoAttack (L-infinity, standard settings) with the attack list ``'fast'``, ``'standard'`` or a list."""
    from autoattack import AutoAttack

    adversary = AutoAttack(attack_model, norm='Linf', eps=eps, version='standard', seed=seed, device=device,
                           verbose=verbose, log_path=log_path)
    if attacks == 'fast':
        adversary.attacks_to_run = list(FAST_ATTACKS)
    elif attacks != 'standard':
        adversary.attacks_to_run = list(attacks)
    return adversary


@torch.no_grad()
def predict(model, images, batch_size, device):
    """Predicted classes of ``images``, in batches, on the CPU."""
    predictions = []
    for start in range(0, len(images), batch_size):
        predictions.append(model(images[start:start + batch_size].to(device)).argmax(1).cpu())
    return torch.cat(predictions)


def run_attack(model, images, labels, eps, precision='fp32', approach='native', batch_size=256, seed=0,
               attacks='fast', grad_scale=1.0, grad_check=False, device=None, verbose=False, log_path=None):
    """Attack ``model`` (an FP32 nn.Module in eval mode) on ``images``/``labels``.

    Returns ``(result, outcomes)``: ``result`` holds accuracies, counts, settings and the attack time; ``outcomes`` the
    per-image arrays ``y``, ``pred_clean_fp32``, ``pred_adv_fp32`` (true-FP32 predictions of the clean and the
    adversarial image) and ``robust_attack`` (the attack's own verdict), which ``lowprec.compare`` pairs between runs.
    """
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    if precision == 'tf32' and (device.type != 'cuda' or torch.cuda.get_device_capability(device)[0] < 8):
        raise RuntimeError('TF32 requires a CUDA GPU with compute capability 8.0 or newer')
    spec = parse_approach(approach) if isinstance(approach, str) else approach
    model = model.to(device).eval()
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    changed = spec.prepare(model)
    try:
        low = wrap_precision(model, precision, grad_scale)
        if grad_check:
            if precision not in AUTOCAST_DTYPES:
                raise ValueError('grad_check counts the gradients of an fp16 or bf16 attack')
            low.grad_counts = {'zero': torch.zeros((), dtype=torch.long, device=device),
                               'nonfinite': torch.zeros((), dtype=torch.long, device=device), 'total': 0}
        attack_model = spec.wrap(low, model)
        adversary = build_adversary(attack_model, eps, seed, attacks, device, verbose, log_path)
        spec.attach(adversary, attack_model)
        if spec.verify:
            adversary.get_logits = fp32_logits(model)

        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        x_adv, y_adv = adversary.run_standard_evaluation(images, labels, bs=batch_size, return_labels=True)
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        attack_seconds = time.perf_counter() - start
        counts = low.grad_counts if grad_check else None
        if grad_check:
            low.grad_counts = None

        with true_fp32():
            clean_pred = predict(model, images, batch_size, device)
            adv_pred = predict(model, x_adv, batch_size, device)
    finally:
        (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
         torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = flags
        if changed:
            restore_depthwise(model)

    y = labels.cpu()
    robust_attack = y_adv.cpu() == y
    result = {
        'precision': precision, 'approach': spec.name, 'attacks': attacks if isinstance(attacks, str) else list(attacks),
        'eps': eps, 'seed': seed, 'grad_scale': grad_scale, 'depthwise_layers': changed,
        'n_examples': len(y),
        'clean_acc': (clean_pred == y).float().mean().item(),
        'robust_acc': (adv_pred == y).float().mean().item(),
        'n_clean': int((clean_pred == y).sum()), 'n_robust': int((adv_pred == y).sum()),
        'robust_acc_attack': robust_attack.float().mean().item(),
        'false_successes': int((~robust_attack & (adv_pred == y)).sum()),
        'max_perturbation': (x_adv.cpu() - images.cpu()).flatten(1).abs().amax(1).max().item(),
        'attack_seconds': attack_seconds,
    }
    if counts is not None:
        result['grad_nonfinite'] = int(counts['nonfinite'])
        result['grad_zero_frac_attack'] = int(counts['zero']) / max(counts['total'], 1)
    outcomes = {'y': y.numpy(), 'pred_clean_fp32': clean_pred.numpy(), 'pred_adv_fp32': adv_pred.numpy(),
                'robust_attack': robust_attack.numpy()}
    return result, outcomes
