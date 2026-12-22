"""Pre-trained robust models from the RobustBench model zoo, downloaded or loaded from disk.

Weights are RobustBench's released checkpoint files. They are found, in this order:

1. ``weights``: one checkpoint file anywhere on disk; it is loaded as the model ``name`` and nothing is downloaded;
2. ``model_dir/<dataset>/<threat_model>/<name>.pt`` (RobustBench's layout): loaded when it exists;
3. otherwise RobustBench downloads the file into that path, unless ``download`` is False.

``sha256``, when given, is checked against the file before it is loaded.
"""

import hashlib
import os
import tempfile
from pathlib import Path


def weights_path(name, dataset, model_dir='models', threat_model='Linf'):
    """Where RobustBench keeps the checkpoint of ``name``: ``model_dir/<dataset>/<threat_model>/<name>.pt``."""
    return Path(model_dir) / dataset / threat_model / '{}.pt'.format(name)


def file_sha256(path):
    """The SHA-256 digest of a file, as a hexadecimal string."""
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def check_sha256(path, sha256):
    """Raise ValueError when the file's digest differs from ``sha256`` (a hexadecimal string)."""
    actual = file_sha256(path)
    if actual != sha256.lower():
        raise ValueError('{}: SHA-256 {} differs from the expected {}'.format(path, actual, sha256))


NUM_CLASSES = {'cifar10': 10, 'cifar100': 100, 'imagenet': 1000}


def _timm_name(name, dataset, threat_model):
    """The timm name of a RobustBench entry that RobustBench serves through timm (XCiT, for example), else None."""
    import robustbench.utils  # noqa: F401  (registers RobustBench's timm entries)
    import timm

    timm_name = '{}_{}_{}'.format(name.lower().replace('-', '_'), dataset, threat_model.lower())
    return timm_name if timm.is_model(timm_name) else None


def _load_timm(timm_name, dataset, path):
    """A timm-served RobustBench model with its released weights read from ``path`` (no download)."""
    import timm

    return timm.create_model(timm_name, num_classes=NUM_CLASSES[dataset], pretrained=True,
                             pretrained_cfg_overlay={'file': str(path)})


def _download_timm(timm_name, path):
    """Download the released weights of a timm-served entry into ``path`` (RobustBench's layout)."""
    import timm
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.hub.download_url_to_file(timm.models.get_pretrained_cfg(timm_name).url, str(path))


def load_model(name, dataset, model_dir='models', threat_model='Linf', weights=None, sha256=None, download=True):
    """The RobustBench model ``name`` for ``dataset`` (cifar10, cifar100 or imagenet) in eval mode, on the CPU."""
    from robustbench.utils import load_model as robustbench_load_model

    timm_name = _timm_name(name, dataset, threat_model)
    if weights is not None:
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError('weights file not found: {}'.format(weights))
        if sha256:
            check_sha256(weights, sha256)
        if timm_name:
            return _load_timm(timm_name, dataset, weights).eval()
        # RobustBench reads a checkpoint only from its own layout: link the file into a temporary folder of that layout.
        with tempfile.TemporaryDirectory() as folder:
            link = weights_path(name, dataset, folder, threat_model)
            link.parent.mkdir(parents=True)
            os.symlink(weights, link)
            return robustbench_load_model(model_name=name, model_dir=folder, dataset=dataset,
                                          threat_model=threat_model).eval()

    path = weights_path(name, dataset, model_dir, threat_model)
    existed = path.is_file()
    if not existed and not download:
        raise FileNotFoundError('{} is missing and downloads are off'.format(path))
    if timm_name and not existed:
        _download_timm(timm_name, path)
    if sha256 and path.is_file():
        check_sha256(path, sha256)
    if timm_name:
        return _load_timm(timm_name, dataset, path).eval()
    model = robustbench_load_model(model_name=name, model_dir=str(model_dir), dataset=dataset,
                                   threat_model=threat_model).eval()
    if sha256 and not existed:  # downloaded just now by RobustBench
        if not path.is_file():
            raise FileNotFoundError('{} was not written, so its SHA-256 cannot be checked'.format(path))
        check_sha256(path, sha256)
    return model
