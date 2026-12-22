"""Test sets through RobustBench's loaders: CIFAR-10 and CIFAR-100 (downloaded on first use) and RobustBench's fixed
5,000-image ImageNet evaluation subset, read from the user's ImageNet folder with the model's own preprocessing."""

DATASETS = ('cifar10', 'cifar100', 'imagenet')
IMAGENET_SUBSET = 5000


def load_dataset(dataset, n_examples=None, data_dir='data', model_name=None, threat_model='Linf'):
    """Images and labels of the first ``n_examples`` test images (None: the whole test set or ImageNet subset).

    For ImageNet, ``data_dir`` holds the validation images in RobustBench's layout (``data_dir/val/<wnid>/*.JPEG``) and
    ``model_name`` selects the RobustBench preprocessing of that model.
    """
    from robustbench import data as rb_data

    if dataset == 'imagenet':
        from robustbench.model_zoo.enums import BenchmarkDataset, ThreatModel

        transform = rb_data.get_preprocessing(BenchmarkDataset.imagenet, ThreatModel(threat_model), model_name, None)
        return rb_data.load_imagenet(n_examples=n_examples or IMAGENET_SUBSET, data_dir=str(data_dir),
                                     transforms_test=transform)
    if dataset == 'cifar10':
        return rb_data.load_cifar10(n_examples=n_examples, data_dir=str(data_dir))
    if dataset == 'cifar100':
        return rb_data.load_cifar100(n_examples=n_examples, data_dir=str(data_dir))
    raise ValueError('unknown dataset {!r} (accepted: {})'.format(dataset, ', '.join(DATASETS)))
