import torch
import torch.nn as nn

RUNNING_MEAN = 'running_mean'
RUNNING_VAR = 'running_var'


def bn_layers(model):
    return {name: module for name, module in model.named_modules() if isinstance(module, nn.BatchNorm2d)}


def load_bn_stats(path):
    """Read a BN-statistics set as {bn_layer_name: (running_mean, running_var)}.

    Accepts the format of bn_stats.ipynb {bn_layer_name: {running_mean, running_var}} (other top-level values, such as
    'base_sha256' and 'head', are skipped) and a flat state dict of the BN layers ({'<layer>.running_mean': tensor, ...}).
    """
    data = torch.load(path, map_location='cpu', weights_only=True)
    stats = {}

    for key, value in data.items():
        if isinstance(value, dict):
            stats[key] = (value[RUNNING_MEAN], value[RUNNING_VAR])

    for key in data:
        if key.endswith('.' + RUNNING_MEAN):
            layer = key[:-len(RUNNING_MEAN) - 1]
            stats[layer] = (data[key], data[f'{layer}.{RUNNING_VAR}'])

    if not stats:
        raise ValueError(f'No BN statistics found in {path}')

    return stats


def check_bn_stats(stats, layers):
    """Raise if the set names a layer the detector does not have or its shapes differ.

    Layers absent from the set keep their original statistics (the head that does not run gets no data).
    """
    for name, (mean, var) in stats.items():
        if name not in layers:
            raise ValueError(f'BN layer {name} is not in the detector')
        expected = layers[name].running_mean.shape
        if mean.shape != expected or var.shape != expected:
            raise ValueError(f'BN layer {name}: shape {tuple(mean.shape)}, detector has {tuple(expected)}')


def apply_bn_stats(model, stats):
    layers = bn_layers(model)
    check_bn_stats(stats, layers)

    with torch.no_grad():
        for name, (mean, var) in stats.items():
            layers[name].running_mean.copy_(mean)
            layers[name].running_var.copy_(var)
