import logging
from dataclasses import dataclass
from pathlib import Path

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).parent / 'config.yaml'

WEATHER_CONDITIONS = ('clear', 'rain', 'fog', 'snow')
BASE_DETECTOR = 'base'

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Device:
    torch: str          # Name for torch.device
    ultralytics: str    # Name the Ultralytics predictor expects


def select_device(preference='auto'):
    """Pick the device for both models: cuda, then mps, then cpu, unless one is set in the config."""
    if preference == 'auto':
        if torch.cuda.is_available():
            preference = 'cuda'
        elif torch.backends.mps.is_available():
            preference = 'mps'
        else:
            preference = 'cpu'

    if preference == 'cuda':
        return Device('cuda:0', '0')
    if preference in ('mps', 'cpu'):
        return Device(preference, preference)

    raise ValueError(f'Unknown device: {preference}')


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_settings(path=DEFAULT_CONFIG):
    with open(path, encoding='utf-8') as file:
        settings = yaml.safe_load(file)

    paths = settings['paths']
    for key in ('detector', 'classifier', 'tracker', 'output_dir', 'log_dir'):
        paths[key] = _resolve(paths[key])
    paths['experts'] = {condition: _resolve(p) for condition, p in (paths.get('experts') or {}).items()}

    unknown = set(paths['experts']) - set(WEATHER_CONDITIONS)
    if unknown:
        raise ValueError(f'Detectors for unknown conditions: {sorted(unknown)}')

    settings['device'] = select_device(settings.get('device', 'auto'))

    return settings


def check_model_files(settings):
    """Return the missing files the app cannot start without. Missing weather detectors only fall back to the base one."""
    paths = settings['paths']
    return [str(paths[key]) for key in ('detector', 'classifier', 'tracker') if not paths[key].is_file()]
