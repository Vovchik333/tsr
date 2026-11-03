import shutil
from pathlib import Path

DRIVE_DIR = Path('/content/drive/MyDrive/tsr')
TRAINING_MODULE = DRIVE_DIR / 'training.py'
DRIVE_DATASETS = DRIVE_DIR / 'tsr_dataset'
DATASETS_DIR = Path('/content/datasets')

BASE_MODEL = 'yolo26n.pt'

TRAIN_ARGS = dict(
  epochs=100,
  batch=16,
  imgsz=1280,
  close_mosaic=10,
  fliplr=0.0,  # no flips and rotations: a mirrored arrow is another sign
  flipud=0.0,
  degrees=0.0,
  seed=0,
  deterministic=True,
  workers=8,
  project=str(DRIVE_DIR),
)

FEATURE_EXTRACTION = dict(freeze=11, optimizer='SGD', lr0=0.001)


def copy_dataset(name, source=None):
  dst = DATASETS_DIR / name
  src = DRIVE_DATASETS / (source or name)
  archive = src.parent / f'{src.name}.zip'
  if dst.exists():
    print(f'{dst} already exists')
  elif archive.exists():
    local = DATASETS_DIR / archive.name  # one sequential read from Drive, then unpacking on the local disk
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(archive, local)
    shutil.unpack_archive(local, dst)
    local.unlink()
    print(f'Unpacked {archive} to {dst}')
  else:
    shutil.copytree(src, dst)
    print(f'Copied {src} to {dst}')

  return dst


def run_weights(name, kind='best'):
  """Weights of the training run name on Drive: best or last."""
  return DRIVE_DIR / name / 'weights' / f'{kind}.pt'


def train(model, data, name, **args):
  """Train model (weights or a model name) on data with TRAIN_ARGS; args add settings or override single ones."""
  from ultralytics import YOLO  # installed by the first cell of the notebook

  return YOLO(str(model)).train(
    data=str(data), 
    name=name, 
    **{**TRAIN_ARGS, **args}
  )


def resume(name):
  """Continue the interrupted training run name from its last.pt."""
  from ultralytics import YOLO

  return YOLO(str(run_weights(name, 'last'))).train(resume=True)
