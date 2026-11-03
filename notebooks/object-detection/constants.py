from pathlib import Path

SEED = 0

# ----------------------- paths
# Anchored to this file, not to the working directory: notebooks in subfolders
# (bn_investigation/, ...) get the same paths after sys.path.insert(0, '..').

ROOT = Path(__file__).resolve().parent  # notebooks/object-detection
REPO = ROOT.parent.parent  # tsr/ (.parent, not .parents[1]: on Colab ROOT is /content)
SRC_DIR = REPO / 'src'
RAW_DIR = ROOT / 'raw'
PROCESSED_DIR = ROOT / 'processed'
RUNS_DIR = ROOT / 'runs'

# ----------------------- models

MODEL_PATH = REPO / 'models' / 'best.pt'

# ----------------------- datasets

CLEAN_DIR = PROCESSED_DIR / 'DFG'
WEATHER_DIR = PROCESSED_DIR / 'DFG_weather'
DFG_ANNOTATIONS = RAW_DIR / 'DFG' / 'DFG-tsd-annot-json' / 'train.json'  # real train images only, without DFG-aug
ARCHIVE_DIR = ROOT / 'archives'  # zip_dataset archives, to upload to MyDrive/tsr/tsr_dataset

CORRUPTIONS = ['fog', 'snow', 'rain']
SEVERITIES = [1, 2, 3, 4, 5]
TESTS = ['clean'] + [f'{c}_{s}' for c in CORRUPTIONS for s in SEVERITIES]
