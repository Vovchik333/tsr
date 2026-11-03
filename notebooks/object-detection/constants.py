from pathlib import Path

SEED = 0

# ----------------------- models

MODEL_PATH = Path('../../models/best.pt')

# ----------------------- datasets

CLEAN_DIR = Path('./processed/DFG')
WEATHER_DIR = Path('./processed/DFG_weather')

CORRUPTIONS = ['fog', 'snow', 'rain']
SEVERITIES = [1, 2, 3, 4, 5]
TESTS = ['clean'] + [f'{c}_{s}' for c in CORRUPTIONS for s in SEVERITIES]
