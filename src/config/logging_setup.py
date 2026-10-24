import logging
from pathlib import Path

LOG_FORMAT = '%(asctime)s %(levelname)-7s %(name)s: %(message)s'


def setup_logging(log_dir, level=logging.INFO):
    """Log to the console and to logs/tsr.log."""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=level,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(), logging.FileHandler(log_dir / 'tsr.log', encoding='utf-8')],
    )
