import logging

import numpy as np
import yaml
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def sign_labels(names, path):
    readable = {}
    if path.is_file():
        with open(path, encoding='utf-8') as file:
            readable = yaml.safe_load(file) or {}
    else:
        logger.warning('Sign names %s not found, the codes are shown', path)

    missing = [code for code in names.values() if code not in readable]
    if readable and missing:
        logger.warning('No readable name for %d classes: %s', len(missing), ', '.join(missing))

    return {class_id: readable.get(code, code) for class_id, code in names.items()}


class SignDetector:
    def __init__(self, settings):
        detector = settings['detector']

        self.predict_args = dict(
            imgsz=detector['imgsz'],
            conf=detector['conf'],
            end2end=False,
            agnostic_nms=True,
            device=settings['device'].ultralytics,
            verbose=False,
        )

        self.model = YOLO(str(settings['paths']['detector']))
        self.names = self.model.names     # DFG codes, written to the output files
        self.labels_by_language = {language: sign_labels(self.names, path)
                                   for language, path in settings['paths']['sign_names'].items()}
        self.labels = self.labels_by_language.get('en', self.names)

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        self.model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **self.predict_args)

        logger.info('Detector ready: %s (imgsz %d)', settings['paths']['detector'].name, detector['imgsz'])

    def detect(self, frame):
        return self.model.predict(frame, **self.predict_args)[0].boxes.cpu().numpy()
