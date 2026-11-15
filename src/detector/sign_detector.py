import logging

import numpy as np
import yaml
from torchvision.ops import nms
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
            end2end=detector['end2end'],
            agnostic_nms=True,  # Used only without end2end: one box per sign, not one per class
            device=settings['device'].ultralytics,
            verbose=False,
        )

        self.duplicate_iou = detector['duplicate_iou']
        self.model = YOLO(str(settings['paths']['detector']))
        self.names = self.model.names     # DFG codes, written to the output files
        # Readable names per UI language; the English ones are also drawn on the frame (OpenCV has no Cyrillic)
        self.labels_by_language = {language: sign_labels(self.names, path)
                                   for language, path in settings['paths']['sign_names'].items()}
        self.labels = self.labels_by_language.get('en', self.names)

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        # Fuses the model and sets up the predictor now, so the first frame does not stall the video
        self.model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **self.predict_args)

        logger.info('Detector ready: %s (imgsz %d, end2end %s)',
                    settings['paths']['detector'].name, detector['imgsz'], detector['end2end'])

    def detect(self, frame):
        boxes = self.model.predict(frame, **self.predict_args)[0].boxes.cpu()
        keep = nms(boxes.xyxy, boxes.conf, self.duplicate_iou)
        return boxes[keep].numpy()
