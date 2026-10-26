import logging

import numpy as np
from ultralytics import YOLO

from config.settings import BASE_DETECTOR, WEATHER_CONDITIONS

logger = logging.getLogger(__name__)


class AdaptiveDetector:
    """YOLO26 detectors, one per weather condition, with the base detector as the fallback.

    The base detector (trained on clean images) also serves clear weather. Every expert is fine-tuned from it on images
    with the weather of its condition (weather_experts.ipynb). All detectors are loaded and fused at start-up, so
    switching only chooses which one runs.
    """

    def __init__(self, settings):
        paths = settings['paths']
        detector = settings['detector']

        self.tau = settings['classifier']['tau']
        self.predict_args = dict(
            imgsz=detector['imgsz'],
            conf=detector['conf'],
            end2end=detector['end2end'],
            agnostic_nms=True,  # Used only without end2end: one box per sign, not one per class
            device=settings['device'].ultralytics,
            verbose=False,
        )

        self.detectors = {BASE_DETECTOR: self._load(paths['detector'])}
        self.names = self.detectors[BASE_DETECTOR].names

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        for condition in WEATHER_CONDITIONS:
            path = paths['experts'].get(condition)
            if path is None:
                continue
            if not path.is_file():
                logger.warning('No detector for %s (%s), the base detector is used instead', condition, path)
                continue
            expert = self._load(path)
            if expert.names != self.names:
                logger.error('Detector for %s has other classes than the base detector, the base detector is used instead',
                             condition)
                continue
            self.detectors[condition] = expert

        logger.info('Detectors ready: %s (imgsz %d, end2end %s)',
                    ', '.join(self.detectors), detector['imgsz'], detector['end2end'])

        self.selected = None

    def _load(self, path):
        model = YOLO(str(path))
        # Fuses the model and sets up the predictor now, so the first switch to it does not stall the video
        model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **self.predict_args)
        return model

    def select(self, weather, confidence):
        """The detector of the recognised condition if the classifier is confident enough and it exists, else base."""
        selected = weather if confidence >= self.tau and weather in self.detectors else BASE_DETECTOR

        if selected != self.selected:
            logger.info('Detector: %s -> %s (weather %s, confidence %.2f)', self.selected, selected, weather, confidence)
            self.selected = selected

        return selected

    def detect(self, frame):
        """Detections of the detector chosen by the last select call, as Ultralytics boxes on the CPU."""
        result = self.detectors[self.selected or BASE_DETECTOR].predict(frame, **self.predict_args)[0]
        return result.boxes.cpu().numpy()

    def reset(self):
        self.selected = None
