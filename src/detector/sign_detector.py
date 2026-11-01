import logging

import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class SignDetector:
    """YOLO26 detector fine-tuned from best.pt on clean images and images with rain, fog and snow (weather_experts.ipynb).

    One detector serves every weather: per-weather experts did not transfer to weather of another generator and lost to it
    on the test sets (expert_evaluation.ipynb).
    """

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

        self.model = YOLO(str(settings['paths']['detector']))
        self.names = self.model.names

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        # Fuses the model and sets up the predictor now, so the first frame does not stall the video
        self.model.predict(np.zeros((64, 64, 3), dtype=np.uint8), **self.predict_args)

        logger.info('Detector ready: %s (imgsz %d, end2end %s)',
                    settings['paths']['detector'].name, detector['imgsz'], detector['end2end'])

    def detect(self, frame):
        """Detections of the frame as Ultralytics boxes on the CPU."""
        result = self.model.predict(frame, **self.predict_args)[0]
        return result.boxes.cpu().numpy()
