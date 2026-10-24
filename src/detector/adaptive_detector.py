import logging

import numpy as np
from ultralytics import YOLO

from config.settings import BASE_BN_SET, WEATHER_CONDITIONS
from detector.bn_stats import apply_bn_stats, load_bn_stats

logger = logging.getLogger(__name__)


class AdaptiveDetector:
    """YOLO26 detector with one pre-fused copy per BN-statistics set.

    Ultralytics fuses every BatchNorm into the preceding convolution, after which the statistics can no longer
    be swapped. So each set is applied to its own copy of the detector before fusing, and switching the set
    only chooses which copy runs.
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

        self.copies = {BASE_BN_SET: self._build_copy(paths['detector'], None)}
        self.names = self.copies[BASE_BN_SET].names

        if len(self.names) != detector['num_classes']:
            raise ValueError(f'Detector has {len(self.names)} classes, config expects {detector["num_classes"]}')

        for condition in WEATHER_CONDITIONS:
            stats_path = paths['bn_stats'].get(condition)
            if stats_path is None or not stats_path.is_file():
                logger.warning('No BN-statistics set for %s (%s), the base set is used instead', condition, stats_path)
                continue
            try:
                self.copies[condition] = self._build_copy(paths['detector'], load_bn_stats(stats_path))
            except (ValueError, KeyError, RuntimeError) as error:
                logger.error('BN-statistics set for %s is invalid, the base set is used instead: %s', condition, error)

        logger.info('Detector copies ready: %s (imgsz %d, end2end %s)',
                    ', '.join(self.copies), detector['imgsz'], detector['end2end'])

        self.bn_set = None

    def _build_copy(self, detector_path, stats):
        copy = YOLO(str(detector_path))
        if stats is not None:
            apply_bn_stats(copy.model, stats)
        copy.model.fuse(verbose=False)
        # Sets up the predictor now, so the first switch to this copy does not stall the video
        copy.predict(np.zeros((64, 64, 3), dtype=np.uint8), **self.predict_args)
        return copy

    def select_bn_set(self, weather, confidence):
        """The set of the recognised condition if the classifier is confident enough and the set exists, else base."""
        selected = weather if confidence >= self.tau and weather in self.copies else BASE_BN_SET

        if selected != self.bn_set:
            logger.info('BN-statistics set: %s -> %s (weather %s, confidence %.2f)',
                        self.bn_set, selected, weather, confidence)
            self.bn_set = selected

        return selected

    def detect(self, frame):
        """Detections of the copy chosen by the last select_bn_set call, as Ultralytics boxes on the CPU."""
        result = self.copies[self.bn_set or BASE_BN_SET].predict(frame, **self.predict_args)[0]
        return result.boxes.cpu().numpy()

    def reset(self):
        self.bn_set = None
