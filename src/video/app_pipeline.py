import logging
import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from classifier.weather_recognition import WeatherRecognition
from classifier.weather_smoothing import WeatherSmoothing
from config.settings import WEATHER_CONDITIONS
from detector.sign_detector import SignDetector
from tracker.sign_tracker import SignTracker

logger = logging.getLogger(__name__)


@dataclass
class FrameResult:
    frame_id: int
    weather: str            # ĉ_t, recognised condition after smoothing
    weather_conf: float     # q_t, its smoothed confidence
    signs: list
    track_thresh: float = None                      # θ_t, None with the fixed thresholds of bytetrack.yaml
    required_hits: int = None                       # h_t, detections a new track needs before it is shown
    timings: dict = field(default_factory=dict)     # Seconds spent in each block, for the speed experiment


def condition_values(tracking, switch, key):
    """Values of tracking[key] per condition in the order of WEATHER_CONDITIONS, or None when tracking[switch] is off."""
    if not tracking[switch]:
        return None

    values = tracking[key]
    if set(values) != set(WEATHER_CONDITIONS):
        raise ValueError(f'tracking.{key} must name {list(WEATHER_CONDITIONS)}, got {list(values)}')

    return np.array([values[condition] for condition in WEATHER_CONDITIONS], dtype=float)


class AppPipeline:
    def __init__(self, settings):
        classifier = settings['classifier']
        voting = settings['voting']
        tracking = settings['tracking']

        self.classifier_interval = classifier['interval']
        self.classifier = WeatherRecognition(settings['paths']['classifier'], settings['device'].torch)
        self.smoothing = WeatherSmoothing(classifier['alpha'])
        self.detector = SignDetector(settings)
        self.tracker = SignTracker(settings['paths']['tracker'], voting['window'], voting['switch_frames'],
                                   tracking['min_hits'], tracking['max_predicted_frames'], voting['weight'])
        self.thresholds = condition_values(tracking, 'adaptive_thresholds', 'thresholds')
        self.condition_hits = condition_values(tracking, 'adaptive_min_hits', 'hits')
        self.min_hits = tracking['min_hits']
        if self.thresholds is not None:
            self.tracker.check_threshold(self.thresholds.min())
        self.names = self.detector.names
        self.labels = self.detector.labels
        self.labels_by_language = self.detector.labels_by_language

        self.weather = None
        self.weather_conf = None
        self.track_thresh = None
        self.required_hits = self.min_hits
        self.last_classified = None     # Frame the classifier last ran on; None after a reset, so the next frame runs it

    def _weather_block(self, frame, frame_idx):
        # Counted in frames of the video from the last run, not by frame_idx % interval: when the app skips frames to keep
        # up with the video, frame_idx jumps and a multiple of the interval may never come
        if self.last_classified is None or not 0 <= frame_idx - self.last_classified < self.classifier_interval:
            self.last_classified = frame_idx
            probabilities = self.classifier.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            previous = self.weather
            self.weather, self.weather_conf = self.smoothing.update(probabilities)
            if self.thresholds is not None:
                # Expected threshold under the smoothed probabilities: an unsure classifier pulls it to the mean
                self.track_thresh = float(self.smoothing.probabilities @ self.thresholds)
            if self.condition_hits is not None:
                # Expected detections to show a track, rounded: h_clear in clear weather, h_c of the bad weather in it
                self.required_hits = math.floor(float(self.smoothing.probabilities @ self.condition_hits) + 0.5)
            if self.weather != previous:
                logger.info('Weather: %s -> %s (confidence %.2f, track threshold %s)', previous, self.weather,
                            self.weather_conf, 'fixed' if self.track_thresh is None else f'{self.track_thresh:.2f}')

    def pipeline(self, frame, frame_idx):
        timings = {}

        start = time.perf_counter()
        self._weather_block(frame, frame_idx)
        timings['classifier'] = time.perf_counter() - start

        start = time.perf_counter()
        boxes = self.detector.detect(frame)
        timings['detector'] = time.perf_counter() - start

        start = time.perf_counter()
        signs = self.tracker.update(boxes, frame, self.required_hits, self.track_thresh)
        timings['tracking'] = time.perf_counter() - start

        return FrameResult(frame_idx, self.weather, self.weather_conf, signs, self.track_thresh, self.required_hits,
                           timings)

    def reset(self):
        self.tracker.reset()
        self.smoothing.reset()
        self.weather = None
        self.weather_conf = None
        self.track_thresh = None
        self.required_hits = self.min_hits
        self.last_classified = None
