import time
from dataclasses import dataclass, field

import cv2

from classifier.weather_recognition import WeatherRecognition
from classifier.weather_smoothing import WeatherSmoothing
from detector.adaptive_detector import AdaptiveDetector
from tracker.sign_tracker import SignTracker


@dataclass
class FrameResult:
    frame_id: int
    weather: str            # ĉ_t, recognised condition after smoothing
    weather_conf: float     # q_t, its smoothed confidence
    detector: str           # Detector that ran on the frame: base or the expert of a weather condition
    signs: list
    timings: dict = field(default_factory=dict)     # Seconds spent in each block, for the speed experiment


class AppPipeline:
    """Weather classifier → smoothing → detector selection → detector → ByteTrack → weighted voting."""

    def __init__(self, settings):
        classifier = settings['classifier']
        voting = settings['voting']
        tracking = settings['tracking']

        self.classifier_interval = classifier['interval']
        self.classifier = WeatherRecognition(settings['paths']['classifier'], settings['device'].torch,
                                             classifier['class_map'])
        self.smoothing = WeatherSmoothing(classifier['alpha'])
        self.detector = AdaptiveDetector(settings)
        self.tracker = SignTracker(settings['paths']['tracker'], voting['window'], voting['switch_frames'],
                                   tracking['min_hits'], tracking['max_predicted_frames'])
        self.names = self.detector.names

        self.weather = None
        self.weather_conf = None
        self.fresh = True   # Nothing processed since the last reset, so the next frame runs the classifier

    def _weather_block(self, frame, frame_idx):
        if self.fresh or frame_idx % self.classifier_interval == 0:
            probabilities = self.classifier.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            self.weather, self.weather_conf = self.smoothing.update(probabilities)

    def pipeline(self, frame, frame_idx):
        timings = {}

        start = time.perf_counter()
        self._weather_block(frame, frame_idx)
        timings['classifier'] = time.perf_counter() - start

        detector = self.detector.select(self.weather, self.weather_conf)

        start = time.perf_counter()
        boxes = self.detector.detect(frame)
        timings['detector'] = time.perf_counter() - start

        start = time.perf_counter()
        signs = self.tracker.update(boxes, frame, self.weather_conf)
        timings['tracking'] = time.perf_counter() - start

        self.fresh = False

        return FrameResult(frame_idx, self.weather, self.weather_conf, detector, signs, timings)

    def reset(self):
        """The next frame does not follow the previous one: drop tracks, votes and the weather history."""
        self.tracker.reset()
        self.smoothing.reset()
        self.detector.reset()
        self.weather = None
        self.weather_conf = None
        self.fresh = True
