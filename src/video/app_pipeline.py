import cv2

from classifier.weather_recognition import wr
from classifier.time_recognition import tr
from preprocessing.frame_preprocessing import preprocess
from tracker.sign_tracker import sign_tracker

WEATHER_CHECK_INTERVAL = 240
DETECTION_INTERVAL = 1      # Detection runs on every Nth frame, the frames in between reuse its signs

class AppPipeline:
  def __init__(self):
    self.weather = None
    self.weather_conf = None
    self.signs = []
    self.fresh = True   # Nothing processed since the last reset, so the next frame runs every block

  def _weather_check_block(self, frame, frame_idx):
    if self.fresh or frame_idx % WEATHER_CHECK_INTERVAL == 0:
      self.weather, self.weather_conf = wr.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

  def _detection_block(self, frame, frame_idx):
    if not self.fresh and frame_idx % DETECTION_INTERVAL != 0:
      return

    self.signs = sign_tracker.update(frame)

  def pipeline(self, frame, frame_idx):
    self._weather_check_block(frame, frame_idx)
    time_of_day, _ = tr.predict(frame)

    processed_frame = frame
    if self.weather != 'normal':
      processed_frame = preprocess(self.weather, self.weather_conf, frame)

    self._detection_block(processed_frame, frame_idx)
    self.fresh = False

    return self.signs, self.weather, self.weather_conf, time_of_day

  def reset(self):
    self.weather = None
    self.weather_conf = None
    self.signs = []
    self.fresh = True

appPipeline = AppPipeline()
