import cv2

from classifier.weather_recognition import wr
from classifier.time_recognition import tr
from preprocessing.frame_preprocessing import preprocess
from tracker.sign_tracker import sign_tracker

WEATHER_CHECK_INTERVAL = 240

class AppPipeline:
  def __init__(self):
    self.weather = None
    self.weather_conf = None
    self.frame_count = 0    

  def weather_check_block(self, frame):
    if self.frame_count % WEATHER_CHECK_INTERVAL == 1:
      self.weather, self.weather_conf = wr.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

  def pipeline(self, frame):
    self.frame_count += 1

    self.weather_check_block(frame)
    time_of_day, _ = tr.predict(frame)

    processed_frame = frame
    if self.weather != 'normal':
      processed_frame = preprocess(self.weather, self.weather_conf, frame)

    signs = sign_tracker.update(processed_frame)

    if self.weather_conf < 0.6:
      return signs, 'normal', self.weather_conf, time_of_day

    return signs, self.weather, self.weather_conf, time_of_day

  def reset(self):
    self.weather = None
    self.weather_conf = None
    self.frame_count = 0   

appPipeline = AppPipeline()
