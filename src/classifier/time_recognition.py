import cv2
from classifier.constants import *

class TimeRecognition:
  def __init__(self):
    self.brightness = None

  def reset(self):
    self.brightness = None

  def predict(self, frame):
    current = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()

    # Averaged over frames, so headlights or a short shadow do not flip the result
    if self.brightness is None:
      self.brightness = current
    else:
      self.brightness += BRIGHTNESS_SMOOTHING * (current - self.brightness)

    if self.brightness < NIGHT_BRIGHTNESS_THRESHOLD:
      return 'night', self.brightness

    return 'day', self.brightness

tr = TimeRecognition()
