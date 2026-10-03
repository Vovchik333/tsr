import cv2

from classifier.weather_recognition import wr
from preprocessing.frame_preprocessing import preprocess
from tracker.sign_tracker import sign_tracker

def pipeline(frame):
  weather, conf = wr.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

  processed_frame = frame
  if weather != 'normal':
    processed_frame = preprocess(weather, conf, frame)

  signs = sign_tracker.update(processed_frame)

  if conf < 0.6:
    return signs, 'normal', conf

  return signs, weather, conf
