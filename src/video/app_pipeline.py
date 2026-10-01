import cv2

from classifier.weather_recognition import wr
from preprocessing.frame_preprocessing import preprocess
from detector.sign_detector import detect

def pipeline(frame):
  weather, conf = wr.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
  print(weather, conf)

  processed_frame = frame
  if weather != 'normal':
    processed_frame = preprocess(weather, conf, frame)

  signs = detect(processed_frame)

  if conf < 60:
    return signs, 'normal', conf

  return signs, weather, conf
