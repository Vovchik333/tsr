import cv2
import time
import numpy as np

from .constants import *
from ml.detector import detect
from weather_recognition.weather_recognition import wr

def weighted_vector(confidence, coefficient, N):
  sum = 0
  for i in range(N):
    sum += confidence * coefficient

  return sum

def weather_preprocessing(predictedClass, conf, frame):

  return frame
  
def pipeline(frame):
  weather, conf = wr.predict(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
  print(weather, conf)

  processed_frame = frame
  if weather != 'normal':
    processed_frame = weather_preprocessing(weather, conf, frame)

  signs = detect(processed_frame)

  if conf < 60:
    return signs, 'normal', conf

  return signs, weather, conf

def video_proc(path):
  cap = cv2.VideoCapture(path)

  if not cap.isOpened():
    print(f'Camera {CAMERA_INDEX} not found')
    return

  track_buffer = []

  while(True):
    ret, frame = cap.read()

    if not ret:
      continue

    signs, weather, conf = pipeline(frame)

    if len(signs) != 0:
      for sign in signs:
        x1, y1, x2, y2 = sign['box']
    
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, LINE_WIDTH)

    time.sleep(FPS)
    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(WAIT_MILLISECONDS) & AND_MASK == ESC_KEY:
      break

  cap.release()
  cv2.destroyAllWindows()
