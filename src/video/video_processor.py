import cv2
import time

from .constants import *
from .app_pipeline import pipeline

def video_proc(path):
  cap = cv2.VideoCapture(path)

  if not cap.isOpened():
    print(f'Camera {CAMERA_INDEX} not found')
    return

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
