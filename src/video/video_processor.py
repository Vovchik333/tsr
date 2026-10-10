import cv2
import time

from .constants import *
from .drawing import draw_signs
from .app_pipeline import appPipeline

def video_proc(path):
  cap = cv2.VideoCapture(path)

  if not cap.isOpened():
    print(f'Camera {CAMERA_INDEX} not found')
    return

  frame_idx = 0

  while(True):
    ret, frame = cap.read()

    if not ret:
      continue

    signs, weather, conf, time_of_day = appPipeline.pipeline(frame, frame_idx)
    frame_idx += 1

    draw_signs(frame, signs)

    time.sleep(FPS)
    cv2.imshow(WINDOW_NAME, frame)

    if cv2.waitKey(WAIT_MILLISECONDS) & AND_MASK == ESC_KEY:
      break

  cap.release()
  cv2.destroyAllWindows()
