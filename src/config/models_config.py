from ultralytics import YOLO

model = YOLO('./best.pt')

TORCH_DEVICE = 'mps'

COMMON_DETECTION_CONFIG = dict(
  imgsz=1280,
  conf=0.1,
  verbose=False,
  device=TORCH_DEVICE
)
