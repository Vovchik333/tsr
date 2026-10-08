from ultralytics import YOLO

model = YOLO('./best.pt')

TORCH_DEVICE = 'mps'

COMMON_DETECTION_CONFIG = dict(
  imgsz=1280,
  conf=0.4,
  iou=0.5,
  verbose=False,
  device=TORCH_DEVICE
)
