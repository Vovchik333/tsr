from ultralytics import YOLO
import cv2
import numpy as np

model = YOLO('./best.pt')

def detect(image, conf_threshold: float = 0.6):
    results = model(image, imgsz=640, conf=conf_threshold, iou=0.5, verbose=False)
    
    detections = []
    
    for result in results:
        boxes = result.boxes.cpu().numpy()
        
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].astype(int)
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            detections.append({
                "box": [x1, y1, x2, y2],
                "conf": conf,
                "class_id": cls
            })

    return detections
