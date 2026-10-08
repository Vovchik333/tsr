from config.models_config import model, COMMON_DETECTION_CONFIG 

def detect(frame):
    results = model(frame, **COMMON_DETECTION_CONFIG)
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
