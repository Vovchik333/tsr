import cv2
import numpy as np
import time
from PyQt5.QtCore import QThread, pyqtSignal

from video.video_processor import pipeline
from video.constants import COLOR, LINE_WIDTH
from detector.sign_detector import model

class VideoWorker(QThread):
    change_pixmap_signal = pyqtSignal(np.ndarray)
    weather_signal = pyqtSignal(str, float)
    detection_signal = pyqtSignal(list)
    progress_signal = pyqtSignal(int, int)
    fps_signal = pyqtSignal(float)
    finished_signal = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._run_flag = True
        self.video_path = None
        self.is_paused = False
        self._seek_target = None

    def load_video(self, path):
        self.video_path = path

    def set_position(self, frame_idx):
        self._seek_target = frame_idx

    def run(self):
        if not self.video_path:
            return
        
        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        target_delay = 1.0 / video_fps if video_fps > 0 else 0.033
        
        prev_time = time.time()
        
        while self._run_flag:
            loop_start = time.time()
            
            seeked_while_paused = False
            if self._seek_target is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, self._seek_target)
                self._seek_target = None
                if self.is_paused:
                    seeked_while_paused = True
            
            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.progress_signal.emit(current_frame, total_frames)

            if self.is_paused and not seeked_while_paused:
                time.sleep(0.1)
                prev_time = time.time()
                continue

            ret, frame = cap.read()
            if not ret:
                if seeked_while_paused:
                    continue
                break

            # Process frame using the existing pipeline
            signs, weather, conf = pipeline(frame)

            detected_list = []
            
            # Draw bounding boxes and labels
            if signs is not None and len(signs) != 0:
                for sign in signs:
                    x1, y1, x2, y2 = sign['box']
                    sign_conf = sign.get('conf', 0.0)
                    cls_id = sign.get('class_id', 0)
                    
                    # Get class name and create label string
                    cls_name = model.names[cls_id] if hasattr(model, 'names') and cls_id in model.names else str(cls_id)
                    label = f"{cls_name}: {sign_conf * 100:.1f}%"
                    detected_list.append(label)
                    
                    # Draw rectangle and text
                    cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR, LINE_WIDTH)
                    cv2.putText(frame, label, (x1, max(y1 - 10, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR, 2)

            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            self.change_pixmap_signal.emit(frame)
            self.weather_signal.emit(str(weather), float(conf))
            self.detection_signal.emit(detected_list)
            self.fps_signal.emit(fps)
            
            # Dynamic sleep to match the video's native framerate
            processing_time = time.time() - loop_start
            sleep_time = max(0.0, target_delay - processing_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

        cap.release()
        self.finished_signal.emit()

    def stop(self):
        self._run_flag = False
        self.wait()

    def toggle_pause(self):
        self.is_paused = not self.is_paused
        return self.is_paused
