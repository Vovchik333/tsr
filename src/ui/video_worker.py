import logging
import os
import cv2
import numpy as np
import time
from threading import Lock
from PyQt5.QtCore import QThread, pyqtSignal

from video.drawing import draw_signs
from video.result_writer import ResultWriter

logger = logging.getLogger(__name__)

class VideoWorker(QThread):
    # Every signal carries the run id first, so the UI can drop signals from a stopped run
    change_pixmap_signal = pyqtSignal(int, np.ndarray)
    conditions_signal = pyqtSignal(int, str, float)   # Weather, classifier confidence
    detection_signal = pyqtSignal(int, list)
    progress_signal = pyqtSignal(int, int, int, float)
    seek_signal = pyqtSignal(int, int)
    fps_signal = pyqtSignal(int, float)
    ended_signal = pyqtSignal(int)
    error_signal = pyqtSignal(int, str)               # Name of the video that could not be opened

    def __init__(self, pipeline, settings):
        super().__init__()
        self.pipeline = pipeline
        self.output = settings['output']
        self.output_dir = settings['paths']['output_dir']
        self._run_flag = True
        self.video_path = None
        self.is_paused = False
        self.run_id = 0
        self._seek_target = None
        self._at_end = False
        self._tracking_run = 0
        self._state_lock = Lock()

    def start_video(self, path):
        """Start a new paused run on the first frame and return its run id."""
        self.video_path = path
        self.run_id += 1
        self._run_flag = True
        self.is_paused = True
        self._at_end = False
        self._seek_target = 0
        self.start()
        return self.run_id

    def set_position(self, frame_idx):
        with self._state_lock:
            self._seek_target = frame_idx
            self._at_end = False

    def run(self):
        if not self.video_path:
            return

        run_id = self.run_id

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            cap.release()
            self.error_signal.emit(run_id, os.path.basename(self.video_path))
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS)
        target_delay = 1.0 / video_fps if video_fps > 0 else 0.033
        logger.info('Opened %s: %d frames, %.2f fps', self.video_path, total_frames, video_fps)

        writer = None
        if self.output['json'] or self.output['csv']:
            writer = ResultWriter(self.output_dir, self.video_path, self.pipeline.names,
                                  self.output['json'], self.output['csv'])
        # Time spent in the pipeline, for the average processing speed logged when the run ends
        self._processed_frames = 0
        self._processing_time = 0.0

        prev_time = time.time()
        played_since_resume = False

        while self._run_flag:
            loop_start = time.time()

            with self._state_lock:
                seek_target, self._seek_target = self._seek_target, None

            seeked_while_paused = False
            if seek_target is not None:
                # Seeking past the last frame would show nothing, so land on it instead
                if total_frames > 0:
                    seek_target = min(seek_target, total_frames - 1)
                cap.set(cv2.CAP_PROP_POS_FRAMES, seek_target)
                self._reset_tracking(run_id, seek_target)
                if self.is_paused:
                    seeked_while_paused = True

            current_frame = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            self.progress_signal.emit(run_id, current_frame, total_frames, video_fps)

            if self.is_paused and not seeked_while_paused:
                time.sleep(0.1)
                prev_time = time.time()
                played_since_resume = False
                continue

            ret, frame = cap.read()
            if not ret:
                if not seeked_while_paused and not played_since_resume:
                    # Play pressed while already on the last frame: replay from the start
                    played_since_resume = True
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._reset_tracking(run_id, 0)
                elif not seeked_while_paused:
                    # End of video: hold the last frame so the user can seek back or replay
                    with self._state_lock:
                        self.is_paused = True
                        self._at_end = True
                    self._log_speed()
                    self.ended_signal.emit(run_id)
                continue

            if not seeked_while_paused:
                played_since_resume = True

            try:
                pipeline_start = time.perf_counter()
                result = self.pipeline.pipeline(frame, current_frame)
                self._processing_time += time.perf_counter() - pipeline_start
                self._processed_frames += 1
                if writer is not None:
                    writer.write(result)
            except Exception:
                # One bad frame should not stop the video: log it and go on with the next one
                logger.exception('Frame %d could not be processed, skipped', current_frame)
                continue

            # Built before drawing, so the sign thumbnails are cut from the clean frame
            detected_list = [self._sign_entry(sign, frame, current_frame) for sign in result.signs]

            draw_signs(frame, result.signs, self.pipeline.labels)

            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            self.change_pixmap_signal.emit(run_id, frame)
            self.conditions_signal.emit(run_id, result.weather, result.weather_conf)
            self.detection_signal.emit(run_id, detected_list)
            self.fps_signal.emit(run_id, fps)

            # Dynamic sleep to match the video's native framerate
            processing_time = time.time() - loop_start
            sleep_time = max(0.0, target_delay - processing_time)
            if sleep_time > 0:
                time.sleep(sleep_time)

        cap.release()
        if writer is not None:
            writer.close()
        self._log_speed()

    def _log_speed(self):
        if self._processed_frames:
            logger.info('Processed %d frames, average pipeline speed %.1f FPS', self._processed_frames,
                        self._processed_frames / self._processing_time)

    def _reset_tracking(self, run_id, frame_idx):
        # The next frame no longer follows the previous one, so old tracks are invalid
        self.pipeline.reset()
        # Track ids start over after a reset, the run number keeps them apart from earlier ones
        self._tracking_run += 1
        self.seek_signal.emit(run_id, frame_idx)

    def _sign_entry(self, sign, frame, frame_idx):
        x1, y1, x2, y2 = sign['box']
        # A predicted box is only a guess of the position, so it is not used as a picture of the sign
        crop = None if sign['predicted'] else frame[max(y1, 0):y2, max(x1, 0):x2].copy()

        return {
            "key": (self._tracking_run, sign['track_id']),
            "class_id": sign['class_id'],
            "code": self.pipeline.names[sign['class_id']],
            "conf": sign['conf'],
            "predicted": sign['predicted'],
            "frame": frame_idx,
            "crop": crop,
        }

    def stop(self):
        self._run_flag = False
        self.wait()

    def toggle_pause(self):
        with self._state_lock:
            self.is_paused = not self.is_paused
            if not self.is_paused and self._at_end:
                # Play pressed at the end of the video: replay from the start
                self._seek_target = 0
                self._at_end = False
            return self.is_paused
