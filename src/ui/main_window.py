import os
import cv2
import numpy as np
from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, QLabel, QFileDialog, QSizePolicy, QFrame, QSlider, QListWidget, QListWidgetItem, QAbstractItemView, QShortcut, QStyle
from PyQt5.QtGui import QImage, QPixmap, QIcon, QColor, QKeySequence
from PyQt5.QtCore import Qt, QEvent, QSize, pyqtSignal

from ui.video_worker import VideoWorker

NO_VIDEO_TEXT = "Drop a video here or press Load Video"
NO_SIGNS_TEXT = "No signs seen yet"
NO_TIME_TEXT = "0:00 / 0:00"
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv")

SIDEBAR_WIDTH = 320
THUMBNAIL_SIZE = 48
MAX_HISTORY = 100           # Signs kept in the list, the oldest are dropped first
SEEK_STEP_SECONDS = 5       # Jump made by the left and right arrow keys
SIGN_LEAD_SECONDS = 1       # Clicking a sign seeks this much before it, so it can be seen appearing

IN_VIEW_COLOR = QColor("#ffffff")
PASSED_COLOR = QColor("#9a9a9a")

WINDOW_STYLE = """
    QMainWindow, QWidget#Central { background-color: #1e1e1e; }
    QLabel { color: #e6e6e6; font-size: 14px; }
    QLabel#Video {
        background-color: black;
        color: #9a9a9a;
        font-size: 20px;
        border-radius: 8px;
    }
    QLabel#Muted { color: #9a9a9a; }
    QLabel#Value { font-weight: bold; }
    QFrame#Card {
        background-color: #2b2b2b;
        border-radius: 8px;
    }
    QLabel#SectionTitle {
        font-size: 16px;
        font-weight: bold;
        border-bottom: 1px solid #555;
        padding-bottom: 5px;
        margin-bottom: 5px;
        color: white;
    }
    QListWidget {
        background-color: transparent;
        border: none;
        outline: none;
        font-size: 14px;
    }
    QListWidget::item {
        padding: 6px 2px;
        border-bottom: 1px solid #3a3a3a;
    }
    QListWidget::item:hover { background-color: #383838; }
    QPushButton {
        background-color: #3a3a3a;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 8px 16px;
        font-size: 14px;
    }
    QPushButton:hover { background-color: #4a4a4a; }
    QPushButton:disabled {
        background-color: #2b2b2b;
        color: #6f6f6f;
    }
    QSlider::groove:horizontal {
        height: 6px;
        background: #3a3a3a;
        border-radius: 3px;
    }
    QSlider::sub-page:horizontal {
        background: #4c9aff;
        border-radius: 3px;
    }
    QSlider::handle:horizontal {
        width: 14px;
        margin: -4px 0;
        border-radius: 7px;
        background: white;
    }
    QSlider::handle:horizontal:disabled { background: #6f6f6f; }
    QSlider::sub-page:horizontal:disabled { background: #3a3a3a; }
"""

def format_time(frame, fps):
    if fps <= 0:
        return str(frame)

    seconds = int(frame / fps)

    return f"{seconds // 60}:{seconds % 60:02d}"

class SeekSlider(QSlider):
    """Slider that follows the mouse and asks for a seek only once, when the mouse is released."""
    seek_requested = pyqtSignal(int)

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self.setSliderDown(True)
        self._follow(event)

    def mouseMoveEvent(self, event):
        if self.isSliderDown():
            self._follow(event)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton or not self.isSliderDown():
            return
        self.setSliderDown(False)
        self.seek_requested.emit(self.value())

    def _follow(self, event):
        value = QStyle.sliderValueFromPosition(self.minimum(), self.maximum(), event.x(), self.width())
        self.setValue(value)
        self.sliderMoved.emit(value)

class App(QMainWindow):
    def __init__(self, pipeline, settings):
        super().__init__()
        self.setWindowTitle("TSR Video Processor")
        self.resize(1280, 768)
        self.setStyleSheet(WINDOW_STYLE)
        self.setAcceptDrops(True)

        # Id of the run currently shown; signals from any other run are ignored
        self._run_id = None
        self._last_pixmap = None
        self._current_frame = 0
        self._total_frames = 0
        self._fps = 0.0

        # Every sign seen so far by its key, and the keys of the ones in the current frame
        self._history = {}
        self._in_view = set()

        # Central widget and layout
        central_widget = QWidget()
        central_widget.setObjectName("Central")
        self.setCentralWidget(central_widget)

        layout = QVBoxLayout()
        central_widget.setLayout(layout)

        # Main Horizontal Layout
        main_h_layout = QHBoxLayout()
        layout.addLayout(main_h_layout)

        # Video Label
        self.video_label = QLabel(NO_VIDEO_TEXT, self)
        self.video_label.setObjectName("Video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setMinimumSize(1, 1)
        self.video_label.installEventFilter(self)
        main_h_layout.addWidget(self.video_label, stretch=1)

        # Right Sidebar for Info (Analytics Blocks)
        sidebar = QWidget()
        sidebar.setFixedWidth(SIDEBAR_WIDTH)
        sidebar_main_layout = QVBoxLayout(sidebar)
        sidebar_main_layout.setContentsMargins(0, 0, 0, 0)
        main_h_layout.addWidget(sidebar)

        # -- Conditions Section --
        conditions_frame = QFrame()
        conditions_frame.setObjectName("Card")
        conditions_layout = QGridLayout(conditions_frame)
        conditions_layout.setColumnStretch(1, 1)

        conditions_title = QLabel("Conditions")
        conditions_title.setObjectName("SectionTitle")
        conditions_layout.addWidget(conditions_title, 0, 0, 1, 2)

        self.weather_label = self._add_condition_row(conditions_layout, 1, "Weather")
        self.weather_conf_label = self._add_condition_row(conditions_layout, 2, "Confidence")
        self.detector_label = self._add_condition_row(conditions_layout, 3, "Detector")

        sidebar_main_layout.addWidget(conditions_frame)

        # -- Signs Section --
        signs_frame = QFrame()
        signs_frame.setObjectName("Card")
        signs_layout = QVBoxLayout(signs_frame)

        signs_title = QLabel("Signs")
        signs_title.setObjectName("SectionTitle")
        signs_layout.addWidget(signs_title)

        self.no_signs_label = QLabel(NO_SIGNS_TEXT)
        self.no_signs_label.setObjectName("Muted")
        signs_layout.addWidget(self.no_signs_label)

        # Newest sign on top; a sign stays in the list after it has left the frame
        self.signs_list = QListWidget()
        self.signs_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.signs_list.setFocusPolicy(Qt.NoFocus)
        self.signs_list.setIconSize(QSize(THUMBNAIL_SIZE, THUMBNAIL_SIZE))
        self.signs_list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.signs_list.setCursor(Qt.PointingHandCursor)
        self.signs_list.itemClicked.connect(self.seek_to_sign)
        self.signs_list.hide()
        signs_layout.addWidget(self.signs_list, stretch=1)

        signs_layout.addStretch()
        sidebar_main_layout.addWidget(signs_frame, stretch=1)

        # Playback slider Layout
        slider_layout = QHBoxLayout()
        layout.addLayout(slider_layout)

        self.progress_slider = SeekSlider(Qt.Horizontal)
        self.progress_slider.setEnabled(False)
        self.progress_slider.setFocusPolicy(Qt.NoFocus)
        self.progress_slider.sliderMoved.connect(self.show_time)
        self.progress_slider.seek_requested.connect(self.set_position)
        slider_layout.addWidget(self.progress_slider)

        self.time_label = QLabel(NO_TIME_TEXT)
        slider_layout.addWidget(self.time_label)

        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setObjectName("Muted")
        self.fps_label.setStyleSheet("margin-left: 10px;")
        slider_layout.addWidget(self.fps_label)

        # Controls Layout
        controls_layout = QHBoxLayout()
        layout.addLayout(controls_layout)

        self.btn_load = QPushButton("Load Video")
        self.btn_load.clicked.connect(self.load_video)
        controls_layout.addWidget(self.btn_load)

        self.btn_play_pause = QPushButton("Play")
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        self.btn_play_pause.setEnabled(False)
        controls_layout.addWidget(self.btn_play_pause)

        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop_video)
        self.btn_stop.setEnabled(False)
        controls_layout.addWidget(self.btn_stop)

        # Buttons take no keyboard focus, otherwise the focused one would swallow the space key
        for button in (self.btn_load, self.btn_play_pause, self.btn_stop):
            button.setFocusPolicy(Qt.NoFocus)

        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.toggle_play_pause)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self.seek_by(-SEEK_STEP_SECONDS))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self.seek_by(SEEK_STEP_SECONDS))

        self.worker = VideoWorker(pipeline, settings)
        self.worker.change_pixmap_signal.connect(self.update_image)
        self.worker.conditions_signal.connect(self.update_conditions)
        self.worker.detection_signal.connect(self.update_detections)
        self.worker.progress_signal.connect(self.update_progress)
        self.worker.seek_signal.connect(self.forget_signs_from)
        self.worker.fps_signal.connect(self.update_fps)
        self.worker.ended_signal.connect(self.video_ended)
        self.worker.error_signal.connect(self.video_error)

    def _add_condition_row(self, layout, row, name):
        name_label = QLabel(name)
        name_label.setObjectName("Muted")
        layout.addWidget(name_label, row, 0)

        value_label = QLabel("N/A")
        value_label.setObjectName("Value")
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(value_label, row, 1)

        return value_label

    def load_video(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv)")
        if filename:
            self.open_video(filename)

    def open_video(self, filename):
        self.stop_video()
        self._run_id = self.worker.start_video(filename)

        self.btn_play_pause.setText("Play")
        self.btn_play_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.progress_slider.setEnabled(True)

    def toggle_play_pause(self):
        if self._run_id is None:
            return
        is_paused = self.worker.toggle_pause()
        if is_paused:
            self.btn_play_pause.setText("Play")
            self.fps_label.setText("FPS: 0.0")
        else:
            self.btn_play_pause.setText("Pause")

    def stop_video(self):
        self._run_id = None
        if self.worker.isRunning():
            self.worker.stop()
        self._last_pixmap = None
        self._current_frame = 0
        self._total_frames = 0
        self._fps = 0.0
        self.video_label.setText(NO_VIDEO_TEXT)
        for label in (self.weather_label, self.weather_conf_label, self.detector_label):
            label.setText("N/A")
        self.clear_signs()
        self.btn_play_pause.setText("Play")
        self.btn_play_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.progress_slider.setEnabled(False)
        self.progress_slider.setValue(0)
        self.time_label.setText(NO_TIME_TEXT)
        self.fps_label.setText("FPS: 0.0")

    def video_ended(self, run_id):
        if run_id != self._run_id:
            return
        self.btn_play_pause.setText("Play")
        self.fps_label.setText("FPS: 0.0")

    def video_error(self, run_id, message):
        if run_id != self._run_id:
            return
        self.stop_video()
        self.video_label.setText(message)

    def update_progress(self, run_id, current, total, fps):
        if run_id != self._run_id:
            return
        self._current_frame = current
        self._total_frames = total
        self._fps = fps
        self.progress_slider.setMaximum(total)
        # Don't pull the handle away from the user while they are dragging it
        if not self.progress_slider.isSliderDown():
            self.progress_slider.setValue(current)
            self.show_time(current)

    def show_time(self, frame):
        self.time_label.setText(self._time_text(frame))

    def _time_text(self, frame):
        return f"{format_time(frame, self._fps)} / {format_time(self._total_frames, self._fps)}"

    def update_fps(self, run_id, fps):
        if run_id != self._run_id or self.worker.is_paused:
            return
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def set_position(self, position):
        if self._run_id is None:
            return
        self.worker.set_position(position)

    def seek_by(self, seconds):
        if self._run_id is None:
            return
        target = self._current_frame + round(seconds * self._fps)
        self.set_position(max(0, min(target, self._total_frames - 1)))

    def seek_to_sign(self, item):
        entry = self._history.get(item.data(Qt.UserRole))
        if entry is None:
            return
        self.set_position(max(0, entry["first_frame"] - round(SIGN_LEAD_SECONDS * self._fps)))

    def update_conditions(self, run_id, weather, conf, detector):
        if run_id != self._run_id:
            return
        self.weather_label.setText(weather.capitalize())
        self.weather_conf_label.setText(f"{conf * 100:.0f}%")
        self.detector_label.setText(detector.capitalize())

    def update_detections(self, run_id, signs):
        if run_id != self._run_id:
            return

        in_view = {sign["key"] for sign in signs}
        for key in self._in_view - in_view:
            if key in self._history:
                self._show_sign(self._history[key], in_view=False)
        self._in_view = in_view

        for sign in signs:
            entry = self._history.get(sign["key"]) or self._add_sign(sign)
            entry.update(name=sign["name"], conf=sign["conf"], predicted=sign["predicted"], last_frame=sign["frame"])
            self._update_thumbnail(entry, sign["crop"])
            self._show_sign(entry, in_view=True)

    def _add_sign(self, sign):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, sign["key"])
        self.signs_list.insertItem(0, item)

        entry = {"item": item, "first_frame": sign["frame"], "thumbnail_area": 0}
        self._history[sign["key"]] = entry

        while self.signs_list.count() > MAX_HISTORY:
            oldest = self.signs_list.takeItem(self.signs_list.count() - 1)
            self._history.pop(oldest.data(Qt.UserRole), None)

        self.no_signs_label.hide()
        self.signs_list.show()

        return entry

    def _show_sign(self, entry, in_view):
        details = f"{format_time(entry['first_frame'], self._fps)}  ·  {entry['conf'] * 100:.0f}%"
        if in_view:
            details += "  ·  predicted" if entry["predicted"] else "  ·  in view"

        text = f"{entry['name']}\n{details}"
        item = entry["item"]
        if item.text() != text:
            item.setText(text)
        item.setForeground(IN_VIEW_COLOR if in_view else PASSED_COLOR)

    def _update_thumbnail(self, entry, crop):
        # A sign grows as the car approaches it, so the largest picture seen is the clearest one
        if crop is None or crop.size <= entry["thumbnail_area"]:
            return
        entry["thumbnail_area"] = crop.size

        rgb_image = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        h, w, ch = rgb_image.shape
        qt_img = QImage(rgb_image.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img).scaled(THUMBNAIL_SIZE, THUMBNAIL_SIZE, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        entry["item"].setIcon(QIcon(pixmap))

    def forget_signs_from(self, run_id, frame):
        """After a seek, drop the signs seen at or after the new position; they will be found again."""
        if run_id != self._run_id:
            return
        self._in_view = set()

        for key, entry in list(self._history.items()):
            if entry.get("last_frame", frame) >= frame:
                self.signs_list.takeItem(self.signs_list.row(entry["item"]))
                del self._history[key]
            else:
                self._show_sign(entry, in_view=False)

        if not self._history:
            self.signs_list.hide()
            self.no_signs_label.show()

    def clear_signs(self):
        self._history = {}
        self._in_view = set()
        self.signs_list.clear()
        self.signs_list.hide()
        self.no_signs_label.show()

    def update_image(self, run_id, cv_img):
        if run_id != self._run_id:
            return
        # Convert from BGR (OpenCV) to RGB (PyQt)
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w

        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self._last_pixmap = QPixmap.fromImage(qt_img)
        self.show_scaled_pixmap()

    def show_scaled_pixmap(self):
        if self._last_pixmap is None:
            return
        # Scale pixmap to fit the label, keeping aspect ratio
        scaled_pixmap = self._last_pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)

    def eventFilter(self, obj, event):
        # Keep the current frame fitted when the window is resized while paused
        if obj is self.video_label and event.type() == QEvent.Resize:
            self.show_scaled_pixmap()
        return super().eventFilter(obj, event)

    def dragEnterEvent(self, event):
        if self._dropped_video(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        filename = self._dropped_video(event)
        if filename is not None:
            self.open_video(filename)

    def _dropped_video(self, event):
        for url in event.mimeData().urls():
            filename = url.toLocalFile()
            if os.path.splitext(filename)[1].lower() in VIDEO_EXTENSIONS:
                return filename

        return None

    def closeEvent(self, event):
        self.worker.stop()
        event.accept()
