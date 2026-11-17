import os
import cv2
import numpy as np
from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QPushButton, QButtonGroup, QLabel, QFileDialog, QSizePolicy, QFrame, QSlider, QListWidget, QListWidgetItem, QAbstractItemView, QShortcut, QStyle, QProxyStyle
from PyQt5.QtGui import QImage, QPixmap, QIcon, QColor, QKeySequence, QPainter
from PyQt5.QtCore import Qt, QEvent, QSize, pyqtSignal

from ui.i18n import LANGUAGE_CODES, LANGUAGE_NAMES, LANGUAGES, tr, weather_name
from ui.video_worker import VideoWorker

NO_TIME_TEXT = "0:00 / 0:00"
NO_FPS_TEXT = "FPS: 0"
NO_VALUE_TEXT = "—"         # A condition before the classifier has run, the same in every language
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mkv")

SIDEBAR_WIDTH = 320
THUMBNAIL_SIZE = 48
THUMBNAIL_GAP = 10          # Space between the thumbnail and the text of a sign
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
        padding: 6px 0px;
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
    QFrame#LanguageSwitch {
        background-color: #2b2b2b;
        border: 1px solid #444;
        border-radius: 8px;
    }
    QPushButton#LanguageOption {
        background-color: transparent;
        color: #9a9a9a;
        border-radius: 6px;
        padding: 5px 12px;
        font-size: 12px;
        font-weight: bold;
    }
    QPushButton#LanguageOption:hover:!checked {
        background-color: #383838;
        color: #e6e6e6;
    }
    QPushButton#LanguageOption:checked {
        background-color: #4c9aff;
        color: white;
    }
"""

def format_time(frame, fps):
    if fps <= 0:
        return str(frame)

    seconds = int(frame / fps)

    return f"{seconds // 60}:{seconds % 60:02d}"

class FlushItemStyle(QProxyStyle):
    """Draws the thumbnail of a list item at its left edge: Qt keeps a focus-frame margin + 1 px before it, which
    stylesheets cannot remove, and the thumbnails would not line up with the section title."""

    def pixelMetric(self, metric, option=None, widget=None):
        if metric == QStyle.PM_FocusFrameHMargin:
            return -1
        return super().pixelMetric(metric, option, widget)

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

class LanguageSwitch(QFrame):
    """Segmented control with one option per language; the current one is highlighted."""
    language_changed = pyqtSignal(str)

    def __init__(self, current):
        super().__init__()
        self.setObjectName("LanguageSwitch")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)

        group = QButtonGroup(self)
        group.setExclusive(True)
        for language in LANGUAGES:
            option = QPushButton(LANGUAGE_CODES[language])
            option.setObjectName("LanguageOption")
            option.setCheckable(True)
            option.setChecked(language == current)
            option.setToolTip(LANGUAGE_NAMES[language])
            option.setCursor(Qt.PointingHandCursor)
            # No keyboard focus, otherwise it would swallow the space key
            option.setFocusPolicy(Qt.NoFocus)
            option.clicked.connect(lambda _, language=language: self.language_changed.emit(language))
            group.addButton(option)
            layout.addWidget(option)

        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

class App(QMainWindow):
    def __init__(self, pipeline, settings):
        super().__init__()
        self._language = settings['ui']['language']   # Checked by main.py
        self._sign_labels = pipeline.labels_by_language
        self.resize(1280, 768)
        self.setStyleSheet(WINDOW_STYLE)
        self.setAcceptDrops(True)

        # Id of the run currently shown; signals from any other run are ignored
        self._run_id = None
        self._last_pixmap = None
        self._current_frame = 0
        self._total_frames = 0
        self._fps = 0.0
        self._playing = False
        # Last weather shown, so it can be shown again in another language
        self._weather = None
        self._weather_conf = None
        # Name of the video that could not be opened, while its error is shown
        self._error_video = None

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
        self.video_label = QLabel(self)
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

        self.conditions_title = self._section_title()
        conditions_layout.addWidget(self.conditions_title, 0, 0, 1, 2)

        self.weather_name_label, self.weather_label = self._add_condition_row(conditions_layout, 1)
        self.weather_conf_name_label, self.weather_conf_label = self._add_condition_row(conditions_layout, 2)

        sidebar_main_layout.addWidget(conditions_frame)

        # -- Signs Section --
        signs_frame = QFrame()
        signs_frame.setObjectName("Card")
        signs_layout = QVBoxLayout(signs_frame)

        self.signs_title = self._section_title()
        signs_layout.addWidget(self.signs_title)

        self.no_signs_label = QLabel()
        self.no_signs_label.setObjectName("Muted")
        signs_layout.addWidget(self.no_signs_label)

        # Newest sign on top; a sign stays in the list after it has left the frame
        self.signs_list = QListWidget()
        self.signs_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.signs_list.setFocusPolicy(Qt.NoFocus)
        self.signs_list.setIconSize(QSize(THUMBNAIL_SIZE + THUMBNAIL_GAP, THUMBNAIL_SIZE))
        self._list_style = FlushItemStyle()      # Kept: setStyle does not take ownership
        self.signs_list.setStyle(self._list_style)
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

        # Fixed widths: text of another width would move the slider every time it changes
        self.time_label = QLabel(NO_TIME_TEXT)
        self.time_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.time_label.ensurePolished()
        self.time_label.setMinimumWidth(self.time_label.fontMetrics().horizontalAdvance("88:88 / 88:88"))
        slider_layout.addWidget(self.time_label)

        self.fps_label = QLabel(NO_FPS_TEXT)
        self.fps_label.setObjectName("Muted")
        self.fps_label.setStyleSheet("margin-left: 10px;")
        self.fps_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.fps_label.ensurePolished()
        self.fps_label.setFixedWidth(self.fps_label.fontMetrics().horizontalAdvance("FPS: 888") + 10)  # + margin
        slider_layout.addWidget(self.fps_label)

        # Controls Layout
        controls_layout = QHBoxLayout()
        layout.addLayout(controls_layout)

        self.btn_load = QPushButton()
        self.btn_load.clicked.connect(self.load_video)
        controls_layout.addWidget(self.btn_load)

        self.btn_play_pause = QPushButton()
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        self.btn_play_pause.setEnabled(False)
        controls_layout.addWidget(self.btn_play_pause)

        self.btn_stop = QPushButton()
        self.btn_stop.clicked.connect(self.stop_video)
        self.btn_stop.setEnabled(False)
        controls_layout.addWidget(self.btn_stop)

        # Set apart from the playback buttons: it changes the app, not the video
        controls_layout.addSpacing(24)
        self.language_switch = LanguageSwitch(self._language)
        self.language_switch.language_changed.connect(self.set_language)
        controls_layout.addWidget(self.language_switch)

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

        self._retranslate()

    def _tr(self, key, **values):
        return tr(self._language, key, **values)

    def set_language(self, language):
        if language == self._language:
            return
        self._language = language
        self._retranslate()

    def _retranslate(self):
        """Show every text of the window in the current language, keeping what it shows now."""
        self.setWindowTitle(self._tr("window_title"))
        self.conditions_title.setText(self._tr("conditions"))
        self.weather_name_label.setText(self._tr("weather"))
        self.weather_conf_name_label.setText(self._tr("confidence"))
        self.signs_title.setText(self._tr("signs"))
        self.no_signs_label.setText(self._tr("no_signs"))
        self.btn_load.setText(self._tr("load_video"))
        self.btn_stop.setText(self._tr("stop"))
        self._set_playing(self._playing)
        self._show_conditions()
        if self._last_pixmap is None:
            self._show_video_message()
        for key, entry in self._history.items():
            self._show_sign(entry, in_view=key in self._in_view)

    def _set_playing(self, playing):
        self._playing = playing
        self.btn_play_pause.setText(self._tr("pause" if playing else "play"))

    def _show_conditions(self):
        if self._weather is None:
            for label in (self.weather_label, self.weather_conf_label):
                label.setText(NO_VALUE_TEXT)
            return
        self.weather_label.setText(weather_name(self._language, self._weather))
        self.weather_conf_label.setText(f"{self._weather_conf * 100:.0f}%")

    def _show_video_message(self):
        if self._error_video is not None:
            self.video_label.setText(self._tr("video_not_opened", name=self._error_video))
        else:
            self.video_label.setText(self._tr("no_video"))

    def _section_title(self):
        title = QLabel()
        title.setObjectName("SectionTitle")
        # The bottom border makes QLabel indent its text by half an "x"; 0 keeps it in line with the rows below
        title.setIndent(0)
        return title

    def _add_condition_row(self, layout, row):
        name_label = QLabel()
        name_label.setObjectName("Muted")
        layout.addWidget(name_label, row, 0)

        value_label = QLabel()
        value_label.setObjectName("Value")
        value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        layout.addWidget(value_label, row, 1)

        return name_label, value_label

    def load_video(self):
        filename, _ = QFileDialog.getOpenFileName(
            self, self._tr("open_video"), "",
            f"{self._tr('video_files')} ({' '.join('*' + extension for extension in VIDEO_EXTENSIONS)})")
        if filename:
            self.open_video(filename)

    def open_video(self, filename):
        self.stop_video()
        self._run_id = self.worker.start_video(filename)

        self._set_playing(False)
        self.btn_play_pause.setEnabled(True)
        self.btn_stop.setEnabled(True)
        self.progress_slider.setEnabled(True)

    def toggle_play_pause(self):
        if self._run_id is None:
            return
        is_paused = self.worker.toggle_pause()
        self._set_playing(not is_paused)
        if is_paused:
            self.fps_label.setText(NO_FPS_TEXT)

    def stop_video(self):
        self._run_id = None
        if self.worker.isRunning():
            self.worker.stop()
        self._last_pixmap = None
        self._current_frame = 0
        self._total_frames = 0
        self._fps = 0.0
        self._error_video = None
        self._show_video_message()
        self._weather = None
        self._weather_conf = None
        self._show_conditions()
        self.clear_signs()
        self._set_playing(False)
        self.btn_play_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.progress_slider.setEnabled(False)
        self.progress_slider.setValue(0)
        self.time_label.setText(NO_TIME_TEXT)
        self.fps_label.setText(NO_FPS_TEXT)

    def video_ended(self, run_id):
        if run_id != self._run_id:
            return
        self._set_playing(False)
        self.fps_label.setText(NO_FPS_TEXT)

    def video_error(self, run_id, video_name):
        if run_id != self._run_id:
            return
        self.stop_video()
        self._error_video = video_name
        self._show_video_message()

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
        self.fps_label.setText(f"FPS: {fps:.0f}")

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

    def update_conditions(self, run_id, weather, conf):
        if run_id != self._run_id:
            return
        self._weather = weather
        self._weather_conf = conf
        self._show_conditions()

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
            entry.update(class_id=sign["class_id"], code=sign["code"], conf=sign["conf"], predicted=sign["predicted"],
                         last_frame=sign["frame"])
            self._update_thumbnail(entry, sign["crop"])
            self._show_sign(entry, in_view=True)

    def _add_sign(self, sign):
        item = QListWidgetItem()
        item.setData(Qt.UserRole, sign["key"])
        self.signs_list.insertItem(0, item)

        item.setIcon(self._thumbnail_icon())    # Empty square until the first crop, so the text is in line
        entry = {"item": item, "first_frame": sign["frame"], "thumbnail_area": 0}
        self._history[sign["key"]] = entry

        while self.signs_list.count() > MAX_HISTORY:
            oldest = self.signs_list.takeItem(self.signs_list.count() - 1)
            self._history.pop(oldest.data(Qt.UserRole), None)

        self.no_signs_label.hide()
        self.signs_list.show()

        return entry

    def _show_sign(self, entry, in_view):
        details = f"{entry['code']}  ·  {format_time(entry['first_frame'], self._fps)}  ·  {entry['conf'] * 100:.0f}%"
        if in_view:
            details += "  ·  " + self._tr("predicted" if entry["predicted"] else "in_view")

        name = self._sign_labels.get(self._language, {}).get(entry["class_id"], entry["code"])
        text = f"{name}\n{details}"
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
        entry["item"].setIcon(self._thumbnail_icon(QPixmap.fromImage(qt_img)))

    def _thumbnail_icon(self, picture=None):
        """The picture fitted into the middle of a transparent THUMBNAIL_SIZE square, with THUMBNAIL_GAP of empty space
        on its right: a sign of any shape takes the same place in the list, so the text of every row starts at the same
        x (FlushItemStyle leaves no margin of its own). Drawn at the pixel ratio of the screen."""
        ratio = self.devicePixelRatioF()
        side = round(THUMBNAIL_SIZE * ratio)
        canvas = QPixmap(round((THUMBNAIL_SIZE + THUMBNAIL_GAP) * ratio), side)
        canvas.fill(Qt.transparent)

        if picture is not None:
            picture = picture.scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            painter = QPainter(canvas)
            painter.drawPixmap((side - picture.width()) // 2, (side - picture.height()) // 2, picture)
            painter.end()

        canvas.setDevicePixelRatio(ratio)
        return QIcon(canvas)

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
