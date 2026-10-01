import cv2
from PyQt5.QtWidgets import QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog, QSizePolicy, QFrame, QSlider
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt

from ui.video_worker import VideoWorker

class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TSR Video Processor")
        self.resize(1024, 768)

        # Central widget and layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        layout = QVBoxLayout()
        central_widget.setLayout(layout)

        # Main Horizontal Layout
        main_h_layout = QHBoxLayout()
        layout.addLayout(main_h_layout)

        # Video Label
        self.video_label = QLabel("Please load a video to start processing", self)
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: white; font-size: 24px;")
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video_label.setMinimumSize(1, 1)
        main_h_layout.addWidget(self.video_label, stretch=3)

        # Right Sidebar for Info (Analytics Blocks)
        sidebar_main_layout = QVBoxLayout()
        main_h_layout.addLayout(sidebar_main_layout, stretch=1)

        # -- Weather Section --
        weather_frame = QFrame()
        weather_frame.setStyleSheet("""
            QFrame {
                background-color: #2b2b2b;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QLabel { font-size: 14px; }
            QLabel#SectionTitle {
                font-size: 16px;
                font-weight: bold;
                border-bottom: 1px solid #555;
                padding-bottom: 5px;
                margin-bottom: 5px;
                color: #ff9800;
            }
        """)
        weather_layout = QVBoxLayout(weather_frame)
        
        weather_title = QLabel("Weather Analysis")
        weather_title.setObjectName("SectionTitle")
        weather_layout.addWidget(weather_title)

        self.weather_label = QLabel("<b>Condition:</b> N/A")
        weather_layout.addWidget(self.weather_label)

        self.conf_label = QLabel("<b>Confidence:</b> N/A")
        weather_layout.addWidget(self.conf_label)
        
        weather_layout.addStretch()
        sidebar_main_layout.addWidget(weather_frame)

        # -- Sign Detection Section --
        detections_frame = QFrame()
        detections_frame.setStyleSheet("""
            QFrame {
                background-color: #2b2b2b;
                color: white;
                border-radius: 8px;
                padding: 10px;
            }
            QLabel { font-size: 14px; }
            QLabel#SectionTitle {
                font-size: 16px;
                font-weight: bold;
                border-bottom: 1px solid #555;
                padding-bottom: 5px;
                margin-bottom: 5px;
                color: #03a9f4;
            }
            QListWidget {
                background-color: transparent;
                border: none;
                font-size: 14px;
                color: white;
            }
        """)
        detections_layout = QVBoxLayout(detections_frame)
        
        detections_title = QLabel("Sign Detection")
        detections_title.setObjectName("SectionTitle")
        detections_layout.addWidget(detections_title)

        from PyQt5.QtWidgets import QListWidget, QAbstractItemView
        self.detections_list = QListWidget()
        self.detections_list.setSelectionMode(QAbstractItemView.NoSelection)
        self.detections_list.addItem("None")
        detections_layout.addWidget(self.detections_list)

        sidebar_main_layout.addWidget(detections_frame, stretch=1)

        # Playback slider Layout
        slider_layout = QHBoxLayout()
        layout.addLayout(slider_layout)
        
        self.progress_slider = QSlider(Qt.Horizontal)
        self.progress_slider.setEnabled(False)
        self.progress_slider.sliderMoved.connect(self.set_position)
        slider_layout.addWidget(self.progress_slider)

        self.time_label = QLabel("0 / 0")
        slider_layout.addWidget(self.time_label)

        self.fps_label = QLabel("FPS: 0.0")
        self.fps_label.setStyleSheet("color: gray; margin-left: 10px;")
        slider_layout.addWidget(self.fps_label)

        # Controls Layout
        controls_layout = QHBoxLayout()
        layout.addLayout(controls_layout)

        self.btn_load = QPushButton("Load Video")
        self.btn_load.clicked.connect(self.load_video)
        controls_layout.addWidget(self.btn_load)

        self.btn_play_pause = QPushButton("Pause")
        self.btn_play_pause.clicked.connect(self.toggle_play_pause)
        self.btn_play_pause.setEnabled(False)
        controls_layout.addWidget(self.btn_play_pause)
        
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.clicked.connect(self.stop_video)
        self.btn_stop.setEnabled(False)
        controls_layout.addWidget(self.btn_stop)

        self.worker = VideoWorker()
        self.worker.change_pixmap_signal.connect(self.update_image)
        self.worker.weather_signal.connect(self.update_weather)
        self.worker.detection_signal.connect(self.update_detections)
        self.worker.progress_signal.connect(self.update_progress)
        self.worker.fps_signal.connect(self.update_fps)
        self.worker.finished_signal.connect(self.video_finished)

    def load_video(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Video Files (*.mp4 *.avi *.mkv)")
        if filename:
            self.stop_video()
            self.worker.load_video(filename)
            self.worker._run_flag = True
            self.worker.is_paused = True
            self.worker.set_position(0)
            self.worker.start()
            
            self.btn_play_pause.setText("Play")
            self.btn_play_pause.setEnabled(True)
            self.btn_stop.setEnabled(True)
            self.progress_slider.setEnabled(True)

    def toggle_play_pause(self):
        is_paused = self.worker.toggle_pause()
        if is_paused:
            self.btn_play_pause.setText("Play")
            self.fps_label.setText("FPS: 0.0")
        else:
            self.btn_play_pause.setText("Pause")

    def stop_video(self):
        if self.worker.isRunning():
            self.worker.stop()
        self.video_label.setText("Please load a video to start processing")
        self.weather_label.setText("<b>Condition:</b> N/A")
        self.conf_label.setText("<b>Confidence:</b> N/A")
        self.detections_list.clear()
        self.detections_list.addItem("None")
        self.btn_play_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.progress_slider.setEnabled(False)
        self.progress_slider.setValue(0)
        self.time_label.setText("0 / 0")
        self.fps_label.setText("FPS: 0.0")
        
    def video_finished(self):
        self.btn_play_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.progress_slider.setEnabled(False)
        self.fps_label.setText("FPS: 0.0")

    def update_progress(self, current, total):
        self.progress_slider.blockSignals(True)
        self.progress_slider.setMaximum(total)
        self.progress_slider.setValue(current)
        self.progress_slider.blockSignals(False)
        self.time_label.setText(f"{current} / {total}")

    def update_fps(self, fps):
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def set_position(self, position):
        self.worker.set_position(position)

    def update_weather(self, weather, conf):
        self.weather_label.setText(f"<b>Weather:</b> {weather}")
        self.conf_label.setText(f"<b>Confidence:</b> {conf:.2f}%")

    def update_detections(self, detections_list):
        self.detections_list.clear()
        if not detections_list:
            self.detections_list.addItem("None")
        else:
            self.detections_list.addItems(detections_list)

    def update_image(self, cv_img):
        # Convert from BGR (OpenCV) to RGB (PyQt)
        rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_image.shape
        bytes_per_line = ch * w
        
        qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)
        
        # Scale pixmap to fit the label, keeping aspect ratio
        scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.video_label.setPixmap(scaled_pixmap)
        
    def closeEvent(self, event):
        self.worker.stop()
        event.accept()
