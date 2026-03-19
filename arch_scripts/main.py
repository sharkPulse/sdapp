
import sys
import os
import importlib.util
from PyQt5.QtWidgets import (QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QFileDialog,
                             QSlider, QCheckBox, QProgressBar, QGroupBox, QLineEdit, QMessageBox)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap
from PyQt5.QtGui import QMovie
import torch

class VideoProcessingThread(QThread):
    progress_signal = pyqtSignal(int)

    def __init__(self, video_path, threshold, output_folder, produce_crops, fps_rate, use_gpu, draw_boxes):
        super().__init__()
        self.video_path = video_path
        self.threshold = threshold
        self.output_folder = output_folder
        self.produce_crops = produce_crops
        self.fps_rate = fps_rate
        self.use_gpu = use_gpu
        self.draw_boxes = draw_boxes

    def run(self):
        try:
            if hasattr(sys, '_MEIPASS'):
                process_video_path = os.path.join(sys._MEIPASS, 'scripts', 'process_video.py')
            else:
                process_video_path = os.path.join(os.path.dirname(__file__), '../scripts/process_video.py')

            spec = importlib.util.spec_from_file_location("process_video", process_video_path)
            process_video = importlib.util.module_from_spec(spec)
            sys.modules["process_video"] = process_video
            spec.loader.exec_module(process_video)

            process_video.process_video(
                self.video_path,
                self.threshold,
                self.output_folder,
                self.produce_crops,
                self.fps_rate,
                self.update_progress,
                draw_boxes=self.draw_boxes,
                use_gpu=self.use_gpu
            )

        except Exception as e:
            log_file = os.path.join(os.path.expanduser("~"), "sharkDetector_error_log.txt")
            with open(log_file, 'w') as f:
                f.write(f"Exception: {str(e)}\n")

    def update_progress(self, value):
        self.progress_signal.emit(value)

class SharkDetectorApp(QWidget):
    def __init__(self):
        super().__init__()
        self.initUI()
        self.video_path = None

    def initUI(self):
        self.setWindowTitle('Shark Detector Video Processor')
        self.setStyleSheet("background-color: #222222; color: white;")
        main_layout = QVBoxLayout()

        self.logo_label = QLabel(self)
        logo_path = self.resource_path('assets/sp.png')
        pixmap = QPixmap(logo_path)
        self.logo_label.setPixmap(pixmap)
        self.logo_label.setAlignment(Qt.AlignCenter)
        main_layout.addWidget(self.logo_label)

        video_box = QGroupBox("Video Selection & Settings")
        video_layout = QVBoxLayout()

        self.label = QLabel('Upload a video to detect sharks', self)
        video_layout.addWidget(self.label)

        self.upload_btn = QPushButton('Select Video', self)
        self.upload_btn.clicked.connect(self.upload_video)
        video_layout.addWidget(self.upload_btn)

        video_box.setLayout(video_layout)
        main_layout.addWidget(video_box)

        settings_box = QGroupBox("Processing Settings")
        settings_layout = QVBoxLayout()

        self.threshold_label = QLabel('Detection Threshold: 0.25', self)
        settings_layout.addWidget(self.threshold_label)

        self.threshold_slider = QSlider(Qt.Horizontal, self)
        self.threshold_slider.setMinimum(1)
        self.threshold_slider.setMaximum(100)
        self.threshold_slider.setValue(25)
        self.threshold_slider.valueChanged.connect(self.update_threshold)
        settings_layout.addWidget(self.threshold_slider)

        self.fps_label = QLabel('Processing FPS Rate: 15', self)
        settings_layout.addWidget(self.fps_label)

        self.fps_slider = QSlider(Qt.Horizontal, self)
        self.fps_slider.setMinimum(1)
        self.fps_slider.setMaximum(30)
        self.fps_slider.setValue(15)
        self.fps_slider.valueChanged.connect(self.update_fps)
        settings_layout.addWidget(self.fps_slider)

        self.output_folder_label = QLabel('Output Folder:', self)
        settings_layout.addWidget(self.output_folder_label)

        folder_layout = QHBoxLayout()
        self.output_folder_path = QLineEdit(os.path.expanduser("~/SharkDetectorApp/output"), self)
        self.output_folder_path.setReadOnly(True)
        folder_layout.addWidget(self.output_folder_path)

        self.output_btn = QPushButton('Select Folder', self)
        self.output_btn.clicked.connect(self.select_output_folder)
        folder_layout.addWidget(self.output_btn)
        settings_layout.addLayout(folder_layout)

        self.crop_checkbox = QCheckBox('Produce Cropped Images', self)
        self.crop_checkbox.setChecked(False)
        settings_layout.addWidget(self.crop_checkbox)

        self.box_checkbox = QCheckBox('Draw Bounding Boxes', self)
        self.box_checkbox.setChecked(True)
        settings_layout.addWidget(self.box_checkbox)

        self.gpu_checkbox = QCheckBox('Use GPU if available', self)
        self.gpu_checkbox.setChecked(True)
        settings_layout.addWidget(self.gpu_checkbox)

        settings_box.setLayout(settings_layout)
        main_layout.addWidget(settings_box)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setValue(0)
        main_layout.addWidget(self.progress_bar)

        self.run_btn = QPushButton('Run Detection', self)
        self.run_btn.clicked.connect(self.run_detection)
        main_layout.addWidget(self.run_btn)

        self.open_folder_btn = QPushButton('Open Output Folder', self)
        self.open_folder_btn.setVisible(False)
        self.open_folder_btn.clicked.connect(self.open_output_folder)
        main_layout.addWidget(self.open_folder_btn)

        self.download_error_btn = QPushButton('Download Error Report', self)
        self.download_error_btn.setVisible(False)
        self.download_error_btn.clicked.connect(self.download_error_report)
        main_layout.addWidget(self.download_error_btn)

        self.setLayout(main_layout)

    def resource_path(self, relative_path):
        try:
            base_path = sys._MEIPASS
        except AttributeError:
            base_path = os.path.abspath(".")
        return os.path.join(base_path, relative_path)

    def upload_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, 'Select Video', '', 'MP4 files (*.mp4 *.MP4)')
        if file_name:
            self.label.setText(f'Selected: {file_name}')
            self.video_path = file_name

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select Output Folder')
        if folder:
            self.output_folder_path.setText(folder)

    def update_threshold(self):
        threshold = self.threshold_slider.value() / 100
        self.threshold_label.setText(f'Detection Threshold: {threshold}')

    def update_fps(self):
        fps = self.fps_slider.value()
        self.fps_label.setText(f'Processing FPS Rate: {fps}')

    def run_detection(self):
        if not self.video_path:
            QMessageBox.critical(self, "Error", "Please select a video before running detection.")
            return

        self.label.setText('Processing...')
        self.progress_bar.setValue(0)
        self.open_folder_btn.setVisible(False)
        self.download_error_btn.setVisible(False)

        # Clear previous error log
        error_log_path = os.path.join(os.path.expanduser("~"), "sharkDetector_error_log.txt")
        if os.path.exists(error_log_path):
            with open(error_log_path, 'w') as f:
                f.write("")

        # Switch to animated GIF
        animation_path = self.resource_path('assets/sp_pulse.gif')
        self.movie = QMovie(animation_path)
        self.logo_label.setMovie(self.movie)
        self.movie.start()

        threshold = self.threshold_slider.value() / 100
        produce_crops = self.crop_checkbox.isChecked()
        draw_boxes = self.box_checkbox.isChecked()
        output_folder = self.output_folder_path.text()
        fps_rate = self.fps_slider.value()
        use_gpu = self.gpu_checkbox.isChecked()

        if use_gpu and not torch.cuda.is_available():
            QMessageBox.warning(self, "GPU Not Found", "No GPU available. Processing will continue on CPU.")
            use_gpu = False

        self.thread = VideoProcessingThread(self.video_path, threshold, output_folder, produce_crops, fps_rate, use_gpu, draw_boxes)
        self.thread.progress_signal.connect(self.progress_bar.setValue)
        self.thread.finished.connect(self.on_processing_complete)
        self.thread.start()

    def on_processing_complete(self):
        self.progress_bar.setValue(100)
        self.label.setText('Processing Complete! Check the output folder.')
        self.open_folder_btn.setVisible(True)

        # Switch back to static logo
        static_logo_path = self.resource_path('assets/sp.png')
        self.movie.stop()
        self.logo_label.setPixmap(QPixmap(static_logo_path))

        error_log_path = os.path.join(os.path.expanduser("~"), "sharkDetector_error_log.txt")
        if os.path.exists(error_log_path):
            self.download_error_btn.setVisible(True)
        else:
            self.download_error_btn.setVisible(False)

    def open_output_folder(self):
        folder_path = self.output_folder_path.text()
        os.system(f'explorer "{folder_path}"' if os.name == 'nt' else f'open "{folder_path}"')

    def download_error_report(self):
        error_log_path = os.path.join(os.path.expanduser("~"), "sharkDetector_error_log.txt")
        if os.path.exists(error_log_path):
            os.system(f'explorer "{error_log_path}"' if os.name == 'nt' else f'open "{error_log_path}"')
        else:
            QMessageBox.information(self, "No Error Report", "No error report found.")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = SharkDetectorApp()
    ex.show()
    sys.exit(app.exec_())
