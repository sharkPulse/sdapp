#!/usr/bin/env python3
import sys
import os
import importlib.util
import pandas as pd
import zipfile
import requests

from PyQt5.QtCore    import QTimer
from PyQt5.QtWidgets import QApplication, QMainWindow
from PyQt5.QtGui     import QGuiApplication

from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QFileDialog, QSlider, QCheckBox, QProgressBar, QGroupBox,
    QLineEdit, QMessageBox, QFormLayout, QCompleter
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread
from PyQt5.QtGui import QPixmap, QMovie

import torch

VERSION = "0.0.6"

class VideoProcessingThread(QThread):
    progress_signal = pyqtSignal(int)

    def __init__(
        self,
        video_path: str,
        threshold: float,
        output_folder: str,
        produce_crops: bool,
        fps_rate: float,
        use_gpu: bool,
        draw_boxes: bool,
        classify_taxonomy: bool,
        meta_species: str = '',
        meta_location: str = '',
        meta_lat: str = '',
        meta_lon: str = '',
        meta_source: str = '',
        meta_notes: str = ''
    ):
        super().__init__()
        self.video_path = video_path
        self.threshold = threshold
        self.output_folder = output_folder
        self.produce_crops = produce_crops
        self.fps_rate = fps_rate
        self.use_gpu = use_gpu
        self.draw_boxes = draw_boxes
        self.classify_taxonomy = classify_taxonomy
        self.meta_species = meta_species
        self.meta_location = meta_location
        self.meta_lat = meta_lat
        self.meta_lon = meta_lon
        self.meta_source = meta_source
        self.meta_notes = meta_notes

    def run(self):
        try:
            if hasattr(sys, '_MEIPASS'):
                pv = os.path.join(sys._MEIPASS, 'scripts', 'process_video.py')
            else:
                pv = os.path.join(os.path.dirname(__file__), 'scripts', 'process_video.py')

            spec = importlib.util.spec_from_file_location("process_video", pv)
            process_video = importlib.util.module_from_spec(spec)
            sys.modules["process_video"] = process_video
            spec.loader.exec_module(process_video)

            process_video.process_video(
                video_path=self.video_path,
                confidence_threshold=self.threshold,
                output_folder=self.output_folder,
                produce_crops=self.produce_crops,
                fps_rate=self.fps_rate,
                progress_callback=self.update_progress,
                draw_boxes=self.draw_boxes,
                use_gpu=self.use_gpu,
                classify_taxonomy=self.classify_taxonomy
            )

            base = os.path.splitext(os.path.basename(self.video_path))[0]
            csv_dir = os.path.join(self.output_folder, base)
            csv_path = os.path.join(csv_dir, f"{base}_annotations.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                if self.meta_species:
                    df['input_species'] = self.meta_species
                if self.meta_location:
                    df['location'] = self.meta_location
                if self.meta_lat:
                    df['latitude'] = float(self.meta_lat)
                if self.meta_lon:
                    df['longitude'] = float(self.meta_lon)
                if self.meta_source:
                    df['source'] = self.meta_source
                if self.meta_notes:
                    df['notes'] = self.meta_notes
                df.to_csv(csv_path, index=False)

        except Exception as e:
            log_file = os.path.join(os.path.expanduser("~"), "SharkByte_error_log.txt")
            with open(log_file, 'a') as f:
                f.write(f"Processing error: {e}\n")

    def update_progress(self, value: int):
        self.progress_signal.emit(value)

class SharkByteApp(QWidget):
    def __init__(self):
        super().__init__()
        self.video_path = None
        self.initUI()

    def initUI(self):
        self.setWindowTitle(f'SharkByte v{VERSION}')
        self.resize(900, 600)
        self.setStyleSheet("""
            QWidget { background-color: #FFFFFF; color: #333; font-family: Sans; font-size: 13px; }
            QGroupBox { border: 1px solid #aaa; border-radius: 5px; margin-top: 10px; background-color: #dddddd; }
            QGroupBox::title { subcontrol-origin: margin; subcontrol-position: top left; padding: 0 8px; font-weight: bold; }
            QPushButton { background-color: #4CAF50; color: white; padding: 8px 16px; border: none; border-radius: 4px; font-weight: bold; }
            QPushButton:hover { background-color: #45a049; }
            QSlider::handle:horizontal { background: #4CAF50; border: 1px solid #5c5c5c; width: 16px; margin: -2px 0; border-radius: 3px; }
            QLineEdit, QLabel { padding: 4px; }
            QProgressBar { border: 2px solid #888; border-radius: 5px; text-align: center; height: 24px; }
            QProgressBar::chunk { background-color: #4CAF50; width: 20px; }
        """)

        # Logo
        self.logo_label = QLabel()
        logo_pix = QPixmap(self.resource_path('assets/SharkByte_.png'))
        self.logo_label.setPixmap(logo_pix)
        self.logo_label.setAlignment(Qt.AlignCenter)

        # Metadata group
        meta_group = QGroupBox("Add Metadata (Optional)")
        mform = QFormLayout()
        species_list = []
        try:
            tx = pd.read_csv(self.resource_path('model/taxonomy.csv'))
            species_list = tx['species_name'].dropna().unique().tolist()
        except Exception:
            pass
        self.meta_species = QLineEdit()
        self.meta_species.setMinimumWidth(300)
        completer = QCompleter(species_list)
        self.meta_species.setCompleter(completer)
        mform.addRow("Species Name:", self.meta_species)
        self.meta_location = QLineEdit(); self.meta_location.setMinimumWidth(300); self.meta_location.setPlaceholderText("e.g. Jupiter, Florida")
        mform.addRow("Location:", self.meta_location)
        self.meta_lat = QLineEdit(); self.meta_lat.setMinimumWidth(200); self.meta_lat.setPlaceholderText("e.g. 26.9383")
        mform.addRow("Latitude:", self.meta_lat)
        self.meta_lon = QLineEdit(); self.meta_lon.setMinimumWidth(200); self.meta_lon.setPlaceholderText("e.g. -80.0578")
        mform.addRow("Longitude:", self.meta_lon)
        self.meta_source = QLineEdit(); self.meta_source.setMinimumWidth(250); self.meta_source.setPlaceholderText("e.g. YouTube")
        mform.addRow("Source:", self.meta_source)
        self.meta_notes = QLineEdit(); self.meta_notes.setMinimumWidth(300); self.meta_notes.setPlaceholderText("Additional notes")
        mform.addRow("Notes:", self.meta_notes)
        meta_group.setLayout(mform)

        header = QHBoxLayout(); header.addWidget(self.logo_label); header.addWidget(meta_group)
        outer = QVBoxLayout(); outer.setContentsMargins(20,20,20,20); outer.setSpacing(15); outer.addLayout(header)

        self.label = QLabel(''); self.label.setAlignment(Qt.AlignCenter)
        outer.addWidget(self.label)
        self.progress_bar = QProgressBar(); self.progress_bar.setValue(0)
        outer.addWidget(self.progress_bar)

        video_group = QGroupBox("Video Selection")
        vid_layout = QVBoxLayout()
        self.video_input = QLineEdit("Upload a video"); self.video_input.setReadOnly(True); self.video_input.setMinimumWidth(300)
        btn_vid = QPushButton("Select Video"); btn_vid.clicked.connect(self.select_video)
        vid_layout.addWidget(self.video_input); vid_layout.addWidget(btn_vid)
        video_group.setLayout(vid_layout)

        proc_group = QGroupBox("Processing Settings")
        proc_layout = QVBoxLayout()
        self.threshold_label = QLabel("Detection Threshold: 0.50")
        self.threshold_slider = QSlider(Qt.Horizontal); self.threshold_slider.setRange(1,100); self.threshold_slider.setValue(50); self.threshold_slider.valueChanged.connect(self.update_threshold)
        proc_layout.addWidget(self.threshold_label); proc_layout.addWidget(self.threshold_slider)
        self.fps_label = QLabel("Processing FPS Rate: 5.0")
        self.fps_slider = QSlider(Qt.Horizontal); self.fps_slider.setRange(1,300); self.fps_slider.setValue(10); self.fps_slider.valueChanged.connect(self.update_fps)
        proc_layout.addWidget(self.fps_label); proc_layout.addWidget(self.fps_slider)
        out_h = QHBoxLayout()
        self.output_folder_path = QLineEdit(os.path.join(os.path.expanduser("~"), "SharkByte", "output")); self.output_folder_path.setMinimumWidth(300)
        btn_out = QPushButton("Select Folder"); btn_out.clicked.connect(self.select_output_folder)
        out_h.addWidget(self.output_folder_path); out_h.addWidget(btn_out)
        proc_layout.addLayout(out_h); proc_group.setLayout(proc_layout)

        opts_group = QGroupBox("Options")
        opts_layout = QVBoxLayout()
        self.crop_checkbox = QCheckBox("Download Cropped Images")
        self.box_checkbox = QCheckBox("Download Bounding Boxes")
        self.gpu_checkbox = QCheckBox("Use GPU")
        self.taxonomy_checkbox = QCheckBox("Classify Species")
        for cb in (self.crop_checkbox, self.box_checkbox, self.gpu_checkbox, self.taxonomy_checkbox):
            opts_layout.addWidget(cb)
        opts_group.setLayout(opts_layout)

        cols = QHBoxLayout(); cols.setSpacing(30)
        cols.addWidget(video_group,1); cols.addWidget(proc_group,2); cols.addWidget(opts_group,1)
        outer.addLayout(cols)

        run_btn = QPushButton("Run Detection"); run_btn.setFixedHeight(40); run_btn.clicked.connect(self.run_detection)
        btn_row = QHBoxLayout(); btn_row.addStretch(); btn_row.addWidget(run_btn); btn_row.addStretch()
        outer.addLayout(btn_row)

        # Post-processing buttons
        post_row = QHBoxLayout(); post_row.addStretch()
        self.open_folder_btn = QPushButton("Open Output Folder"); self.open_folder_btn.clicked.connect(self.open_output_folder); self.open_folder_btn.setVisible(False)
        post_row.addWidget(self.open_folder_btn)
        self.download_error_btn = QPushButton("Download Error Log"); self.download_error_btn.clicked.connect(self.download_error_report); self.download_error_btn.setVisible(False)
        post_row.addWidget(self.download_error_btn)
        self.zip_output_btn = QPushButton("Zip Output Folder"); self.zip_output_btn.clicked.connect(self.zip_output_folder); self.zip_output_btn.setVisible(False)
        post_row.addWidget(self.zip_output_btn)
        post_row.addStretch()
        outer.addLayout(post_row)

        # Upload username + upload zip button
        upload_row = QHBoxLayout(); upload_row.addStretch()

        self.username_input = QLineEdit()
        self.username_input.setMinimumWidth(200)
        self.username_input.setPlaceholderText("Username (min 6 chars)")

        self.password_input = QLineEdit()
        self.password_input.setMinimumWidth(200)
        self.password_input.setPlaceholderText("Password")
        self.password_input.setEchoMode(QLineEdit.Password)  # hide input characters

        upload_row.addWidget(self.username_input)
        upload_row.addWidget(self.password_input)

        self.upload_zip_btn = QPushButton("Upload Zip to Server")
        self.upload_zip_btn.clicked.connect(self.upload_zip_to_server)
        upload_row.addWidget(self.upload_zip_btn)

        upload_row.addStretch()
        outer.addLayout(upload_row)


        self.setLayout(outer)

    def resource_path(self, relative_path: str) -> str:
        try: base_path = sys._MEIPASS
        except AttributeError: base_path = os.path.abspath('.')
        return os.path.join(base_path, relative_path)

    def select_video(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Select Video', '', 'MP4 files (*.mp4)')
        if fname: self.video_input.setText(fname); self.video_path = fname

    def select_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Select Output Folder')
        if folder: self.output_folder_path.setText(folder)

    def update_threshold(self, value): thr = value/100; self.threshold_label.setText(f'Detection Threshold: {thr:.2f}')
    def update_fps(self, value): fps = value/10.0; self.fps_label.setText(f'Processing FPS Rate: {fps:.1f}')

    def run_detection(self):
        if not self.video_path:
            QMessageBox.critical(self, "Error", "Please select a video before running detection."); return
        self.label.setText('Processing...'); self.progress_bar.setValue(0)
        self.open_folder_btn.setVisible(False); self.download_error_btn.setVisible(False); self.zip_output_btn.setVisible(False); self.upload_zip_btn.setVisible(False)
        gif = QMovie(self.resource_path('assets/sp_pulse.gif')); self.logo_label.setMovie(gif); gif.start(); self.movie = gif
        use_gpu = self.gpu_checkbox.isChecked() and torch.cuda.is_available()
        if self.gpu_checkbox.isChecked() and not use_gpu:
            QMessageBox.warning(self, "GPU Not Found", "No GPU available. Processing on CPU.")
        self.thread = VideoProcessingThread(
            video_path=self.video_path, threshold=self.threshold_slider.value()/100,
            output_folder=self.output_folder_path.text(), produce_crops=self.crop_checkbox.isChecked(),
            fps_rate=self.fps_slider.value()/10.0, use_gpu=use_gpu, draw_boxes=self.box_checkbox.isChecked(),
            classify_taxonomy=self.taxonomy_checkbox.isChecked(),
            meta_species=self.meta_species.text(), meta_location=self.meta_location.text(),
            meta_lat=self.meta_lat.text(), meta_lon=self.meta_lon.text(),
            meta_source=self.meta_source.text(), meta_notes=self.meta_notes.text()
        )
        self.thread.progress_signal.connect(self.progress_bar.setValue)
        self.thread.finished.connect(self.on_processing_complete)
        self.thread.start()

    def on_processing_complete(self):
        self.progress_bar.setValue(100)
        self.label.setText('Processing Complete! Check the output folder.')
        self.open_folder_btn.setVisible(True); self.zip_output_btn.setVisible(True); self.upload_zip_btn.setVisible(True)
        if hasattr(self, 'movie'): self.movie.stop()
        pix = QPixmap(self.resource_path('assets/SharkByte_.png')); self.logo_label.setPixmap(pix)
        log = os.path.join(os.path.expanduser('~'), 'SharkByte_error_log.txt')
        if os.path.exists(log) and os.path.getsize(log) > 0: self.download_error_btn.setVisible(True)
        else: self.download_error_btn.setVisible(False)

    def open_output_folder(self):
        p = self.output_folder_path.text()
        if os.name == 'nt': os.startfile(p)
        else: os.system(f'open "{p}"')

    def download_error_report(self):
        log = os.path.join(os.path.expanduser('~'), 'SharkByte_error_log.txt')
        if os.path.exists(log):
            if os.name == 'nt': os.startfile(log)
            else: os.system(f'open "{log}"')
        else: QMessageBox.information(self, "No Error Report", "No error report found.")

    def zip_output_folder(self):
        video_name = os.path.splitext(os.path.basename(self.video_path))[0]
        output_dir = os.path.join(self.output_folder_path.text(), video_name)
        zip_path = os.path.join(self.output_folder_path.text(), f"{video_name}.zip")
        try:
            with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
                for root, _, files in os.walk(output_dir):
                    for file in files:
                        full_path = os.path.join(root, file)
                        rel_path = os.path.relpath(full_path, output_dir)
                        zipf.write(full_path, os.path.join(video_name, rel_path))
            QMessageBox.information(self, "Success", f"Output zipped to: {zip_path}")
        except Exception as e:
            QMessageBox.critical(self, "Zipping Error", str(e))

    def upload_zip_to_server(self):
        username = self.username_input.text().strip()
        password = self.password_input.text().strip()

        if len(username) < 6:
            QMessageBox.critical(self, "Invalid Username", "Please enter a username with at least 6 characters before uploading.")
            return
        if not password:
            QMessageBox.critical(self, "Invalid Password", "Please enter a password before uploading.")
            return

        zip_file, _ = QFileDialog.getOpenFileName(self, 'Select Zip File', '', 'Zip Files (*.zip)')
        if not zip_file:
            return

        file_size = os.path.getsize(zip_file)
        if file_size > 1_000_000_000:
            QMessageBox.critical(self, "File Too Large", "The selected zip file exceeds 1 GB. Please select a smaller file.")
            return

        try:
            with open(zip_file, 'rb') as f:
                files = {'file': (os.path.basename(zip_file), f, 'application/zip')}
                data = {'username': username, 'password': password}
                response = requests.post('http://sharkpulse.cnre.vt.edu/upload_byte', files=files, data=data)
            if response.status_code == 200:
                QMessageBox.information(self, "Upload Successful", f"Server response: {response.text}")
            else:
                QMessageBox.critical(self, "Upload Failed", f"Status {response.status_code}: {response.text}")
        except Exception as e:
            QMessageBox.critical(self, "Upload Error", str(e))

    def save_ui_screenshot(self, path="SharkByte_UI.png"):
        # grab only the widget’s client area (no decorations or shadows)
        pixmap = self.grab()
        # if you’re on a Retina/HiDPI screen, preserve scaling
        pixmap.setDevicePixelRatio(self.devicePixelRatioF())
        pixmap.save(path, 'PNG')
        print(f"Saved UI screenshot (no shadows) to {path}")

if __name__ == '__main__':
    app = QApplication(sys.argv)
    ex = SharkByteApp()
    ex.show()

    # wait 500 ms for the UI to paint, then snap and quit
    QTimer.singleShot(63500, lambda: (
        ex.save_ui_screenshot("SharkByte_UI.png"),
        app.quit()
    ))

    sys.exit(app.exec_())
