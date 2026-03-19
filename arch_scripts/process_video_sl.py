
import os
import cv2
import torch
import pandas as pd
import numpy as np
import sys
from pathlib import Path
from datetime import timedelta
from ultralytics import YOLO


def resource_path(relative_path):
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path)


def process_video(video_path: str, confidence_threshold=0.25, output_folder=None,
                  produce_crops=False, fps_rate=1, progress_callback=None, draw_boxes=True, use_gpu=False):

    # Set device
    device = 'cuda' if use_gpu and torch.cuda.is_available() else 'cpu'

    # Load model onto selected device
    MODEL_PATH = resource_path('model/sharktrack.pt')
    model = YOLO(MODEL_PATH).to(device)

    # Define output directories
    video_name = Path(video_path).stem
    if output_folder is None:
        output_folder = os.path.expanduser('~/SharkByte/output')
    output_dir = os.path.join(output_folder, video_name)
    frames_dir = os.path.join(output_dir, 'frames')
    crops_dir = os.path.join(output_dir, 'crops')
    annotations_path = os.path.join(output_dir, f'{video_name}_annotations.csv')

    os.makedirs(frames_dir, exist_ok=True)
    if produce_crops:
        os.makedirs(crops_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps / fps_rate))
    frame_idx = 0
    annotations = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        frame_name = f'{video_name}_frame_{frame_idx}.jpg'
        timestamp_seconds = frame_idx / fps
        timestamp_str = str(timedelta(seconds=int(timestamp_seconds)))

        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        results = model.predict(img, device=device)
        detections = results[0].boxes.data.cpu().numpy()

        frame_has_detections = False

        for detection in detections:
            x_min, y_min, x_max, y_max, confidence, class_id = detection
            if confidence < confidence_threshold:
                continue

            frame_has_detections = True
            x_min, y_min, x_max, y_max = map(int, [x_min, y_min, x_max, y_max])

            if draw_boxes:
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                label = f'Shark: {confidence:.2f}'
                cv2.putText(frame, label, (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            crop_name = 'N/A'
            if produce_crops:
                crop = frame[y_min:y_max, x_min:x_max]
                crop_name = f'{video_name}_crop_{frame_idx}_{x_min}_{y_min}.jpg'
                crop_path = os.path.join(crops_dir, crop_name)
                cv2.imwrite(crop_path, crop)

            annotations.append([
                frame_name, crop_name, confidence, x_min, y_min, x_max, y_max, timestamp_str
            ])

        if frame_has_detections:
            frame_path = os.path.join(frames_dir, frame_name)
            cv2.imwrite(frame_path, frame)

        frame_idx += 1

        if progress_callback:
            progress = int(100 * frame_idx / total_frames)
            progress_callback(progress)

    cap.release()

    annotations_df = pd.DataFrame(annotations, columns=[
        'frame_name', 'crop_name', 'confidence', 'x_min', 'y_min', 'x_max', 'y_max', 'timestamp'
    ])
    annotations_df.to_csv(annotations_path, index=False)


if __name__ == "__main__":
    if len(sys.argv) not in [2, 3]:
        print("Usage: python process_video.py <video_path> [confidence_threshold]")
    else:
        video_path = sys.argv[1]
        confidence_threshold = float(sys.argv[2]) if len(sys.argv) == 3 else 0.25
        process_video(video_path, confidence_threshold)
