# process_video.py
import os
import cv2
import torch
import json
import pandas as pd
import sys

from pathlib import Path
from datetime import timedelta
from ultralytics import YOLO
import torchvision.transforms as T
import torch.nn as nn
import torchvision.models as models


def resource_path(relative_path: str) -> str:
    try:
        base_path = sys._MEIPASS
    except AttributeError:
        base_path = os.path.abspath('.')
    return os.path.join(base_path, relative_path)


class MultiHeadClassifier(nn.Module):
    def __init__(self, n_orders: int, n_families: int, n_genera: int, n_species: int):
        super().__init__()
        base = models.mobilenet_v2(pretrained=False)
        self.backbone = base.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        in_features = base.last_channel

        self.head_order   = nn.Linear(in_features, n_orders)
        self.head_family  = nn.Linear(in_features, n_families)
        self.head_genus   = nn.Linear(in_features, n_genera)
        self.head_species = nn.Linear(in_features, n_species)

    def forward(self, x):
        x = self.backbone(x)
        x = self.pool(x).view(x.size(0), -1)
        return {
            'order':   self.head_order(x),
            'family':  self.head_family(x),
            'genus':   self.head_genus(x),
            'species': self.head_species(x)
        }


def process_video(video_path: str,
                  confidence_threshold: float = 0.25,
                  output_folder: str = None,
                  produce_crops: bool = False,
                  fps_rate: int = 1,
                  detection_width: int = 640,
                  progress_callback=None,
                  draw_boxes: bool = True,
                  use_gpu: bool = False,
                  classify_taxonomy: bool = False):
    """
    Detects sharks using downscaled frames (pyramid detection), optionally crops,
    classifies species, and writes annotations CSV with:
    [frame_name, crop_name, confidence, x_min, y_min, x_max, y_max, timestamp, species, joint_score]

    - detection_width: width to downscale frames for detection speed.
    """
    device = 'cuda' if (use_gpu and torch.cuda.is_available()) else 'cpu'

    # YOLO detector
    DETECTOR_PATH = resource_path('model/sharktrack.pt')
    yolo_model = YOLO(DETECTOR_PATH).to(device)

    # Taxonomy classification setup
    if classify_taxonomy:
        labels_path = resource_path('model/flat_label.json')
        with open(labels_path, 'r') as f:
            flat_labels = json.load(f)
        FLAT_MODEL_PATH = resource_path('model/flat_model.pt')
        try:
            tmp = torch.jit.load(FLAT_MODEL_PATH, map_location=device)
        except RuntimeError:
            tmp = torch.load(FLAT_MODEL_PATH, map_location=device)
        if isinstance(tmp, torch.jit.ScriptModule):
            flat_model = tmp
        else:
            flat_model = MultiHeadClassifier(
                len(flat_labels['order']),
                len(flat_labels['family']),
                len(flat_labels['genus']),
                len(flat_labels['species'])
            )
            flat_model.load_state_dict(tmp)
        flat_model.to(device).eval()
        preprocess = T.Compose([
            T.ToPILImage(),
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
        ])
        tree_path = resource_path('model/taxonomy_tree.json')
        with open(tree_path, 'r') as tf:
            tree_list = json.load(tf)
        tax_dict = {
            o['order']: {
                f['family']: {g['genus']: set(g['species']) for g in f['genera']}
                for f in o['families']
            }
            for o in tree_list
        }

    # output setup
    video_name = Path(video_path).stem
    if output_folder is None:
        output_folder = os.path.expanduser('~/SharkByte/output')
    output_dir = os.path.join(output_folder, video_name)
    frames_dir = os.path.join(output_dir, 'frames')
    crops_dir = os.path.join(output_dir, 'crops')
    neg_dir = os.path.join(output_dir, 'neg')
    annotations_path = os.path.join(output_dir, f'{video_name}_annotations.csv')
    os.makedirs(frames_dir, exist_ok=True)
    # os.makedirs(neg_dir, exist_ok=True)
    if produce_crops:
        os.makedirs(crops_dir, exist_ok=True)

    # video capture
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_interval = max(1, int(fps / fps_rate))  # supports fractional fps

    annotations = []
    cols = [
        'frame_name', 'crop_name', 'confidence',
        'x_min', 'y_min', 'x_max', 'y_max',
        'timestamp', 'species', 'joint_score'
    ]

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % frame_interval != 0:
            frame_idx += 1
            continue

        # Original frame dimensions
        h_orig, w_orig = frame.shape[:2]
        # Compute downscale
        scale = min(1.0, detection_width / float(w_orig))
        w_det, h_det = int(w_orig * scale), int(h_orig * scale)
        # Resize for detection
        det_frame = cv2.resize(frame, (w_det, h_det))
        img_det = cv2.cvtColor(det_frame, cv2.COLOR_BGR2RGB)

        # Run detection on downscaled frame
        results = yolo_model.predict(img_det, device=device)
        dets = results[0].boxes.data.cpu().numpy()

        frame_name = f'{video_name}_frame_{frame_idx}.jpg'
        timestamp_str = str(timedelta(seconds=int(frame_idx / fps)))
        frame_has_detections = False

        for det in dets:
            x1, y1, x2, y2, conf_score, _ = det
            if conf_score < confidence_threshold:
                continue
            frame_has_detections = True
            # Map back to original coordinates
            x_min = int(x1 / scale)
            y_min = int(y1 / scale)
            x_max = int(x2 / scale)
            y_max = int(y2 / scale)
            # Clamp
            x_min, y_min = max(0, x_min), max(0, y_min)
            x_max, y_max = min(w_orig, x_max), min(h_orig, y_max)

            # Draw boxes on original frame
            if draw_boxes:
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0,255,0), 2)
                cv2.putText(frame, f'Shark: {conf_score:.2f}',
                            (x_min, y_min-10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0,255,0), 2)

            # Extract crop for classification
            crop = frame[y_min:y_max, x_min:x_max]
            crop_name = 'N/A'
            if produce_crops and crop.size > 0:
                crop_name = f'{video_name}_crop_{frame_idx}_{x_min}_{y_min}.jpg'
                cv2.imwrite(os.path.join(crops_dir, crop_name), crop)

            joint_score = 0.0
            species_label = ''

            if classify_taxonomy and crop.size > 0:
                try:
                    img_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    tensor_in = preprocess(img_crop).unsqueeze(0).to(device)
                    with torch.no_grad():
                        out = flat_model(tensor_in)
                        # compute probabilities & hierarchical filtering
                        p_o = torch.softmax(out['order'], dim=1)
                        p_f = torch.softmax(out['family'], dim=1)
                        p_g = torch.softmax(out['genus'], dim=1)
                        p_s = torch.softmax(out['species'], dim=1)
                        # order
                        o_conf, o_idx = p_o.max(dim=1)
                        o_lbl = flat_labels['order'][int(o_idx)]
                        # family
                        orig_f_conf, orig_f_idx = p_f.max(dim=1)
                        fams = tax_dict.get(o_lbl, {})
                        p_filt_f = p_f.clone()
                        for i, fam in enumerate(flat_labels['family']):
                            if fam not in fams:
                                p_filt_f[0,i] = 0.0
                        if p_filt_f.sum()>0:
                            p_filt_f /= p_filt_f.sum()
                            f_conf, f_idx = p_filt_f.max(dim=1)
                        else:
                            f_conf, f_idx = orig_f_conf, orig_f_idx
                        # genus
                        orig_g_conf, orig_g_idx = p_g.max(dim=1)
                        gens = fams.get(flat_labels['family'][int(f_idx)], {})
                        p_filt_g = p_g.clone()
                        for i, gen in enumerate(flat_labels['genus']):
                            if gen not in gens:
                                p_filt_g[0,i] = 0.0
                        if p_filt_g.sum()>0:
                            p_filt_g /= p_filt_g.sum()
                            g_conf, g_idx = p_filt_g.max(dim=1)
                        else:
                            g_conf, g_idx = orig_g_conf, orig_g_idx
                        # species
                        orig_s_conf, orig_s_idx = p_s.max(dim=1)
                        specs = gens.get(flat_labels['genus'][int(g_idx)], set())
                        p_filt_s = p_s.clone()
                        for i, sp in enumerate(flat_labels['species']):
                            if sp not in specs:
                                p_filt_s[0,i] = 0.0
                        if p_filt_s.sum()>0:
                            p_filt_s /= p_filt_s.sum()
                            s_conf, s_idx = p_filt_s.max(dim=1)
                        else:
                            s_conf, s_idx = orig_s_conf, orig_s_idx
                        species_label = flat_labels['species'][int(s_idx)]
                        joint_score = float(o_conf * f_conf * g_conf * s_conf)
                except Exception as tax_e:
                    joint_score = 0.0
                    print(f"[TaxonomyWarning] {tax_e}", file=sys.stderr)

            annotations.append([
                frame_name,
                crop_name,
                float(conf_score),
                x_min, y_min, x_max, y_max,
                timestamp_str,
                species_label,
                joint_score
            ])

        if frame_has_detections:
            cv2.imwrite(os.path.join(frames_dir, frame_name), frame)
        # else:
        #     cv2.imwrite(os.path.join(neg_dir, frame_name), frame)
        frame_idx += 1
        if progress_callback:
            progress_callback(int(100 * frame_idx / total_frames))

    cap.release()

    os.makedirs(os.path.dirname(annotations_path), exist_ok=True)
    df = pd.DataFrame(annotations, columns=cols)
    df.to_csv(annotations_path, index=False)


if __name__ == "__main__":
    if len(sys.argv) not in [2, 3]:
        print("Usage: python process_video.py <video_path> [confidence_threshold]")
    else:
        video = sys.argv[1]
        thr   = float(sys.argv[2]) if len(sys.argv)==3 else 0.25
        process_video(video, confidence_threshold=thr)