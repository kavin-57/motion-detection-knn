"""Load labeled motion-pattern training data from a folder of images or videos."""
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from .features import extract_features, label_from_filename


def load_from_images(image_folder: str) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) from a folder of images whose filenames carry a motion label."""
    X, y = [], []
    folder = Path(image_folder)
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        label = label_from_filename(path.name)
        if label is None:
            print(f"Skipping {path.name}: no recognized motion label in filename")
            continue

        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipping {path.name}: could not read image")
            continue

        features = extract_features(image)
        if features.size == 0:
            print(f"Skipping {path.name}: no HOG features extracted")
            continue

        X.append(features)
        y.append(label)

    return np.array(X), np.array(y)


def load_from_videos(video_folder: str, frame_stride: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) from a folder of videos whose filenames carry a motion label.

    Each sampled frame becomes one training example, labeled with its source
    video's motion label. frame_stride > 1 subsamples frames to cut down on
    near-duplicate, highly correlated examples from a single clip.
    """
    X, y = [], []
    folder = Path(video_folder)
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        label = label_from_filename(path.name)
        if label is None:
            print(f"Skipping {path.name}: no recognized motion label in filename")
            continue

        cap = cv2.VideoCapture(str(path))
        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % frame_stride == 0:
                    features = extract_features(frame)
                    if features.size > 0:
                        X.append(features)
                        y.append(label)
                frame_index += 1
        finally:
            cap.release()

    return np.array(X), np.array(y)
