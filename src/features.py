"""Feature extraction shared by the image and video pipelines.

Pipeline: grayscale -> Canny edge detection -> HOG descriptor -> FFT magnitude.
The FFT step turns the (shift-sensitive) HOG descriptor into a representation
that is more robust to small translations in how a pose is framed.
"""
from typing import Optional

import cv2
import numpy as np
from scipy.fft import fft

FRAME_SIZE = (128, 128)
VALID_LABELS = ("walking", "standing", "sitting", "running")


def label_from_filename(name: str) -> Optional[str]:
    """Return the motion label implied by a filename, or None if none is found.

    Matching is case-insensitive and looks for one of VALID_LABELS as a
    substring, e.g. "person1_Walking_02.mp4" -> "Walking".
    """
    lower = name.lower()
    for label in VALID_LABELS:
        if label in lower:
            return label.capitalize()
    return None


def detect_edges(image: np.ndarray) -> np.ndarray:
    """Canny edge map of a BGR image, used to isolate the subject's outline."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Canny(gray, 100, 200)


def extract_hog_features(image: np.ndarray) -> np.ndarray:
    """HOG descriptor of a (typically edge-detected) image."""
    hog = cv2.HOGDescriptor()
    features = hog.compute(image)
    return features.flatten() if features is not None else np.array([])


def compute_fft(features: np.ndarray) -> np.ndarray:
    """Magnitude of the FFT of a 1D feature vector."""
    return np.abs(fft(features))


def extract_features(frame: np.ndarray) -> np.ndarray:
    """Full pipeline for one BGR frame/image: resize -> edges -> HOG -> FFT.

    Returns an empty array if no HOG features could be extracted (e.g. a
    corrupt or all-black frame).
    """
    frame = cv2.resize(frame, FRAME_SIZE)
    edges = detect_edges(frame)
    hog_features = extract_hog_features(edges)
    if hog_features.size == 0:
        return hog_features
    return compute_fft(hog_features)
