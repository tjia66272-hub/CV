"""Compare face detection on one image before and after synthetic darkening."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = ROOT / 'weights' / 'face_detection_yunet_2023mar.onnx'
_ZERODCE_CACHE = None


def load_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode image: {path}')
    return image


def save_png(path, image):
    ok, buffer = cv2.imencode('.png', image)
    if not ok:
        raise RuntimeError(f'Cannot encode image: {path}')
    buffer.tofile(path)


def gamma_correct(image, exponent=0.45):
    lut = np.rint(255 * (np.arange(256) / 255) ** exponent).astype(np.uint8)
    return cv2.LUT(image, lut)


def clahe_luminance(image, clip_limit=2.0, tile_size=8):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_size, tile_size))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def single_scale_retinex(image, sigma=24):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = lab[:, :, 0].astype(np.float32)
    estimated_illumination = cv2.GaussianBlur(light, (0, 0), sigma)
    reflectance = np.log1p(light) - np.log1p(estimated_illumination)
    low, high = np.percentile(reflectance, [1, 99])
    if high - low < 1e-6:
        return image.copy()
    lab[:, :, 0] = np.rint(255 * np.clip((reflectance - low) / (high - low), 0, 1)).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def zero_dce_enhance(image):
    global _ZERODCE_CACHE
    if _ZERODCE_CACHE is None:
        from iaf_core import ZeroDCEEnhancer
        _ZERODCE_CACHE = ZeroDCEEnhancer()
    return _ZERODCE_CACHE.enhance(image)


ENHANCEMENTS = {
    'None': lambda image: image,
    'Gamma': gamma_correct,
    'CLAHE': clahe_luminance,
    'Retinex': single_scale_retinex,
    'ZeroDCE': zero_dce_enhance,
}


class YuNet:
    def __init__(self, model_path, score_threshold):
        if not model_path.is_file():
            raise FileNotFoundError(f'YuNet weights not found: {model_path}')
        with tempfile.TemporaryDirectory(prefix='cv_yunet_') as td:
            tmp = Path(td) / 'yunet.onnx'
            shutil.copyfile(model_path, tmp)
            self.detector = cv2.FaceDetectorYN.create(str(tmp), '', (320, 320), score_threshold, 0.3, 5000)

    def detect(self, image):
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        return [] if faces is None else [
            {'xywh': [float(value) for value in face[:4]], 'score': float(face[-1])}
            for face in sorted(faces, key=lambda candidate: float(candidate[-1]), reverse=True)
        ]


class Haar:
    def __init__(self, min_neighbors=5, with_scores=False):
        model_path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(str(model_path))
        if self.detector.empty():
            raise FileNotFoundError(f'OpenCV Haar model not found: {model_path}')
        self.min_neighbors = min_neighbors
        self.with_scores = with_scores

    def detect(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if self.with_scores:
            faces, _, weights = self.detector.detectMultiScale3(
                gray, scaleFactor=1.1, minNeighbors=self.min_neighbors,
                minSize=(24, 24), outputRejectLevels=True,
            )
            if len(faces) == 0:
                return []
            items = [
                {'xywh': [int(value) for value in box], 'score': float(w)}
                for box, w in zip(faces, weights)
            ]
            items.sort(key=lambda item: item['score'], reverse=True)
            return items
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=self.min_neighbors,
                                               minSize=(24, 24))
        return [{'xywh': [int(value) for value in box], 'score': None} for box in faces]
