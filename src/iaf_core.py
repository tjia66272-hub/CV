"""Core inference modules for trained Zero-DCE++, Illumination Router, Face Rescorer CNN, ResNet10-SSD, and IAF-YuNet.

Runs completely offline using OpenCV DNN and NumPy (no PyTorch required at inference time).
"""

import json
import math
from pathlib import Path
import shutil
import tempfile

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
WEIGHTS_DIR = ROOT / 'weights'
DEFAULT_ZERODCE_ONNX = WEIGHTS_DIR / 'zero_dce_wider.onnx'
DEFAULT_RESCORER_ONNX = WEIGHTS_DIR / 'face_rescorer_cnn.onnx'
DEFAULT_ROUTER_JSON = WEIGHTS_DIR / 'illum_router.json'
DEFAULT_FUSION_JSON = WEIGHTS_DIR / 'iaf_fusion.json'
DEFAULT_SSD_PROTO = WEIGHTS_DIR / 'deploy.prototxt'
DEFAULT_SSD_MODEL = WEIGHTS_DIR / 'res10_300x300_ssd_iter_140000.caffemodel'

ILLUM_CLASSES = ('normal', 'low_light', 'backlight', 'glare', 'uneven')
ILLUM_LABELS_ZH = {
    'normal': '正常光照',
    'low_light': '低照度',
    'backlight': '逆光',
    'glare': '局部强光/过曝',
    'uneven': '光照不均',
}


def _read_net_onnx(onnx_path: Path):
    """Load ONNX via an ASCII temporary copy so Windows Unicode paths work in OpenCV 4.10-4.13+."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f'ONNX weights not found: {onnx_path}')
    with tempfile.TemporaryDirectory(prefix='cv_onnx_') as td:
        tmp = Path(td) / 'model.onnx'
        shutil.copyfile(onnx_path, tmp)
        return cv2.dnn.readNetFromONNX(str(tmp))


def _read_net_caffe(proto_path: Path, model_path: Path):
    if not proto_path.is_file() or not model_path.is_file():
        raise FileNotFoundError(f'Caffe SSD weights not found: {proto_path}, {model_path}')
    with tempfile.TemporaryDirectory(prefix='cv_caffe_') as td:
        p_tmp = Path(td) / 'deploy.prototxt'
        m_tmp = Path(td) / 'weights.caffemodel'
        shutil.copyfile(proto_path, p_tmp)
        shutil.copyfile(model_path, m_tmp)
        return cv2.dnn.readNetFromCaffe(str(p_tmp), str(m_tmp))


def extract_illum_features(bgr: np.ndarray) -> np.ndarray:
    """Extract 16 interpretable photometric descriptors for illumination classification."""
    h, w = bgr.shape[:2]
    scale = min(1.0, 256.0 / max(h, w))
    small = cv2.resize(bgr, (max(16, round(w * scale)), max(16, round(h * scale))),
                       interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    L = lab[:, :, 0].astype(np.float32) / 255.0
    S = hsv[:, :, 1].astype(np.float32) / 255.0
    V = hsv[:, :, 2].astype(np.float32) / 255.0

    sh, sw = L.shape
    p05, p25, p50, p75, p95 = np.percentile(L, [5, 25, 50, 75, 95])
    dark_ratio = float(np.mean(L < 0.20))
    very_dark_ratio = float(np.mean(L < 0.12))
    bright_ratio = float(np.mean(V > 0.94))
    sat_clip_ratio = float(np.mean(np.max(small, axis=2) >= 250))
    bimodal_contrast = float(p95 - p05)

    y0, y1 = sh // 4, max(sh // 4 + 1, (3 * sh) // 4)
    x0, x1 = sw // 4, max(sw // 4 + 1, (3 * sw) // 4)
    center_mean = float(np.mean(L[y0:y1, x0:x1]))
    border_mask = np.ones((sh, sw), dtype=bool)
    border_mask[y0:y1, x0:x1] = False
    border_mean = float(np.mean(L[border_mask])) if np.any(border_mask) else center_mean
    center_vs_border = center_mean - border_mean

    mid = sw // 2
    horiz_asym = float(abs(np.mean(L[:, :mid]) - np.mean(L[:, mid:])))

    grid_means = []
    for r in range(4):
        ry0, ry1 = (r * sh) // 4, max((r * sh) // 4 + 1, ((r + 1) * sh) // 4)
        for c in range(4):
            cx0, cx1 = (c * sw) // 4, max((c * sw) // 4 + 1, ((c + 1) * sw) // 4)
            grid_means.append(float(np.mean(L[ry0:ry1, cx0:cx1])))
    block_std = float(np.std(grid_means))

    return np.array([
        float(np.mean(L)), float(np.std(L)),
        float(p05), float(p25), float(p50), float(p75), float(p95),
        dark_ratio, very_dark_ratio, bright_ratio, sat_clip_ratio,
        bimodal_contrast, center_vs_border, horiz_asym, block_std, float(np.mean(S)),
    ], dtype=np.float32)


class ZeroDCEEnhancer:
    """Trained lightweight Zero-DCE++ curve enhancer running via OpenCV DNN."""

    def __init__(self, onnx_path: Path = DEFAULT_ZERODCE_ONNX, curve_size: int = 128):
        self.onnx_path = Path(onnx_path)
        self.curve_size = curve_size
        self.net = _read_net_onnx(self.onnx_path)

    def enhance(self, bgr: np.ndarray) -> np.ndarray:
        h, w = bgr.shape[:2]
        rgb_small = cv2.cvtColor(
            cv2.resize(bgr, (self.curve_size, self.curve_size), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32) / 255.0
        blob = np.transpose(rgb_small, (2, 0, 1))[None, ...].astype(np.float32)
        self.net.setInput(blob)
        curves_small = self.net.forward()[0]

        curves_hwc = np.transpose(curves_small, (1, 2, 0))
        curves_full = cv2.resize(curves_hwc, (w, h), interpolation=cv2.INTER_LINEAR)

        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        for step in range(8):
            r = curves_full[:, :, step * 3:(step + 1) * 3]
            img = img + r * (img * img - img)
        out_rgb = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


class IlluminationRouter:
    """Trained 3-layer MLP illumination classifier loaded from pure JSON weights."""

    def __init__(self, json_path: Path = DEFAULT_ROUTER_JSON):
        data = json.loads(Path(json_path).read_text(encoding='utf-8'))
        self.classes = tuple(data['classes'])
        self.mean = np.array(data['feat_mean'], dtype=np.float32)
        self.std = np.array(data['feat_std'], dtype=np.float32)
        self.layers = [
            (np.array(layer['W'], dtype=np.float32), np.array(layer['b'], dtype=np.float32))
            for layer in data['layers']
        ]

    def predict(self, bgr: np.ndarray) -> dict:
        feats = extract_illum_features(bgr)
        x = (feats - self.mean) / np.maximum(self.std, 1e-6)
        for idx, (W, b) in enumerate(self.layers):
            x = x @ W.T + b
            if idx < len(self.layers) - 1:
                x = np.maximum(0.0, x)
        logits = x - np.max(x)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        top_idx = int(np.argmax(probs))
        label = self.classes[top_idx]
        return {
            'label': label,
            'label_zh': ILLUM_LABELS_ZH.get(label, label),
            'probs': {cls: float(probs[i]) for i, cls in enumerate(self.classes)},
            'probs_vec': probs.astype(np.float32),
            'features': feats,
        }


def crop_face_patch(bgr: np.ndarray, xywh, size: int = 48, margin: float = 0.15) -> np.ndarray:
    h, w = bgr.shape[:2]
    x, y, bw, bh = [float(v) for v in xywh]
    pad_x = bw * margin
    pad_y = bh * margin
    x1 = max(0, int(math.floor(x - pad_x)))
    y1 = max(0, int(math.floor(y - pad_y)))
    x2 = min(w, int(math.ceil(x + bw + pad_x)))
    y2 = min(h, int(math.ceil(y + bh + pad_y)))
    if x2 <= x1 + 1 or y2 <= y1 + 1:
        return np.zeros((size, size, 3), dtype=np.uint8)
    patch = bgr[y1:y2, x1:x2]
    return cv2.resize(patch, (size, size), interpolation=cv2.INTER_AREA)


class FaceRescorerCNN:
    """Trained lightweight CNN face verifier/rescorer running via OpenCV DNN."""

    def __init__(self, onnx_path: Path = DEFAULT_RESCORER_ONNX, patch_size: int = 48):
        self.onnx_path = Path(onnx_path)
        self.patch_size = patch_size
        self.net = _read_net_onnx(self.onnx_path)

    def score_patches(self, bgr: np.ndarray, boxes_xywh: list) -> list:
        if not boxes_xywh:
            return []
        crops = []
        for box in boxes_xywh:
            patch = crop_face_patch(bgr, box, size=self.patch_size)
            rgb = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
            crops.append(np.transpose(rgb, (2, 0, 1)))
        blob = np.stack(crops, axis=0).astype(np.float32)
        self.net.setInput(blob)
        logits = self.net.forward().reshape(-1)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        return [float(p) for p in probs]


class ResNetSSD:
    """OpenCV DNN ResNet-10 SSD face detector (pretrained on WIDER FACE)."""

    def __init__(self, score_threshold: float = 0.50,
                 proto_path: Path = DEFAULT_SSD_PROTO,
                 model_path: Path = DEFAULT_SSD_MODEL):
        self.net = _read_net_caffe(proto_path, model_path)
        self.score_threshold = float(score_threshold)

    def detect(self, image: np.ndarray) -> list:
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
        )
        self.net.setInput(blob)
        detections = self.net.forward()
        results = []
        for i in range(detections.shape[2]):
            score = float(detections[0, 0, i, 2])
            if score < self.score_threshold:
                continue
            x1 = max(0.0, float(detections[0, 0, i, 3]) * w)
            y1 = max(0.0, float(detections[0, 0, i, 4]) * h)
            x2 = min(float(w), float(detections[0, 0, i, 5]) * w)
            y2 = min(float(h), float(detections[0, 0, i, 6]) * h)
            bw, bh = x2 - x1, y2 - y1
            if bw > 2 and bh > 2:
                results.append({'xywh': [x1, y1, bw, bh], 'score': score})
        results.sort(key=lambda item: item['score'], reverse=True)
        return results


def box_iou_xywh(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return float(inter / union) if union > 0 else 0.0


def fuse_branch_candidates(branch_dets: dict, iou_thr: float = 0.50) -> list:
    flat = []
    for branch, dets in branch_dets.items():
        for d in dets:
            flat.append((branch, d['xywh'], float(d['score'])))
    flat.sort(key=lambda item: item[2], reverse=True)

    clusters = []
    for branch, box, score in flat:
        best_idx = -1
        best_iou = iou_thr
        for ci, cl in enumerate(clusters):
            ov = box_iou_xywh(box, cl['fused_xywh'])
            if ov >= best_iou:
                best_iou = ov
                best_idx = ci
        if best_idx < 0:
            clusters.append({
                'items': [(branch, box, score)],
                'scores': {branch: score},
                'fused_xywh': list(box),
            })
        else:
            cl = clusters[best_idx]
            cl['items'].append((branch, box, score))
            cl['scores'][branch] = max(cl['scores'].get(branch, 0.0), score)
            w_sum = sum(it[2] for it in cl['items'])
            cl['fused_xywh'] = [
                sum(it[1][k] * it[2] for it in cl['items']) / w_sum for k in range(4)
            ]
    return clusters


class IAFYuNet:
    """Illumination-Aware Adaptive Fusion + Selective Residual CNN Verification built on YuNet + CLAHE + Zero-DCE++."""

    def __init__(self, yunet_cls, weights_path: Path, score_threshold: float = 0.70,
                 clahe_fn=None,
                 zerodce_onnx: Path = DEFAULT_ZERODCE_ONNX,
                 rescorer_onnx: Path = DEFAULT_RESCORER_ONNX,
                 router_json: Path = DEFAULT_ROUTER_JSON,
                 fusion_json: Path = DEFAULT_FUSION_JSON,
                 candidate_threshold: float = 0.02,
                 use_rescorer: bool = True,
                 use_zerodce: bool = True,
                 use_router_gating: bool = True):
        self.base_detector = yunet_cls(weights_path, candidate_threshold)
        self.score_threshold = float(score_threshold)
        self.clahe_fn = clahe_fn
        self.zerodce = ZeroDCEEnhancer(zerodce_onnx) if use_zerodce else None
        self.rescorer = FaceRescorerCNN(rescorer_onnx) if use_rescorer else None
        self.router = IlluminationRouter(router_json)
        self.use_router_gating = use_router_gating
        cfg = json.loads(Path(fusion_json).read_text(encoding='utf-8')) if Path(fusion_json).is_file() else {}
        self.beta_boost = float(cfg.get('beta_boost', 0.35))
        self.enh_only_discount = float(cfg.get('enh_only_discount', 0.90))
        self.alpha_cnn = float(cfg.get('alpha_cnn', 0.30))
        self.cnn_min_size = float(cfg.get('cnn_min_size', 20.0))
        self.last_diagnosis = None

    def detect_with_info(self, image: np.ndarray):
        diag = self.router.predict(image)
        p_glare = diag['probs'].get('glare', 0.0)
        p_dark = diag['probs'].get('low_light', 0.0) + diag['probs'].get('backlight', 0.0) + diag['probs'].get('uneven', 0.0)

        branch_dets = {'orig': self.base_detector.detect(image)}
        clahe_img = None
        dce_img = None
        active_branches = ['orig']

        if not self.use_router_gating or p_dark >= 0.25 or diag['label'] in ('low_light', 'backlight', 'uneven'):
            clahe_img = self.clahe_fn(image)
            branch_dets['clahe'] = [d for d in self.base_detector.detect(clahe_img) if d['score'] >= 0.20]
            active_branches.append('clahe')
            if self.zerodce is not None:
                dce_img = self.zerodce.enhance(image)
                branch_dets['dce'] = [d for d in self.base_detector.detect(dce_img) if d['score'] >= 0.20]
                active_branches.append('dce')
        elif p_glare < 0.65:
            clahe_img = self.clahe_fn(image)
            branch_dets['clahe'] = [d for d in self.base_detector.detect(clahe_img) if d['score'] >= 0.20]
            active_branches.append('clahe')

        clusters = fuse_branch_candidates(branch_dets, iou_thr=0.50)
        if not clusters:
            self.last_diagnosis = {**diag, 'active_branches': active_branches}
            return [], image, self.last_diagnosis

        verify_indices = []
        verify_boxes = []
        for idx, cl in enumerate(clusters):
            s_orig = float(cl['scores'].get('orig', 0.0))
            s_enh = max(float(cl['scores'].get('clahe', 0.0)), float(cl['scores'].get('dce', 0.0)))
            _, _, bw, bh = cl['fused_xywh']
            if self.rescorer is not None and min(bw, bh) >= self.cnn_min_size:
                if (s_orig == 0.0 and s_enh >= 0.25) or (0.25 <= s_orig < 0.80 and s_enh > s_orig):
                    verify_indices.append(idx)
                    verify_boxes.append(cl['fused_xywh'])

        cnn_map = {}
        if verify_boxes:
            enh_ref = dce_img if dce_img is not None else (clahe_img if clahe_img is not None else image)
            sc_orig = self.rescorer.score_patches(image, verify_boxes)
            sc_enh = self.rescorer.score_patches(enh_ref, verify_boxes)
            for idx, so, se in zip(verify_indices, sc_orig, sc_enh):
                cnn_map[idx] = max(so, se)

        final_dets = []
        for idx, cl in enumerate(clusters):
            s_orig = float(cl['scores'].get('orig', 0.0))
            s_clahe = float(cl['scores'].get('clahe', 0.0))
            s_dce = float(cl['scores'].get('dce', 0.0))
            s_enh = max(s_clahe, s_dce)
            cnn_s = cnn_map.get(idx, None)

            if s_orig > 0.0:
                base_s = s_orig
                if s_enh > s_orig:
                    boost = self.beta_boost * (s_enh - s_orig)
                    if cnn_s is not None:
                        boost *= max(0.0, min(1.0, (cnn_s - 0.20) / 0.70))
                    base_s = min(0.999, s_orig + boost)
                if s_clahe >= 0.50 and s_dce >= 0.50:
                    base_s = min(0.999, base_s + 0.015)
                score = base_s
            else:
                base_enh = s_enh * self.enh_only_discount
                if cnn_s is not None:
                    score = (1.0 - self.alpha_cnn) * base_enh + self.alpha_cnn * cnn_s
                    if cnn_s < 0.35:
                        score *= (0.45 + cnn_s)
                else:
                    score = base_enh * 0.85

            if score >= self.score_threshold:
                final_dets.append({
                    'xywh': [float(v) for v in cl['fused_xywh']],
                    'score': float(score),
                    'cnn_score': float(cnn_s) if cnn_s is not None else None,
                    'branches': sorted(cl['scores'].keys()),
                })

        final_dets.sort(key=lambda item: item['score'], reverse=True)
        visual_out = image if diag['label'] in ('normal', 'glare') else (dce_img if dce_img is not None else (clahe_img if clahe_img is not None else image))
        self.last_diagnosis = {**diag, 'active_branches': active_branches}
        return final_dets, visual_out, self.last_diagnosis

    def detect(self, image: np.ndarray) -> list:
        dets, _, _ = self.detect_with_info(image)
        return dets
