"""Local offline server powering the face-light-lab Web UI with real OpenCV DNN & self-trained models."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import tempfile
import threading
import time
from urllib.parse import parse_qs, unquote, urlparse
import uuid
import webbrowser

import cv2
import numpy as np

from iaf_core import IAFYuNet
from lighting_demo import DEFAULT_WEIGHTS, ENHANCEMENTS, YuNet
from media_pipeline import decode_image, make_detector, png_bytes, process_video


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / 'web'
TEMP_VIDEO_DIR = Path(tempfile.mkdtemp(prefix='face_light_web_'))
_DETECTOR_CACHE = {}
_CACHE_LOCK = threading.Lock()
METHOD_MAP = {'原图': 'None', 'None': 'None', 'Gamma': 'Gamma', 'CLAHE': 'CLAHE',
              'Retinex': 'Retinex', 'ZeroDCE': 'ZeroDCE', 'Adaptive': 'Adaptive'}


def get_cached_detector(name: str, threshold: float):
    key = (name, round(float(threshold), 3))
    with _CACHE_LOCK:
        if key not in _DETECTOR_CACHE:
            _DETECTOR_CACHE[key] = make_detector(name, threshold)
        return _DETECTOR_CACHE[key]


def encode_data_url(bgr: np.ndarray) -> str:
    return 'data:image/png;base64,' + base64.b64encode(png_bytes(bgr)).decode('ascii')


class LabHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, payload: dict, status: int = 200):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path):
        if not path.is_file():
            self.send_error(404, 'File not found')
            return
        size = path.stat().st_size
        ctype, _ = mimetypes.guess_type(str(path))
        if not ctype:
            ctype = 'application/octet-stream'
        if ctype.startswith('text/') or ctype in ('application/javascript', 'application/json'):
            ctype += '; charset=utf-8'

        range_hdr = self.headers.get('Range')
        if range_hdr and range_hdr.startswith('bytes='):
            parts = range_hdr[6:].split('-')
            start = int(parts[0]) if parts[0] else 0
            end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
            start = max(0, min(start, size - 1))
            end = max(start, min(end, size - 1))
            length = end - start + 1
            self.send_response(206)
            self.send_header('Content-Type', ctype)
            self.send_header('Accept-Ranges', 'bytes')
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.send_header('Content-Length', str(length))
            self.end_headers()
            with path.open('rb') as f:
                f.seek(start)
                self.wfile.write(f.read(length))
            return

        data = path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Accept-Ranges', 'bytes')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        parsed = urlparse(self.path)
        req_path = unquote(parsed.path)
        if req_path in ('/', '/index.html'):
            return self._serve_file(WEB_DIR / 'index.html')
        if req_path.startswith('/data/'):
            rel = req_path[len('/data/'):]
            target = (ROOT / 'data' / rel).resolve()
            if (ROOT / 'data').resolve() in target.parents:
                return self._serve_file(target)
            return self.send_error(403)
        if req_path.startswith('/runs/03_ui/'):
            rel = req_path[len('/runs/03_ui/'):]
            target = (ROOT / 'runs' / '03_ui' / rel).resolve()
            if (ROOT / 'runs' / '03_ui').resolve() in target.parents:
                return self._serve_file(target)
            return self.send_error(403)
        if req_path.startswith('/temp_video/'):
            rel = req_path[len('/temp_video/'):]
            target = (TEMP_VIDEO_DIR / rel).resolve()
            if TEMP_VIDEO_DIR.resolve() in target.parents:
                return self._serve_file(target)
            return self.send_error(403)
        target = (WEB_DIR / req_path.lstrip('/')).resolve()
        if WEB_DIR.resolve() in target.parents:
            return self._serve_file(target)
        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == '/api/detect':
            return self._handle_detect()
        if parsed.path == '/api/detect-video':
            return self._handle_detect_video(parsed.query)
        self.send_error(404)

    def _handle_detect(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 85 * 1024 * 1024:
                return self._send_json({'error': '请求体过大或为空'}, 400)
            payload = json.loads(self.rfile.read(length).decode('utf-8'))
            data_url = payload.get('image', '')
            if ',' in data_url:
                data_url = data_url.split(',', 1)[1]
            raw = base64.b64decode(data_url)
            image = decode_image(raw)
            h, w = image.shape[:2]
            scale = min(1.0, 960.0 / max(h, w))
            if scale < 1.0:
                image = cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                                   interpolation=cv2.INTER_AREA)
                h, w = image.shape[:2]

            det_name = payload.get('detector', 'IAF-YuNet')
            method = METHOD_MAP.get(payload.get('method', 'Adaptive'), 'None')
            threshold = float(payload.get('threshold', 0.70))

            t0 = time.perf_counter()
            detector = get_cached_detector(det_name, threshold)
            diagnosis = None
            if isinstance(detector, IAFYuNet):
                baseline = get_cached_detector('YuNet', 0.70)
                before = baseline.detect(image)
                after, right_img, diag = detector.detect_with_info(image)
                diagnosis = {
                    'label': diag['label'],
                    'label_zh': diag['label_zh'],
                    'active_branches': diag['active_branches'],
                    'probs': {k: round(v, 4) for k, v in diag['probs'].items()},
                }
            else:
                right_img = ENHANCEMENTS[method](image)
                before = detector.detect(image)
                after = before if method == 'None' else detector.detect(right_img)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

            return self._send_json({
                'width': w,
                'height': h,
                'before': before,
                'after': after,
                'left_image': encode_data_url(image),
                'right_image': encode_data_url(right_img),
                'diagnosis': diagnosis,
                'elapsed_ms': elapsed_ms,
            })
        except Exception as exc:
            return self._send_json({'error': str(exc)}, 500)

    def _handle_detect_video(self, query: str):
        try:
            params = parse_qs(query)
            det_name = params.get('detector', ['IAF-YuNet'])[0]
            method = METHOD_MAP.get(params.get('method', ['Adaptive'])[0], 'Adaptive')
            threshold = float(params.get('threshold', ['0.70'])[0])
            fname = params.get('filename', ['upload.mp4'])[0]
            suffix = Path(fname).suffix.lower() or '.mp4'
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > 62 * 1024 * 1024:
                return self._send_json({'error': '视频为空或超过 60 MB 限制'}, 400)
            raw = self.rfile.read(length)
            token = uuid.uuid4().hex[:10]
            src_path = TEMP_VIDEO_DIR / f'in_{token}{suffix}'
            out_path = TEMP_VIDEO_DIR / f'out_{token}.mp4'
            src_path.write_bytes(raw)
            detector = get_cached_detector(det_name, threshold)
            mode = 'Adaptive' if isinstance(detector, IAFYuNet) else method
            _, stats = process_video(src_path, out_path, detector, mode)
            return self._send_json({
                'video_url': f'/temp_video/{out_path.name}',
                **stats,
            })
        except Exception as exc:
            return self._send_json({'error': str(exc)}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--no-browser', action='store_true')
    args = parser.parse_args()

    cv2.setNumThreads(2)
    server = ThreadingHTTPServer((args.host, args.port), LabHandler)
    url = f'http://{args.host}:{args.port}/'
    print(f'复杂光照人脸检测演示系统已启动：{url}', flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\n服务已关闭。')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
