"""Web Studio backend serving static web/ assets and /api/* sign recognition endpoints."""

import json
import os
import tempfile
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.model import device
from src.pipeline import get_default_pipeline

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
WEB_DIR = os.path.join(ROOT_DIR, 'web')
SAMPLE_VIDEO = os.path.join(ROOT_DIR, 'samples', 'skel.mp4')

_STATIC_ROUTES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/index.html': ('index.html', 'text/html; charset=utf-8'),
    '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
    '/app.js': ('app.js', 'application/javascript; charset=utf-8'),
    '/favicon.png': ('favicon.png', 'image/png'),
}


class SignStudioHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the KArSL Web Studio UI and REST endpoints."""

    def log_message(self, format, *args):
        return

    def _send_bytes(self, status, content_type, data):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        self._send_bytes(status, 'application/json; charset=utf-8', body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in _STATIC_ROUTES:
            filename, mime = _STATIC_ROUTES[parsed.path]
            file_path = os.path.join(WEB_DIR, filename)
            if not os.path.isfile(file_path):
                self._send_json(404, {'error': f'Missing asset: {filename}'})
                return
            with open(file_path, 'rb') as f:
                self._send_bytes(200, mime, f.read())
            return

        if parsed.path == '/api/health':
            pipeline = get_default_pipeline()
            self._send_json(200, {
                'status': 'ok',
                'num_classes': len(pipeline.words),
                'device': str(device),
            })
            return

        if parsed.path == '/api/info':
            pipeline = get_default_pipeline()
            vocab = [
                {
                    'id': int(pipeline.sign_ids[i]),
                    'ar': str(pipeline.words[i]),
                    'en': str(pipeline.english_words[i]),
                }
                for i in range(len(pipeline.words))
            ]
            self._send_json(200, {
                'num_classes': len(pipeline.words),
                'device': str(device),
                'vocab': vocab,
            })
            return

        if parsed.path in ('/skel.mp4', '/samples/skel.mp4') and os.path.isfile(SAMPLE_VIDEO):
            with open(SAMPLE_VIDEO, 'rb') as f:
                self._send_bytes(200, 'video/mp4', f.read())
            return

        self._send_json(404, {'error': 'Not found'})

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != '/api/analyze':
            self._send_json(404, {'error': 'Not found'})
            return

        pipeline = get_default_pipeline()
        query = urllib.parse.parse_qs(parsed.query)
        if query.get('sample') == ['1']:
            if not os.path.isfile(SAMPLE_VIDEO):
                self._send_json(404, {'error': 'skel.mp4 غير موجود'})
                return
            try:
                self._send_json(200, pipeline.analyze_detailed(SAMPLE_VIDEO))
            except Exception as exc:
                self._send_json(400, {'error': str(exc)})
            return

        length = int(self.headers.get('Content-Length', '0'))
        if length <= 0:
            self._send_json(400, {'error': 'لم يتم إرسال أي ملف فيديو'})
            return

        raw_name = urllib.parse.unquote(self.headers.get('X-Filename', 'video.mp4'))
        _, ext = os.path.splitext(os.path.basename(raw_name))
        if ext.lower() not in ('.mp4', '.avi', '.mov', '.mkv'):
            ext = '.mp4'

        body = self.rfile.read(length)
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(body)
                tmp_path = tmp.name
            self._send_json(200, pipeline.analyze_detailed(tmp_path))
        except Exception as exc:
            self._send_json(400, {'error': str(exc)})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def create_server(host='127.0.0.1', port=8000):
    """Initialize the pipeline and return a bound ThreadingHTTPServer."""
    get_default_pipeline()
    try:
        return ThreadingHTTPServer((host, port), SignStudioHandler)
    except OSError:
        return ThreadingHTTPServer((host, 0), SignStudioHandler)


def main():
    port = int(os.environ.get('PORT', '8000'))
    server = create_server(port=port)
    actual_port = server.server_address[1]
    url = f'http://127.0.0.1:{actual_port}'
    print(f'KArSL Arabic Sign Language Studio running at {url}')
    if os.environ.get('NO_BROWSER') != '1':
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
