import json
import threading
import unittest
import urllib.error
import urllib.request

from app import create_server


class TestWebApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = create_server(port=0)
        cls.port = cls.server.server_address[1]
        cls.base_url = f'http://127.0.0.1:{cls.port}'
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_static_assets_and_health(self):
        for route in ('/', '/styles.css', '/app.js', '/favicon.png'):
            with urllib.request.urlopen(f'{self.base_url}{route}') as resp:
                self.assertEqual(resp.status, 200)
                self.assertGreater(len(resp.read()), 0)

        with urllib.request.urlopen(f'{self.base_url}/api/health') as resp:
            self.assertEqual(resp.status, 200)
            data = json.loads(resp.read().decode('utf-8'))
            self.assertEqual(data['status'], 'ok')
            self.assertEqual(data['num_classes'], 100)

    def test_info_and_sample_analyze(self):
        with urllib.request.urlopen(f'{self.base_url}/api/info') as resp:
            info = json.loads(resp.read().decode('utf-8'))
            self.assertEqual(info['num_classes'], 100)
            self.assertEqual(len(info['vocab']), 100)

        req = urllib.request.Request(f'{self.base_url}/api/analyze?sample=1', method='POST')
        with urllib.request.urlopen(req) as resp:
            self.assertEqual(resp.status, 200)
            payload = json.loads(resp.read().decode('utf-8'))
            self.assertEqual(payload['predictions'][0]['word'], 'هيكل عظمي')
            self.assertEqual(len(payload['predictions']), 3)

    def test_empty_upload_returns_400(self):
        req = urllib.request.Request(f'{self.base_url}/api/analyze', data=b'', method='POST')
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            urllib.request.urlopen(req)
        self.assertEqual(ctx.exception.code, 400)


if __name__ == '__main__':
    unittest.main()
