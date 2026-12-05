"""Real-model local HTTP checks. Run: .venv/Scripts/python.exe tests/test_local_app.py

AI-assisted by OpenAI ChatGPT/Codex. Uses saved local weights; no training/downloads.
"""
import json
from pathlib import Path
import sys
import threading
import time
import unittest
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import server


class LocalAppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.http.jobs = server.Jobs(server.model_paths("domain_gpu_lr_v1"))
        cls.base = f"http://127.0.0.1:{cls.http.server_port}"
        threading.Thread(target=cls.http.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()

    def request(self, path, data=None, headers=None):
        request = urllib.request.Request(self.base + path, data=data, headers=headers or {})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, response.read(), response.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def submit(self, operation, data, filename, model="baseline"):
        query = urllib.parse.urlencode(dict(operation=operation, model=model, filename=filename))
        status, body, _ = self.request("/api/jobs?" + query, data)
        self.assertEqual(status, 202, body)
        return json.loads(body)

    def finish(self, record):
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            status, body, _ = self.request("/api/jobs/" + record["id"])
            self.assertEqual(status, 200, body)
            record = json.loads(body)
            if record["status"] == "failed":
                self.fail(record["error"])
            if record["status"] == "completed":
                status, output, headers = self.request("/api/jobs/" + record["id"] + "/download")
                self.assertEqual(status, 200)
                self.assertIn("attachment", headers["Content-Disposition"])
                self.assertTrue(record["metrics"]["exact_recovery"])
                return record, output
            time.sleep(0.5)
        self.fail("Local codec job timed out.")

    def test_01_static_and_api(self):
        self.assertEqual(self.request("/")[0], 200)
        self.assertEqual(self.request("/api/health")[0], 200)
        self.assertEqual(self.request("/api/jobs/missing")[0], 404)
        self.assertEqual(self.request("/../README.md")[0], 404)
        self.assertEqual(self.request("/api/health", headers={"Origin": "https://example.com"})[0], 403)
        self.assertEqual(self.request("/api/health", headers={"Origin": "http://127.0.0.1:5173"})[0], 200)

    def test_02_invalid_uploads(self):
        query = "/api/jobs?operation=compress&model=baseline&filename=test.txt"
        self.assertEqual(self.request(query, b"\xff")[0], 400)
        self.assertEqual(self.request(query, b"a" * (server.MAX_INPUT + 1))[0], 400)
        query = "/api/jobs?operation=decompress&filename=bad.leek"
        self.assertEqual(self.request(query, b"not an archive")[0], 400)

    def test_03_all_models_http_round_trip(self):
        raw = "Local round trip: caf\u00e9 \U0001f600\r\n\t  \n".encode("utf-8")
        for label in ("baseline", "fiction", "science"):
            with self.subTest(model=label):
                record, packed = self.finish(self.submit("compress", raw, "sample.txt", label))
                self.assertTrue(packed.startswith(b"NLAC1"))
                self.assertEqual(record["download_name"], "sample.leek")
                self.assertEqual(record["metrics"]["original_bytes"], len(raw))
                # A deliberately different UI choice must not override archive identity.
                restored_record, restored = self.finish(self.submit("decompress", packed, "sample.leek", "other"))
                self.assertEqual(restored_record["model"], label)
                self.assertEqual(restored, raw)
                print(f"PASS: HTTP upload -> {label} .leek -> downloaded original bytes", flush=True)

    def test_04_empty_and_existing_notebook_archive(self):
        _, packed = self.finish(self.submit("compress", b"", "empty.txt"))
        _, restored = self.finish(self.submit("decompress", packed, "empty.leek"))
        self.assertEqual(restored, b"")
        folder = ROOT / "docs/edge_cases/domain_gpu_lr_v1_block256"
        _, restored = self.finish(self.submit("decompress", (folder / "baseline_one_character.leek").read_bytes(), "notebook.leek"))
        self.assertEqual(restored, b"a")
        damaged = bytearray(packed)
        damaged[-1] ^= 1
        query = "/api/jobs?operation=decompress&filename=damaged.leek"
        self.assertEqual(self.request(query, damaged)[0], 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
