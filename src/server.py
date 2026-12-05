"""Local-only textleek server. AI-assisted by OpenAI ChatGPT/Codex.

Run from the repository root: .venv/Scripts/python.exe src/server.py
No additional packages beyond the notebook environment are required.
"""
import argparse
import gc
import json
import logging
import mimetypes
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

import codec

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "project_ui" / "dist"
MAX_INPUT = 64 * 1024
MAX_UPLOAD = 2 * 1024 * 1024
MAX_TOKENS = 16384
TTL = 3600
LOG = logging.getLogger("textleek")


def model_paths(run_name):
    manifest = ROOT / "docs" / "experiments" / run_name / "selected_models.json"
    selected = json.loads(manifest.read_text(encoding="utf-8"))
    if not all(selected.get(f"{domain}_completed") is True for domain in ("books", "science")):
        raise ValueError("Complete both fine-tuning searches before starting textleek.")
    paths = {label: Path(selected[key]) for label, key in
             (("baseline", "baseline"), ("fiction", "books"), ("science", "science"))}
    for label, folder in paths.items():
        if not (folder / "config.json").is_file() or not list(folder.glob("*.safetensors")):
            raise ValueError(f"Missing local {label} checkpoint: {folder}. Update {manifest}.")
    return paths


def validate_archive(data):
    header, _ = codec.unpack_archive(data)
    for key, limit in (("token_count", MAX_TOKENS), ("original_bytes", MAX_INPUT)):
        if type(header.get(key)) is not int or not 0 <= header[key] <= limit:
            raise ValueError(f"Archive {key} exceeds the local demo limit or is invalid.")
    if type(header.get("block_tokens")) is not int or not 1 <= header["block_tokens"] <= 8192:
        raise ValueError("Invalid archive block size.")
    if header.get("runtime") != codec.RUNTIME:
        raise ValueError("This archive needs the numerical environment used to create it. "
                         "Restore it with the original notebook environment.")
    if not isinstance(header.get("model"), dict):
        raise ValueError("Archive has no valid model identity.")
    label = header["model"].get("label")
    if label not in ("baseline", "fiction", "science"):
        raise ValueError("Archive model is not one of the configured local checkpoints.")
    return header


class Jobs:
    def __init__(self, paths):
        self.paths = paths
        self.records = {}
        self.lock = threading.Lock()
        self.pending = queue.Queue(maxsize=3)
        self.loaded_label = None
        self.loaded = None
        self.identity = None
        threading.Thread(target=self.work, daemon=True, name="textleek-codec").start()

    def cleanup(self):
        now = time.time()
        for key in list(self.records):
            row = self.records[key]
            if row["status"] in ("completed", "failed") and now - row["updated"] > TTL:
                del self.records[key]
        finished = sorted((r["updated"], key) for key, r in self.records.items()
                          if r["status"] in ("completed", "failed"))
        for _, key in finished[:-12]:
            del self.records[key]

    def submit(self, operation, label, filename, data):
        if operation not in ("compress", "decompress"):
            raise ValueError("Choose compress or decompress.")
        if operation == "compress":
            if label not in self.paths:
                raise ValueError("Choose General, Books, or Science.")
            if len(data) > MAX_INPUT:
                raise ValueError("The local demo accepts text files up to 64 KiB.")
            data.decode("utf-8", errors="strict")
        else:
            label = validate_archive(data)["model"]["label"]
        # Client filenames are display/download labels, never filesystem paths.
        filename = filename.replace("\\", "/").split("/")[-1]
        filename = "".join(c for c in filename if c.isalnum() or c in " ._()-")[:120] or "text"
        expected = ".txt" if operation == "compress" else ".leek"
        if not filename.lower().endswith(expected):
            raise ValueError(f"Choose a {expected} file.")
        key = uuid.uuid4().hex
        record = {"id": key, "status": "queued", "stage": "Waiting for the codec",
                  "operation": operation, "model": label, "filename": filename,
                  "created": time.time(), "updated": time.time(), "error": None}
        with self.lock:
            self.cleanup()
            self.records[key] = record
            try:
                self.pending.put_nowait((key, data))
            except queue.Full:
                del self.records[key]
                raise RuntimeError("The local queue is full. Wait for a job to finish.")
        return self.get(key)

    def update(self, key, **values):
        with self.lock:
            self.records[key].update(values, updated=time.time())

    def get(self, key, download=False):
        with self.lock:
            self.cleanup()
            row = self.records.get(key)
            if row is None:
                return None
            if download:
                return (row.get("output"), row.get("download_name"))
            return {k: v for k, v in row.items() if k != "output"}

    def work(self):
        while True:
            key, data = self.pending.get()
            try:
                row = self.get(key)
                label = row["model"]
                self.update(key, status="running", stage="Loading matching model")
                if label != self.loaded_label:
                    model = tokenizer = None
                    self.loaded = None
                    self.loaded_label = None
                    gc.collect()
                    self.identity = codec.local_model_identity(self.paths[label], label)
                    self.loaded = codec.load_local_model(self.paths[label])
                    self.loaded_label = label
                model, tokenizer = self.loaded
                started = time.perf_counter()
                if row["operation"] == "compress":
                    text = data.decode("utf-8")
                    if len(tokenizer.encode(text, add_special_tokens=False)) > MAX_TOKENS:
                        raise ValueError("Input exceeds the local demo limit of 16,384 tokens.")
                    self.update(key, stage="Compressing text")
                    output, info = codec.compress_text(text, model, tokenizer, self.identity,
                                                       block_tokens=256, show_progress=False)
                    self.update(key, stage="Verifying exact recovery")
                    recovered = codec.decompress_text(output, model, tokenizer, self.identity,
                                                       show_progress=False).encode("utf-8")
                    if recovered != data:
                        raise ValueError("Recovery verification failed; no archive will be offered.")
                    name = Path(row["filename"]).stem + ".leek"
                    metrics = {"original_bytes": len(data), "archive_bytes": len(output),
                               "payload_bytes": info["payload_bytes"], "tokens": info["tokens"],
                               "saving_percent": 100 * (1 - len(output) / len(data)) if data else None}
                else:
                    header = validate_archive(data)
                    self.update(key, stage="Restoring and checking original bytes")
                    output = codec.decompress_text(data, model, tokenizer, self.identity,
                                                    show_progress=False).encode("utf-8")
                    name = Path(row["filename"]).stem + ".txt"
                    metrics = {"original_bytes": len(output), "archive_bytes": len(data),
                               "tokens": header["token_count"]}
                metrics.update(exact_recovery=True, processing_seconds=time.perf_counter() - started)
                self.update(key, status="completed", stage="Exact recovery verified",
                            output=output, download_name=name, metrics=metrics)
                LOG.info("Job %s completed (%s, %s)", key, row["operation"], label)
            except Exception as exc:
                LOG.exception("Job %s failed", key)
                self.update(key, status="failed", stage="Processing failed", error=str(exc))
            finally:
                # Do not retain the last input in this worker while it waits for another job.
                data = None
                text = recovered = output = None
                self.pending.task_done()


class Handler(BaseHTTPRequestHandler):
    server_version = "textleek-local/1"

    def send_bytes(self, status, data, content_type="application/json", extra=None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        self.send_bytes(status, json.dumps(value).encode("utf-8"))

    def local_request(self):
        # Reject cross-site browser access to the local job service.
        try:
            host = urlsplit("http://" + self.headers.get("Host", "")).hostname
            origin = self.headers.get("Origin")
            if host not in ("localhost", "127.0.0.1"):
                raise ValueError()
            same_origin = origin == "http://" + self.headers.get("Host", "")
            dev_origin = origin in ("http://127.0.0.1:5173", "http://localhost:5173")
            if origin and not (same_origin or dev_origin):
                raise ValueError()
            return True
        except ValueError:
            self.json(403, {"error": "Use the local textleek address."})
            return False

    def do_POST(self):
        if not self.local_request():
            return
        parsed = urlsplit(self.path)
        if parsed.path != "/api/jobs":
            self.json(404, {"error": "Unknown endpoint."})
            return
        try:
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= MAX_UPLOAD:
                self.close_connection = True
                self.json(413, {"error": "Upload exceeds the 2 MiB archive limit."})
                return
            self.connection.settimeout(30)
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("Upload was interrupted.")
            query = parse_qs(parsed.query)
            record = self.server.jobs.submit(query.get("operation", [""])[0],
                                             query.get("model", [""])[0],
                                             query.get("filename", [""])[0], data)
            self.json(202, record)
        except RuntimeError as exc:
            self.json(503, {"error": str(exc)})
        except (ValueError, KeyError, TypeError) as exc:
            self.json(400, {"error": str(exc)})

    def do_GET(self):
        if not self.local_request():
            return
        path = urlsplit(self.path).path
        if path == "/api/health":
            self.json(200, {"status": "ok", "models": list(self.server.jobs.paths),
                            "max_input_bytes": MAX_INPUT, "max_upload_bytes": MAX_UPLOAD})
        elif path.startswith("/api/jobs/"):
            parts = path.strip("/").split("/")
            key = parts[2] if len(parts) >= 3 else ""
            download = len(parts) == 4 and parts[3] == "download"
            if len(parts) != 3 and not download:
                self.json(404, {"error": "Unknown job endpoint."})
                return
            row = self.server.jobs.get(key, download=download)
            if row is None:
                self.json(404, {"error": "Job not found or expired. Upload the file again."})
            elif download:
                data, filename = row
                if data is None:
                    self.json(409, {"error": "Output is not ready."})
                else:
                    from urllib.parse import quote
                    self.send_bytes(200, data, "application/octet-stream",
                                    {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"})
            else:
                self.json(200, row)
        elif path.startswith("/api/"):
            self.json(404, {"error": "Unknown endpoint."})
        else:
            target = (DIST / (unquote(path).lstrip("/") or "index.html")).resolve()
            if not target.is_relative_to(DIST.resolve()) or not target.is_file():
                self.json(404, {"error": "UI file not found. Run npm run build in project_ui first."})
                return
            self.send_bytes(200, target.read_bytes(), mimetypes.guess_type(target.name)[0] or "application/octet-stream")


def main():
    parser = argparse.ArgumentParser(description="Run textleek locally on this computer.")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--run-name", default="domain_gpu_lr_v1")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = model_paths(args.run_name)
    if not (DIST / "index.html").is_file():
        raise SystemExit("Build the interface first: cd project_ui; npm run build")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.jobs = Jobs(paths)
    LOG.info("Open http://127.0.0.1:%s — press Ctrl+C to stop", args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
