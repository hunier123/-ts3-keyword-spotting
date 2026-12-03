"""Serve the TS-3 CPU demo on the loopback interface."""

import argparse
import errno
import io
import json
import socket
import struct
import threading
import webbrowser
from functools import partial
from http import HTTPStatus
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import numpy as np
import torch
from scipy.io import wavfile

from audio_features import SAMPLE_RATE, log_mel_spectrogram, prepare_waveform
from demo_workbench import ARTIFACTS, JobBusy, Workbench
from keyword_model import load_cpu_model, predict_wav

PROJECT = Path(__file__).resolve().parent
SESSION_FILE = PROJECT / "data" / ".training-session.json"
MODEL_FILES = PROJECT / "outputs" / "training" / "full"
MAX_UPLOAD = 2 * 1024 * 1024
MAX_SECONDS = 10
STATIC_FILES = {
    "/": ("demo_web/index.html", "text/html; charset=utf-8"),
    "/styles.css": ("demo_web/styles.css", "text/css; charset=utf-8"),
    "/app.js": ("demo_web/app.js", "text/javascript; charset=utf-8"),
    "/workbench.js": ("demo_web/workbench.js", "text/javascript; charset=utf-8"),
    "/mic-processor.js": ("demo_web/mic-processor.js", "text/javascript; charset=utf-8"),
    "/samples/go.wav": ("demo_samples/go.wav", "audio/wav"),
    "/samples/yes.wav": ("demo_samples/yes.wav", "audio/wav"),
    "/samples/other.wav": ("demo_samples/other.wav", "audio/wav"),
    "/samples/ambient.wav": ("demo_samples/ambient.wav", "audio/wav"),
}


for sample in ("go", "yes", "other", "ambient"):
    STATIC_FILES[f"/samples/{sample}-2.wav"] = (f"demo_samples/{sample}-2.wav", "audio/wav")


def analyze_wav(audio, model, config):
    if audio[:4] not in (b"RIFF", b"RIFX", b"RF64") or audio[8:12] != b"WAVE":
        raise ValueError("请上传 WAV 音频。")
    try:
        rate, data = wavfile.read(io.BytesIO(audio))
    except (ValueError, OSError, EOFError, struct.error, OverflowError) as exc:
        raise ValueError("无法读取该 WAV，请换一条录音。") from exc
    if not 8_000 <= rate <= 192_000 or (data.ndim == 2 and data.shape[1] > 8):
        raise ValueError("请使用 8–192 kHz、最多 8 声道的 WAV。")
    if not data.size or len(data) > rate * MAX_SECONDS or not np.isfinite(data).all():
        raise ValueError("请上传 10 秒以内、包含有效采样的 WAV。")

    prediction = predict_wav(io.BytesIO(audio), model, config)
    waveform = prepare_waveform(io.BytesIO(audio))
    spectrum = log_mel_spectrogram(waveform)
    return {
        **prediction,
        "threshold": config["thresholds"].get(prediction["label"]),
        "spectrum": np.rint(spectrum).astype(int).tolist(),
        "analysis_seconds": len(waveform) / SAMPLE_RATE,
    }


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, workbench, **kwargs):
        self.workbench = workbench
        super().__init__(*args, **kwargs)

    def send_body(self, status, media_type, body):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; media-src 'self' blob:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_body(status, "application/json; charset=utf-8", body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/api/training-session":
            self.send_json(HTTPStatus.OK, {"instance": self.server.training_instance})
            return
        if path == "/api/workbench":
            self.send_json(HTTPStatus.OK, self.workbench.snapshot())
            return
        segments = path.split("/")
        if len(segments) == 4 and segments[1] == "artifacts":
            artifact = self.workbench.artifact(*segments[2:])
            if artifact:
                self.send_body(HTTPStatus.OK, ARTIFACTS[artifact.name], artifact.read_bytes())
                return
        if len(segments) == 4 and segments[1] == "models" and segments[3] in ("best_model.pt","model.onnx","model_config.json"):
            from demo_workbench import RUN_ID
            if RUN_ID.fullmatch(segments[2]):
                file = self.workbench.job_root / "models" / segments[2] / segments[3]
                if file.is_file():
                    self.send_body(HTTPStatus.OK,"application/octet-stream",file.read_bytes())
                    return
        entry = STATIC_FILES.get(path)
        if entry is None:
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "页面不存在。"})
            return
        filename, media_type = entry
        self.send_body(HTTPStatus.OK, media_type, (PROJECT / filename).read_bytes())

    def do_POST(self):
        if self.path in ("/api/jobs", "/api/model", "/api/library"):
            self.handle_workbench_action()
            return
        if self.path not in ("/api/predict", "/api/live"):
            self.send_json(HTTPStatus.NOT_FOUND, {"error": "接口不存在。"})
            return
        if self.headers.get_content_type() != "audio/wav":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "请上传 WAV 音频。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= MAX_UPLOAD:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "请选择一条小于 2 MB 的 WAV。"})
            return
        try:
            result = analyze_wav(self.rfile.read(size), *self.workbench.inference())
        except ValueError as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        else:
            self.send_json(HTTPStatus.OK, result)

    def handle_workbench_action(self):
        origin = self.headers.get("Origin")
        allowed_hosts = (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")
        host = self.headers.get("Host")
        if host not in allowed_hosts or (origin and origin != f"http://{host}"):
            self.send_json(HTTPStatus.FORBIDDEN, {"error": "请从本地演示网页启动任务。"})
            return
        if self.headers.get_content_type() != "application/json":
            self.send_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "请求必须使用 JSON。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 4096:
                raise ValueError("任务参数大小无效。")
            settings = json.loads(self.rfile.read(size))
            if not isinstance(settings, dict):
                raise ValueError("请求参数必须为 JSON 对象。")
            if self.path == "/api/library":
                self.send_json(HTTPStatus.OK, self.workbench.library_action(settings))
            elif self.path == "/api/model":
                self.workbench.activate(settings.get("run"))
                self.send_json(HTTPStatus.OK, {"run": settings["run"]})
            else:
                job_id = self.workbench.start(settings)
                self.send_json(HTTPStatus.ACCEPTED, {"id": job_id})
        except (json.JSONDecodeError, UnicodeError):
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": "无法读取 JSON 参数。"})
        except ValueError as exc:
            self.send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except JobBusy as exc:
            self.send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
        except (OSError, RuntimeError):
            self.send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "无法打开任务目录或加载模型文件。"})

    def log_request(self, code="-", size="-"):
        if self.path != "/api/live" or code != HTTPStatus.OK:
            super().log_request(code, size)


class LocalTrainingServer(ThreadingHTTPServer):
    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.allow_reuse_address = False
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def training_url(port):
    return f"http://127.0.0.1:{port}/?mode=full#training"


def reopen_training(default_port):
    try:
        record = json.loads(SESSION_FILE.read_text(encoding="utf8"))
        port = record["port"]
        if type(port) is not int or not 1 <= port <= 65535 or default_port not in (8765, port):
            return False
        connection = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            connection.request("GET", "/api/training-session")
            response = connection.getresponse()
            if response.status != 200 or json.loads(response.read(192)).get("instance") != record["instance"]:
                return False
        finally:
            connection.close()
    except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError):
        return False
    print(f"Reusing the running TS-3 training page: {training_url(port)}", flush=True)
    webbrowser.open(training_url(port))
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if args.open_browser and reopen_training(args.port):
        return
    torch.set_num_threads(2)
    model, config = load_cpu_model(MODEL_FILES / "best_model.pt", MODEL_FILES / "model_config.json")
    handler = partial(DemoHandler, workbench=Workbench(PROJECT, MODEL_FILES, (model, config)))
    try:
        server = LocalTrainingServer(("127.0.0.1", args.port), handler)
    except OSError as error:
        occupied = error.errno in (errno.EADDRINUSE, errno.EACCES, 10048, 10013)
        if not args.open_browser or not occupied:
            raise
        print(f"Port {args.port} is in use. Opening another local port.", flush=True)
        server = LocalTrainingServer(("127.0.0.1", 0), handler)
    with server:
        server.training_instance = uuid4().hex
        if args.open_browser or args.port == 8765:
            SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
            record = SESSION_FILE.with_suffix(f".{server.training_instance}.tmp")
            record.write_text(json.dumps({"port": server.server_port, "instance": server.training_instance}),
                              encoding="utf8")
            record.replace(SESSION_FILE)
        print(f"TS-3 demo: http://127.0.0.1:{server.server_port}/", flush=True)
        if args.open_browser:
            threading.Thread(target=webbrowser.open,
                             args=(training_url(server.server_port),),
                             daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
