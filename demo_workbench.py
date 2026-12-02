"""Run one local TS-3 data or training job at a time."""

import json
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from uuid import uuid4

import torch

from keyword_model import load_cpu_model

ARTIFACTS = {
    "best_model.pt": "application/octet-stream",
    "model_config.json": "application/json",
    "training_history.json": "application/json",
    "cpu_verification.json": "application/json",
    "test_metrics.json": "application/json",
    "training_curves.png": "image/png",
    "confusion_matrix.png": "image/png",
}
MODES = ("smoke", "full")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


class JobBusy(Exception):
    pass


class Workbench:
    def __init__(self, project, baseline, inference):
        self.project = project
        self.baseline = baseline
        self.job_root = project / "data" / "workbench"
        self.lock = threading.Lock()
        self.job = None
        self.baseline_inference = inference
        self.active_inference = inference
        self.active_run = "baseline"
        self.active_directory = baseline
        cuda_available = torch.cuda.is_available()
        self.training_device = {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": cuda_available,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        }

    def inference(self):
        with self.lock:
            return self.active_inference

    def activate(self, run):
        if run == "baseline":
            directory = self.baseline
            inference = self.baseline_inference
        elif run == "full":
            directory = self.latest(run)
            if not directory or not read_json(directory / "cpu_verification.json")["passed"]:
                raise ValueError("请先完成完整训练并通过 CPU 加载验证。")
            inference = load_cpu_model(directory / "best_model.pt", directory / "model_config.json")
        else:
            raise ValueError("请选择完成独立测试的模型。")
        with self.lock:
            self.active_inference = inference
            self.active_run = run
            self.active_directory = directory

    def latest(self, mode):
        pointer = self.job_root / f"latest-{mode}.json"
        if pointer.is_file():
            return self.job_root / read_json(pointer)["id"] / mode
        return None

    def artifact(self, run, name):
        if name not in ARTIFACTS:
            return None
        directory = self.baseline if run == "baseline" else self.latest(run) if run in MODES else None
        path = directory / name if directory else None
        if path and path.is_file():
            return path

    def snapshot(self):
        with self.lock:
            job = {**self.job, "log": list(self.job["log"])} if self.job else None
            runs = {}
            for run in ("baseline", *MODES):
                files = {name: self.artifact(run, name) for name in ARTIFACTS}
                if files["model_config.json"]:
                    runs[run] = {
                        "files": [name for name, path in files.items() if path],
                        "metrics": read_json(files["test_metrics.json"]) if files["test_metrics.json"] else None,
                        "history": read_json(files["training_history.json"]),
                        "cpu": read_json(files["cpu_verification.json"]),
                    }
            active_run = self.active_run
            if active_run == "full" and self.active_directory != self.latest("full"):
                active_run = "previous-full"
            prepared = self.latest("prepare")
            verification = read_json(prepared / "dataset_verification.json") if prepared else None
            return {"job": job, "runs": runs, "active_run": active_run,
                    "training_device": self.training_device, "dataset_verification": verification}

    def start(self, settings):
        if not isinstance(settings, dict):
            raise ValueError("任务参数必须为 JSON 对象。")
        mode = settings.get("mode")
        if mode not in ("prepare", *MODES):
            raise ValueError("请选择数据准备、快速验证或完整训练。")
        args = ["--data-dir", str(self.project / "data")]
        if mode == "prepare":
            args.append("--prepare-only")
        else:
            epochs = settings.get("epochs")
            batch = settings.get("batch_size")
            learning_rate = settings.get("learning_rate")
            device = settings.get("device")
            augment = settings.get("augment", False)
            if (type(epochs) is not int or not 1 <= epochs <= 100
                    or type(batch) is not int or not 1 <= batch <= 512
                    or type(learning_rate) not in (int, float) or not 0.000001 <= learning_rate <= 0.1
                    or device not in ("auto", "cpu", "cuda") or type(augment) is not bool):
                raise ValueError("请输入 1–100 轮、1–512 批大小、0.000001–0.1 学习率，并选择训练设备。")
            if device == "cuda" and not self.training_device["cuda_available"]:
                raise ValueError("当前训练环境无法使用 CUDA。请选择 CPU，或检查模型训练页的设备提示并重启演示。")
            args.extend(["--mode", mode, "--epochs", str(epochs), "--batch-size", str(batch),
                         "--learning-rate", str(learning_rate), "--device", device])
            features = self.project / "demo_samples" / "quick_training_features.npz"
            if mode == "smoke" and features.is_file():
                args.extend(["--smoke-features", str(features)])
            if augment:
                args.append("--augment")
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise JobBusy("已有任务运行，请等待当前任务完成。")
            job_id = uuid4().hex
            output = self.job_root / job_id
            output.mkdir(parents=True)
            job = {"id": job_id, "mode": mode, "state": "running", "log": deque(maxlen=80),
                   "epochs": 1 if mode == "smoke" else settings.get("epochs")}
            self.job = job
            command = [sys.executable, "-u", "train_ts3.py", *args, "--output-dir", str(output)]
            threading.Thread(target=self.run, args=(job, command, output), daemon=True).start()
            return job_id

    def run(self, job, command, output):
        env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        env.setdefault("MPLCONFIGDIR", str(self.job_root / "matplotlib"))
        dependency_paths = [str(p) for p in map(Path, sys.path)
                            if p.name in (".cuda-deps", ".torch-deps", ".local-deps")]
        if dependency_paths:
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [*dependency_paths, env.get("PYTHONPATH")]))
        state = "failed"
        try:
            with (output / "run.log").open("w", encoding="utf-8") as log:
                with subprocess.Popen(command, cwd=self.project, env=env, stdout=subprocess.PIPE,
                                      stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                      errors="replace") as process:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        with self.lock:
                            entry = line.rstrip()
                            job["log"].append(entry)
                            if entry.startswith("Training device: "):
                                job["device"] = entry.removeprefix("Training device: ").upper()
                            elif entry.startswith("GPU: "):
                                job["device"] = "CUDA · " + entry.removeprefix("GPU: ").split(" | ", 1)[0]
                    state = "completed" if process.wait() == 0 else "failed"
            if state == "completed":
                pointer = self.job_root / f"latest-{job['mode']}.json"
                temporary = output / "latest.json"
                temporary.write_text(json.dumps({"id": job["id"]}), encoding="utf-8")
                with self.lock:
                    temporary.replace(pointer)
        except OSError as exc:
            state = "failed"
            with self.lock:
                job["log"].append(str(exc))
        finally:
            with self.lock:
                job["state"] = state
