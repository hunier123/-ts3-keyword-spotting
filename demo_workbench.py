"""Run one local TS-3 data or training job at a time."""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import torch

from keyword_model import ARCHITECTURE, SEPARABLE, create_model, load_cpu_model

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
RUN_ID = re.compile(r"[0-9a-f]{32}")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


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
        cuda_available = torch.cuda.is_available()
        self.architectures = {}
        for key in (ARCHITECTURE, SEPARABLE):
            model = create_model(key, 4)
            self.architectures[key] = {"summary": str(model.layers),
                                       "parameters": sum(p.numel() for p in model.parameters())}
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
        else:
            directory = self.run_directory(run)
            if (not directory or directory.name != "full"
                    or not read_json(directory / "cpu_verification.json")["passed"]):
                raise ValueError("请先完成完整训练并通过 CPU 加载验证。")
            inference = load_cpu_model(directory / "best_model.pt", directory / "model_config.json")
            run = directory.parent.name
        with self.lock:
            self.active_inference = inference
            self.active_run = run

    def library(self):
        root = self.job_root / "models"
        return [dict(read_json(file), id=file.parent.name,
                     size=(file.parent / "best_model.pt").stat().st_size,
                     onnx=(file.parent / "model.onnx").is_file())
                for file in root.glob("*/entry.json")]

    def library_action(self, settings):
        action = settings.get("action")
        root = self.job_root / "models"
        if action == "save":
            run = settings.get("run")
            source = self.run_directory(run)
            name = settings.get("name", "").strip()
            if not source or not name or len(name) > 80:
                raise ValueError("请选择已完成模型并输入 1–80 字的名称")
            model_id = uuid4().hex
            target = root / model_id
            target.mkdir(parents=True)
            for file in ("best_model.pt", "model_config.json"):
                shutil.copyfile(source / file, target / file)
            entry = {"name":name,"time":timestamp(),"run":run}
            (target / "entry.json").write_text(json.dumps(entry), encoding="utf8")
            return {"id":model_id}
        model_id = settings.get("id", "")
        if not isinstance(model_id, str) or not RUN_ID.fullmatch(model_id):
            raise ValueError("模型编号无效")
        target = root / model_id
        if not (target / "entry.json").is_file():
            raise ValueError("找不到保存的模型")
        if action == "delete":
            if self.active_run == model_id:
                raise ValueError("请先切换到其他推理模型")
            for file in ("entry.json", "best_model.pt", "model_config.json", "model.onnx"):
                (target / file).unlink(missing_ok=True)
            target.rmdir()
        elif action in ("load", "export"):
            model, config = load_cpu_model(target / "best_model.pt", target / "model_config.json")
            if action == "load":
                with self.lock:
                    self.active_run, self.active_inference = model_id, (model,config)
            else:
                import onnxruntime
                from audio_features import FEATURE_SHAPE
                # On the fixed 8 x 13 feature map this exactly matches adaptive pooling to 2 x 4.
                probe = torch.linspace(0, 1, FEATURE_SHAPE[0]*FEATURE_SHAPE[1]).reshape(1,1,*FEATURE_SHAPE)
                with torch.no_grad():
                    expected = model(probe)
                model.layers[-3] = torch.nn.AvgPool2d((4,4),stride=(4,3))
                path = target / (uuid4().hex + ".tmp")
                try:
                    torch.onnx.export(model, probe, str(path), input_names=["mel"], output_names=["logits"],
                                      opset_version=17, dynamo=False)
                    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                    actual = torch.from_numpy(session.run(None, {"mel":probe.numpy()})[0])
                    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-4)
                    path.replace(target / "model.onnx")
                finally:
                    path.unlink(missing_ok=True)
        else:
            raise ValueError("未知模型操作")
        return {"id":model_id}

    def latest(self, mode):
        pointer = self.job_root / f"latest-{mode}.json"
        if pointer.is_file():
            return self.job_root / read_json(pointer)["id"] / mode
        return None

    def artifact(self, run, name):
        if name not in ARTIFACTS:
            return None
        directory = self.run_directory(run)
        path = directory / name if directory else None
        if path and path.is_file():
            return path

    def run_directory(self, run):
        if run == "baseline":
            return self.baseline
        if run in MODES:
            latest = self.latest(run)
            run = latest.parent.name if latest else None
        if not isinstance(run, str) or not RUN_ID.fullmatch(run):
            return None
        folder = self.job_root / run
        metadata = folder / "run.json"
        if metadata.is_file() and not read_json(metadata).get("finished_at"):
            return None
        for mode in MODES:
            directory = folder / mode
            required = ("best_model.pt", "model_config.json", "training_history.json", "cpu_verification.json")
            if mode == "full":
                required += ("test_metrics.json", "training_curves.png", "confusion_matrix.png")
            if all((directory / name).is_file() for name in required):
                return directory

    def run_summary(self, directory, mode):
        files = [name for name in ARTIFACTS if (directory / name).is_file()]
        history = read_json(directory / "training_history.json")
        metadata = directory.parent / "run.json"
        info = read_json(metadata) if metadata.is_file() else {}
        finished = datetime.fromtimestamp((directory / "training_history.json").stat().st_mtime,
                                          timezone.utc).isoformat()
        return {
            "id": directory.parent.name if mode in MODES else "baseline",
            "mode": mode,
            "files": files,
            "metrics": read_json(directory / "test_metrics.json") if "test_metrics.json" in files else None,
            "history": history,
            "cpu": read_json(directory / "cpu_verification.json"),
            "finished_at": info.get("finished_at", finished),
            "started_at": info.get("started_at"),
            "device": info.get("device") or history.get("settings", {}).get("device"),
        }

    def snapshot(self):
        with self.lock:
            job = {**self.job, "log": list(self.job["log"])} if self.job else None
            runs = {"baseline": self.run_summary(self.baseline, "baseline")}
            if self.job_root.is_dir():
                for folder in sorted(self.job_root.iterdir()):
                    directory = self.run_directory(folder.name)
                    if directory:
                        runs[folder.name] = self.run_summary(directory, directory.name)
            for mode in MODES:
                latest = self.latest(mode)
                if latest and latest.parent.name in runs:
                    runs[mode] = runs[latest.parent.name]
            prepared = self.latest("prepare")
            verification = read_json(prepared / "dataset_verification.json") if prepared else None
            checkpoints = []
            for path in self.job_root.glob("*/full/checkpoint.json"):
                root = path.parents[1]
                if (path.with_name("checkpoint.pt").is_file() and (root / "run.json").is_file()
                        and not read_json(root / "run.json").get("finished_at")):
                    checkpoints.append(dict(read_json(path), id=root.name, saved=path.stat().st_mtime))
            return {"library":self.library(), "checkpoints": sorted(checkpoints, key=lambda c: -c["saved"]), "job": job, "runs": runs, "active_run": self.active_run,
                    "architectures": self.architectures, "training_device": self.training_device, "dataset_verification": verification}

    def start(self, settings):
        if not isinstance(settings, dict):
            raise ValueError("任务参数必须为 JSON 对象。")
        action = settings.get("action")
        if action in ("stop", "delete_checkpoint", "resume"):
            job_id = settings.get("id", "")
            if not isinstance(job_id, str) or not RUN_ID.fullmatch(job_id):
                raise ValueError("检查点编号无效")
            output = self.job_root / job_id
            folder = output / "full"
            with self.lock:
                busy = self.job and self.job["state"] == "running"
                if action == "stop":
                    if not busy or self.job["id"] != job_id or self.job["mode"] != "full":
                        raise ValueError("请选择正在运行的完整训练")
                    (folder / "stop.request").parent.mkdir(exist_ok=True)
                    (folder / "stop.request").touch()
                    return job_id
                if busy:
                    raise JobBusy("请先等待当前任务结束")
                if not (folder / "checkpoint.pt").is_file():
                    raise ValueError("检查点不存在")
                if action == "delete_checkpoint":
                    (folder / "checkpoint.json").unlink(missing_ok=True)
                    (folder / "checkpoint.pt").unlink()
                    return job_id
                if read_json(output / "run.json").get("finished_at"):
                    raise ValueError("该训练已完成")
                (folder / "stop.request").unlink(missing_ok=True)
                original = read_json(output / "command.json")
                if original[1:3] != ["-u", "train_ts3.py"] or original[-2:] != ["--output-dir", str(output)]:
                    raise ValueError("检查点启动参数不匹配")
                command = [sys.executable, *original[1:], "--resume"]
                saved = read_json(folder / "checkpoint.json")
                job = {"id": job_id, "mode":"full", "state":"running", "log":deque(maxlen=80),
                       "epochs":saved["epochs"], "started_at":read_json(output / "run.json")["started_at"]}
                self.job = job
                threading.Thread(target=self.run, args=(job, command, output), daemon=True).start()
                return job_id
        mode = settings.get("mode")
        if mode not in ("prepare", *MODES):
            raise ValueError("请选择数据准备、快速验证或完整训练。")
        prepare = self.latest("prepare")
        previous = read_json(prepare / "dataset_verification.json") if prepare else {}
        directory = previous.get("data_dir") or str(self.project / "data")
        ratios = previous.get("ratios")
        if mode == "prepare":
            directory = settings.get("data_dir") or str(self.project / "data")
            if not Path(directory).is_dir():
                raise ValueError("数据目录不存在，请选择存放官方压缩包的目录")
            if Path(directory).resolve() != (self.project/"data").resolve() and not (Path(directory)/"speech_commands_v0.02.tar.gz").is_file():
                raise ValueError("该目录缺少 speech_commands_v0.02.tar.gz")
            ratios = settings.get("ratios")
        args = ["--data-dir", str(Path(directory).resolve())]
        if ratios is not None:
            if not isinstance(ratios,list) or len(ratios)!=3 or any(type(x) is not int or x<1 for x in ratios) or sum(ratios)!=100:
                raise ValueError("三组比例必须为正整数且总和为 100%")
            args.extend(["--ratios", *map(str,ratios)])
        if mode == "prepare":
            args.append("--prepare-only")
        else:
            architecture = settings.get("architecture", ARCHITECTURE)
            if architecture not in self.architectures:
                raise ValueError("请选择支持的模型架构。")
            args.extend(["--architecture", architecture])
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
            optimizer = settings.get("optimizer", "AdamW")
            scheduler = settings.get("scheduler", "cosine")
            decay = settings.get("weight_decay", 0.01)
            interval = settings.get("checkpoint_interval", 1)
            if (optimizer not in ("AdamW","Adam","SGD") or scheduler not in ("step","cosine")
                    or type(interval) is not int or interval < 1 or type(decay) not in (float,int)
                    or not 0 <= decay <= 1):
                raise ValueError("优化器、衰减或保存间隔无效")
            args.extend(["--optimizer", optimizer, "--scheduler", scheduler, "--weight-decay", str(decay),
                         "--checkpoint-interval", str(interval)])
            features = self.project / "demo_samples" / "quick_training_features.npz"
            if mode == "smoke" and features.is_file():
                args.extend(["--smoke-features", str(features)])
            for name in ("shift", "gain", "noise"):
                if settings.get(name) is True:
                    args.append("--" + name)
            strength = settings.get("strength", 0.5)
            if type(strength) not in (int,float) or not 0 <= strength <= 1:
                raise ValueError("增强强度必须在 0 至 1 之间")
            args.extend(["--strength", str(strength)])
            if augment:
                args.append("--augment")
        with self.lock:
            if self.job and self.job["state"] == "running":
                raise JobBusy("已有任务运行，请等待当前任务完成。")
            job_id = uuid4().hex
            output = self.job_root / job_id
            output.mkdir(parents=True)
            job = {"id": job_id, "mode": mode, "state": "running", "log": deque(maxlen=80),
                   "epochs": 1 if mode == "smoke" else settings.get("epochs"), "started_at": timestamp()}
            if mode in MODES:
                (output / "run.json").write_text(json.dumps({"started_at": job["started_at"]}), encoding="utf-8")
            self.job = job
            command = [sys.executable, "-u", "train_ts3.py", *args, "--output-dir", str(output)]
            (output / "command.json").write_text(json.dumps(command), encoding="utf8")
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
                            if entry.startswith("Epoch "):
                                job.setdefault("epoch_log", []).append(entry)
                            if entry.startswith("Training device: "):
                                job["device"] = entry.removeprefix("Training device: ").upper()
                            elif entry.startswith("GPU: "):
                                job["device"] = "CUDA · " + entry.removeprefix("GPU: ").split(" | ", 1)[0]
                    state = {0: "completed", 75: "paused"}.get(process.wait(), "failed")
            if state == "completed":
                pointer = self.job_root / f"latest-{job['mode']}.json"
                temporary = output / "latest.json"
                temporary.write_text(json.dumps({"id": job["id"]}), encoding="utf-8")
                with self.lock:
                    if job["mode"] in MODES:
                        metadata = output / "completed.json"
                        metadata.write_text(json.dumps({"started_at": job["started_at"],
                                                        "finished_at": timestamp(), "device": job.get("device")}),
                                            encoding="utf-8")
                        metadata.replace(output / "run.json")
                    temporary.replace(pointer)
        except OSError as exc:
            state = "failed"
            with self.lock:
                job["log"].append(str(exc))
        finally:
            with self.lock:
                job["state"] = state
