(() => {
  const element = (id) => document.getElementById(id);
  const form = element("train-form");
  const runSelect = element("eval-run");
  const activateModel = element("activate-model");
  const online = document.body.dataset.runtime === "pages";
  const runLabels = {baseline: "初始完整训练", full: online ? "RTX 4060 · 8 轮完整训练" : "最近一次完整训练",
                     smoke: "最近一次快速验证"};
  const statusLabels = {running: "运行中", completed: "已完成", failed: "运行失败，请查看日志"};
  const metricLabels = {
    go_miss_rate: "go 漏唤醒率",
    go_false_trigger_rate: "go 误唤醒率",
    yes_success_rate_when_awake: "yes 触发成功率",
  };
  let runs = {};
  const imported = new Map();
  let artifactUrls = [];
  let activeSection = "inference";
  let requestPending = false;
  let loading = false;
  let activeRun = "baseline";
  let browserJob = null;
  let browserModel = null;
  let browserGpu;

  if (online) {
    element("prepare-data").hidden = true;
    element("prepare-colab").hidden = false;
    element("online-training-links").hidden = false;
  }

  function updateOnlineTrainingControls() {
    if (!online) return;
    if (!form.elements.epochs.disabled) {
      const gpu = form.elements.device.querySelector('option[value="cuda"]');
      gpu.textContent = "CUDA GPU · Colab";
      gpu.disabled = false;
      element("training-device-info").textContent = "完整训练在 Colab 执行。选 CUDA GPU 时，请先切换到 GPU 运行时。";
      element("training-help").textContent = "下载带当前参数的笔记本，上传到 Colab 后运行。完整训练首次需要下载官方数据。";
      element("start-training").textContent = "下载完整训练笔记本";
      return;
    }
    const gpu = form.elements.device.querySelector('option[value="cuda"]');
    browserGpu ??= globalThis.ts3BrowserTraining.getGpuRenderer() || false;
    gpu.textContent = "GPU · WebGL";
    gpu.disabled = !browserGpu;
    if (gpu.disabled && form.elements.device.value === "cuda") form.elements.device.value = "auto";
    element("training-device-info").textContent = browserGpu
      ? `检测到 WebGL 图形设备：${browserGpu}。自动选择优先用 GPU。`
      : "没有检测到可用的硬件 WebGL。快速验证可用本机 CPU。";
    element("training-help").textContent = "快速验证在浏览器实际训练一轮。使用 128 条训练频谱、64 条验证频谱，生成日志并可下载模型。";
    element("start-training").textContent = "开始训练";
    element("train-status").textContent = browserJob ? element("train-status").textContent : "可开始一轮小样本训练。";
  }

  const sectionButtons = [...document.querySelectorAll("[data-section-button]")];
  for (const button of sectionButtons) {
    button.addEventListener("click", () => {
      const selected = button.dataset.sectionButton;
      if (activeSection === "inference" && selected !== activeSection) stopMicrophone();
      activeSection = selected;
      for (const section of document.querySelectorAll("[data-section]")) {
        section.hidden = section.dataset.section !== selected;
      }
      for (const item of sectionButtons) {
        if (item === button) item.setAttribute("aria-current", "page");
        else item.removeAttribute("aria-current");
      }
      if (online) window.history.replaceState(null, "", "#" + selected);
      if (selected === "training") updateOnlineTrainingControls();
      refresh();
    });
  }

  function add(parent, tag, value) {
    const child = document.createElement(tag);
    if (value !== undefined) child.textContent = value;
    parent.append(child);
    return child;
  }

  const percent = (fraction) => (fraction * 100).toFixed(2) + "%";

  function renderTrainingDevice(device) {
    const cudaOption = form.elements.device.querySelector('option[value="cuda"]');
    cudaOption.disabled = !device.cuda_available;
    if (!device.cuda_available && form.elements.device.value === "cuda") {
      form.elements.device.value = "auto";
    }
    const label = element("training-device-info");
    if (device.cuda_available) {
      label.textContent = `${device.gpu_name} · CUDA ${device.cuda_version} · 自动选择将使用 GPU。`;
    } else {
      const reason = device.cuda_version
        ? "PyTorch 无法访问 NVIDIA GPU，请检查驱动和设备。"
        : "当前安装的是 CPU 版 PyTorch。安装 CUDA 版后重启演示即可重新检测。";
      label.textContent = `${reason} 自动选择将使用 CPU。`;
    }
  }

  function renderActiveModel() {
    const selected = runSelect.value;
    activateModel.hidden = !runs[selected]?.metrics;
    activateModel.disabled = selected === activeRun;
    activateModel.textContent = selected === activeRun ? "正在用于实时推理" : "用于实时推理";
    element("active-model").textContent = (online ? "浏览器推理 · " : "CPU 推理 · ") +
      (runLabels[activeRun] || "上一次载入的完整训练");
  }

  function renderEvaluation() {
    const name = runSelect.value;
    const run = imported.get(name) || runs[name];
    const metrics = element("eval-metrics");
    const plots = element("eval-plots");
    const downloads = element("eval-downloads");
    for (const node of [metrics, plots, downloads]) node.replaceChildren();
    artifactUrls.forEach((url) => URL.revokeObjectURL(url));
    artifactUrls = [];
    if (!run) return;

    const test = run.metrics;
    let summary = "最佳轮次 " + run.history.best_epoch + "。";
    const settings = run.history.settings;
    if (typeof settings?.device === "string") {
      summary += " 训练设置为 " + settings.device.toUpperCase() + "、批大小 " + settings.batch_size +
        "、学习率 " + settings.learning_rate + "、频谱遮挡" + (settings.augmentation ? "开启。" : "关闭。");
    }
    if (run.cpu.passed) summary += "已验证 CPU 可加载导出的模型。";
    if (test) {
      for (const [key, label] of Object.entries(metricLabels)) {
        const entry = test[key];
        const card = add(metrics, "div");
        add(card, "strong", percent(entry.rate));
        add(card, "span", label + " · " + entry.count + "/" + entry.total);
      }
      const falseByLabel = Object.entries(test.go_false_trigger_by_label || {}).filter(
        ([label, value]) => ["yes", "unknown", "silence"].includes(label) && Number.isInteger(value?.count));
      const names = {yes: "yes", unknown: "其他词", silence: "静音／背景声"};
      summary += "测试集准确率 " + percent(test.test_accuracy_top1) + "。";
      if (falseByLabel.length) summary += " go 误唤醒来源为 " + falseByLabel.map(([label, entry]) => {
        return names[label] + " " + entry.count + "/" + entry.total;
      }).join("、") + "。";
      summary += "yes 指标以系统已唤醒为前提。";
    } else {
      summary += "快速验证仅使用少量训练和验证样本，用于检查训练与导出流程。";
      const last = run.history.epochs.at(-1);
      summary += " 验证集宏平均召回率 " + percent(last.validation_macro_recall) + "。";
    }
    element("eval-summary").textContent = summary;
    const artifact = (file) => {
      if (!run.blobs) return (online ? "./artifacts/" : "/artifacts/") + name + "/" + file;
      const url = URL.createObjectURL(run.blobs[file]);
      artifactUrls.push(url);
      return url;
    };
    for (const [file, label] of [["training_curves.png", "训练损失与验证召回率"], ["confusion_matrix.png", "独立测试集混淆矩阵"]]) {
      if (!run.files.includes(file)) continue;
      const figure = add(plots, "figure");
      const image = add(figure, "img");
      image.src = artifact(file);
      image.alt = label;
      add(figure, "figcaption", label);
    }
    for (const [file, label] of [["best_model.pt", "下载 PyTorch 权重"], ["model_config.json", "下载模型配置"], ["training_history.json", "训练记录 JSON"], ["test_metrics.json", "测试结果 JSON"]]) {
      if (!run.files.includes(file)) continue;
      const link = add(downloads, "a", label);
      link.href = artifact(file);
      link.download = file;
    }
  }

  function renderJob(job) {
    const busy = job && job.state === "running";
    element("prepare-data").disabled = Boolean(busy) || requestPending;
    element("start-training").disabled = Boolean(busy) || requestPending;
    if (!job) return;
    const preparing = job.mode === "prepare";
    const prefix = preparing ? "prepare" : "train";
    const label = preparing ? "数据准备" : runLabels[job.mode].replace("最近一次", "");
    const log = element(prefix + "-log");
    const content = job.log.join("\n");
    if (log.textContent !== content) {
      log.textContent = content;
      log.scrollTop = log.scrollHeight;
    }
    log.hidden = !content;
    const progress = element("train-progress");
    let message = label + " · " + statusLabels[job.state];
    if (!preparing) {
      const epochs = job.log.map((line) => /^Epoch (\d+)\/(\d+) /.exec(line)).filter(Boolean);
      if (epochs.length) {
        progress.max = Number(epochs.at(-1)[2]);
        progress.value = Number(epochs.at(-1)[1]);
        progress.hidden = false;
        message += " · " + progress.value + "/" + progress.max + " 轮";
      } else if (job.progress && busy) {
        progress.max = 128;
        progress.value = Number(job.progress.split("/")[0]);
        progress.hidden = false;
        message += " · " + job.progress;
      } else {
        progress.hidden = true;
      }
    }
    const status = element(prefix + "-status");
    if (status.textContent !== message) status.textContent = message;
  }

  async function refresh() {
    if (loading || (online && Object.keys(runs).length)) return;
    loading = true;
    try {
      const response = await fetch(online ? "./workbench.json" : "/api/workbench");
      if (!response.ok) throw new Error("无法读取项目状态。");
      const data = await response.json();
      if (!online) {
        activeRun = data.active_run;
        renderTrainingDevice(data.training_device);
      }
      if (JSON.stringify(runs) !== JSON.stringify(data.runs)) {
        runs = data.runs;
        const current = runSelect.value;
        runSelect.replaceChildren();
        for (const [key, label] of Object.entries(runLabels)) {
          if (runs[key]) add(runSelect, "option", label).value = key;
        }
        for (const run of imported.values()) add(runSelect, "option", run.name).value = run.id;
        if (runs[current] || imported.has(current)) runSelect.value = current;
        const counts = (runs.full || runs.baseline)?.metrics?.dataset_counts;
        const body = element("dataset-counts");
        body.replaceChildren();
        for (const [key, label] of [["train", "训练集"], ["validation", "验证集"], ["test", "测试集"]]) {
          if (!counts?.[key]) continue;
          const row = add(body, "tr");
          add(row, "th", label).scope = "row";
          for (const label of ["go", "yes", "unknown", "silence"]) {
            add(row, "td", counts[key][label].toLocaleString("zh-CN"));
          }
        }
        renderEvaluation();
      }
      renderJob(online ? browserJob : data.job);
      renderActiveModel();
    } catch (error) {
      const targets = {data: "prepare-status", training: "train-status", evaluation: "eval-summary"};
      if (targets[activeSection]) element(targets[activeSection]).textContent = error.message;
    } finally {
      loading = false;
    }
  }

  async function start(settings, prefix) {
    if (requestPending) return;
    requestPending = true;
    element("prepare-data").disabled = true;
    element("start-training").disabled = true;
    element(prefix + "-status").textContent = "正在启动任务…";
    try {
      const response = await fetch("/api/jobs", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify(settings),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error);
    } catch (error) {
      element(prefix + "-status").textContent = error.message;
      element("prepare-data").disabled = false;
      element("start-training").disabled = false;
    } finally {
      requestPending = false;
    }
    refresh();
  }

  async function downloadNotebook(settings) {
    const status = element("train-status");
    const button = element("start-training");
    button.disabled = true;
    try {
      const response = await fetch("./training.ipynb");
      if (!response.ok) throw new Error("无法下载训练笔记本，请重试。");
      const notebook = await response.json();
      const setup = notebook.cells.find((cell) => cell.id === "ts3-train-2");
      const line = setup.source.findIndex((part) => part.startsWith("TRAINING_OPTIONS = "));
      if (line < 0) throw new Error("笔记本配置不可用，请打开默认训练笔记本。");
      setup.source[line] = "TRAINING_OPTIONS = json.loads(" + JSON.stringify(JSON.stringify(settings)) + ")\n";
      if (settings.device === "cpu") delete notebook.metadata.accelerator;
      const url = URL.createObjectURL(new Blob([JSON.stringify(notebook, null, 2)], {type: "application/json"}));
      const link = document.createElement("a");
      link.href = url;
      link.download = "ts3_training_" + settings.mode + ".ipynb";
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
      status.textContent = "已下载 ts3_training_full.ipynb。打开 Colab 后选择「文件 → 上传笔记本」，上传后运行全部单元格。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      button.disabled = false;
    }
  }

  async function startBrowserTraining(settings) {
    if (requestPending) return;
    const download = element("export-browser-model");
    requestPending = true;
    form.elements.mode.disabled = true;
    download.hidden = true;
    browserJob = {mode: "smoke", state: "running", log: []};
    try {
      const model = await globalThis.ts3BrowserTraining.train(settings, (line, progress) => {
        browserJob.log.push(line);
        browserJob.progress = progress;
        renderJob(browserJob);
      });
      browserModel?.dispose();
      browserModel = model;
      browserJob.state = "completed";
      download.hidden = false;
    } catch (error) {
      browserJob.log.push(error.message || "训练未完成。");
      browserJob.state = "failed";
      download.hidden = !browserModel;
    } finally {
      form.elements.mode.disabled = false;
      requestPending = false;
      renderJob(browserJob);
    }
  }

  element("export-browser-model").addEventListener("click", async () => {
    if (!browserModel) return;
    try {
      await browserModel.save("downloads://ts3-browser-cnn");
    } catch (error) {
      element("train-status").textContent = "模型保存失败。" + error.message;
    }
  });

  form.elements.mode.addEventListener("change", () => {
    const smoke = form.elements.mode.value === "smoke";
    form.elements.epochs.disabled = smoke;
    form.elements.epochs.value = smoke ? 1 : 8;
    updateOnlineTrainingControls();
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const settings = {
      mode: form.elements.mode.value,
      epochs: form.elements.epochs.valueAsNumber,
      batch_size: form.elements.batch_size.valueAsNumber,
      learning_rate: form.elements.learning_rate.valueAsNumber,
      device: form.elements.device.value,
      augment: form.elements.augment.checked,
    };
    if (online && settings.mode === "smoke") startBrowserTraining(settings);
    else if (online) downloadNotebook(settings);
    else start(settings, "train");
  });
  element("prepare-data").addEventListener("click", () => start({mode: "prepare"}, "prepare"));
  runSelect.addEventListener("change", () => {
    element("activation-status").textContent = "";
    renderEvaluation();
    renderActiveModel();
  });
  activateModel.addEventListener("click", async () => {
    activateModel.disabled = true;
    const status = element("activation-status");
    status.textContent = online ? "正在加载浏览器模型…" : "正在加载到 CPU…";
    try {
      const run = runSelect.value;
      if (online) await globalThis.ts3SelectBrowserModel(run);
      else {
        const response = await fetch("/api/model", {
          method: "POST", headers: {"Content-Type": "application/json"},
          body: JSON.stringify({run}),
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error);
      }
      activeRun = run;
      element("reset").click();
      status.textContent = "已切换，打开「实时推理」进行识别。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      renderActiveModel();
    }
  });
  sectionButtons.find((button) => "#" + button.dataset.sectionButton === window.location.hash)?.click();
  if (online) {
    element("eval-import").hidden = false;
    const input = element("eval-files");
    const status = element("eval-import-status");
    const importer = globalThis.ts3EvaluationImport;
    const restore = importer.records().then((records) => {
      for (const record of records) {
        imported.set(record.id, record);
        add(runSelect, "option", record.name).value = record.id;
      }
    }).catch(() => { status.textContent = "浏览器存储不可用，导入记录仅保留到页面关闭。"; });
    input.addEventListener("change", async () => {
      const files = [...input.files];
      if (!files.length) return;
      input.disabled = true;
      try {
        await restore;
        const run = await importer.read(files);
        run.id = "import-" + crypto.randomUUID();
        run.name = "导入 · " + (files.length === 1 && /\.zip$/i.test(files[0].name)
          ? files[0].name.replace(/\.zip$/i, "") : "完整训练") + " · " + new Date().toLocaleTimeString("zh-CN");
        imported.set(run.id, run);
        add(runSelect, "option", run.name).value = run.id;
        runSelect.value = run.id;
        renderEvaluation();
        renderActiveModel();
        status.textContent = "已导入，仅保存在当前浏览器。";
        await importer.records(run).catch(() => { status.textContent = "已导入，本次页面关闭后不会保留。"; });
      } catch (error) {
        status.textContent = "导入失败。" + error.message;
      } finally {
        input.value = "";
        input.disabled = false;
      }
    });
  }
  refresh();
  if (!online) setInterval(() => {
    if (activeSection !== "inference") refresh();
  }, 1400);
})();
