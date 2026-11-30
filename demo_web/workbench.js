(() => {
  const element = (id) => document.getElementById(id);
  const form = element("train-form");
  const runSelect = element("eval-run");
  const activateModel = element("activate-model");
  const runLabels = {baseline: "初始完整训练", full: "最近一次完整训练", smoke: "最近一次快速验证"};
  const statusLabels = {running: "运行中", completed: "已完成", failed: "运行失败，请查看日志"};
  const metricLabels = {
    go_miss_rate: "go 漏唤醒率",
    go_false_trigger_rate: "go 误唤醒率",
    yes_success_rate_when_awake: "yes 触发成功率",
  };
  let runs = {};
  let activeSection = "inference";
  let requestPending = false;
  let loading = false;
  let activeRun = "baseline";

  for (const button of document.querySelectorAll("[data-section-button]")) {
    button.addEventListener("click", () => {
      const selected = button.dataset.sectionButton;
      if (activeSection === "inference" && selected !== activeSection) stopMicrophone();
      activeSection = selected;
      for (const section of document.querySelectorAll("[data-section]")) {
        section.hidden = section.dataset.section !== selected;
      }
      for (const item of document.querySelectorAll("[data-section-button]")) {
        if (item === button) item.setAttribute("aria-current", "page");
        else item.removeAttribute("aria-current");
      }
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
    element("active-model").textContent = "CPU 推理 · " + (runLabels[activeRun] || "上一次载入的完整训练");
  }

  function renderEvaluation() {
    const name = runSelect.value;
    const run = runs[name];
    const metrics = element("eval-metrics");
    const plots = element("eval-plots");
    const downloads = element("eval-downloads");
    for (const node of [metrics, plots, downloads]) node.replaceChildren();
    if (!run) return;

    const test = run.metrics;
    let summary = "最佳轮次 " + run.history.best_epoch + "。";
    const settings = run.history.settings;
    if (settings) {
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
      const falseByLabel = Object.entries(test.go_false_trigger_by_label);
      const names = {yes: "yes", unknown: "其他词", silence: "静音／背景声"};
      summary += "测试集准确率 " + percent(test.test_accuracy_top1) + "。";
      summary += " go 误唤醒来源为 " + falseByLabel.map(([label, entry]) => {
        return names[label] + " " + entry.count + "/" + entry.total;
      }).join("、") + "。yes 指标以系统已唤醒为前提。";
    } else {
      summary += "快速验证仅使用少量训练和验证样本，用于检查训练与导出流程。";
      const last = run.history.epochs.at(-1);
      summary += " 验证集宏平均召回率 " + percent(last.validation_macro_recall) + "。";
    }
    element("eval-summary").textContent = summary;
    const artifact = (file) => "/artifacts/" + name + "/" + file;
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
      } else {
        progress.hidden = true;
      }
    }
    const status = element(prefix + "-status");
    if (status.textContent !== message) status.textContent = message;
  }

  async function refresh() {
    if (loading) return;
    loading = true;
    try {
      const response = await fetch("/api/workbench");
      if (!response.ok) throw new Error("无法读取项目状态。");
      const data = await response.json();
      activeRun = data.active_run;
      renderTrainingDevice(data.training_device);
      if (JSON.stringify(runs) !== JSON.stringify(data.runs)) {
        runs = data.runs;
        const current = runSelect.value;
        runSelect.replaceChildren();
        for (const [key, label] of Object.entries(runLabels)) {
          if (runs[key]) add(runSelect, "option", label).value = key;
        }
        if (runs[current]) runSelect.value = current;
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
      renderJob(data.job);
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

  form.elements.mode.addEventListener("change", () => {
    const smoke = form.elements.mode.value === "smoke";
    form.elements.epochs.disabled = smoke;
    form.elements.epochs.value = smoke ? 1 : 8;
  });
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    start({
      mode: form.elements.mode.value,
      epochs: form.elements.epochs.valueAsNumber,
      batch_size: form.elements.batch_size.valueAsNumber,
      learning_rate: form.elements.learning_rate.valueAsNumber,
      device: form.elements.device.value,
      augment: form.elements.augment.checked,
    }, "train");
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
    status.textContent = "正在加载到 CPU…";
    try {
      const response = await fetch("/api/model", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({run: runSelect.value}),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error);
      activeRun = result.run;
      element("reset").click();
      status.textContent = "已切换，打开「实时推理」进行识别。";
    } catch (error) {
      status.textContent = error.message;
    } finally {
      renderActiveModel();
    }
  });
  refresh();
  setInterval(() => {
    if (activeSection !== "inference") refresh();
  }, 1400);
})();
