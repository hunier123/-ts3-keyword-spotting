(() => {
  const element = (id) => document.getElementById(id);
  const form = element("train-form");
  const runSelect = element("eval-run");
  const activateModel = element("activate-model");
  const online = document.body.dataset.runtime === "pages";
  let architectures = {};
  const cards = element("architecture-cards");
  function renderArchitecture() {
    for (const option of cards.querySelectorAll("input")) {
      const info = architectures[option.value];
      let badge = option.parentNode.querySelector("output");
      if (info && !badge) {badge=document.createElement("output");option.parentNode.append(badge);}
      if (info) badge.textContent=info.parameters.toLocaleString()+" 个参数";
    }
    const selected = cards.querySelector(":checked");
    const info = architectures[selected.value];
    element("architecture-summary").textContent = [
      "输入 64 × 101 对数梅尔频谱", "输出 go / yes / unknown / silence",
      info ? info.parameters + " 个参数" : "",
      info?.summary || "卷积与归一化 → ReLU → 平均池化 → 四分类输出"
    ].filter(Boolean).join("\n");
  }
  cards.addEventListener("change", renderArchitecture);
  if (online) cards.querySelector('[value="keyword_ds_cnn_v1"]').disabled = true;
  renderArchitecture();
  const runLabels = {baseline: "初始完整训练", full: online ? "RTX 4060 · 8 轮完整训练" : "最近一次完整训练",
                     smoke: "最近一次快速验证"};
  const statusLabels = {running: "运行中", completed: "已完成", paused:"已暂停，可从检查点续训", failed: "运行失败，请查看日志"};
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
  let browserRun = null;
  let watchedRun = null;
  let browserGpu;
  const previewObserver = new IntersectionObserver(async entries => {
    for (const entry of entries.filter(item => item.isIntersecting)) {
      const canvas = entry.target;
      previewObserver.unobserve(canvas);
      let audio;
      try {
        audio = new OfflineAudioContext(1,16000,16000);
        const file = await fetch(canvas.nextElementSibling.src);
        if (!file.ok) throw Error("音频加载失败");
        const decoded = await audio.decodeAudioData(await file.arrayBuffer());
        const pcm = decoded.getChannelData(0), ctx = canvas.getContext("2d");
        ctx.strokeStyle = "#2563eb"; ctx.beginPath();
        for (let x=0; x<canvas.width; x++) {
          const samples = pcm.subarray(Math.floor(x*pcm.length/canvas.width), Math.floor((x+1)*pcm.length/canvas.width));
          ctx.moveTo(x,24-23*Math.max(...samples)); ctx.lineTo(x,24-23*Math.min(...samples));
        }
        ctx.stroke();
      } catch(error) {canvas.replaceWith(document.createTextNode(error.message));}
    }
  });
  document.querySelectorAll(".sample-preview canvas").forEach(canvas=>previewObserver.observe(canvas));
  let datasetView;
  let augmentation = {};
  const ratioControls = [...element("ratios").querySelectorAll("input")];
  const ratioValues = () => ratioControls.map(control=>control.valueAsNumber);
  function showRatios() {element("ratios").querySelector("output").textContent = ratioValues().join("% / ")+"%";}
  element("ratios").oninput = showRatios;
  showRatios();
  element("split-mode").onchange = () => {element("ratios").hidden = element("split-mode").value!=="custom";};
  element("data-batch").oninput = event => {form.elements.batch_size.value = event.target.value;};
  form.elements.batch_size.oninput = event => {element("data-batch").value = event.target.value;};
  element("apply-aug").onclick = () => {
    augmentation = Object.fromEntries([...element("aug-options").querySelectorAll("[type=checkbox]")].map(box=>[box.value,box.checked]));
    augmentation.strength = element("aug-strength").valueAsNumber;
    form.elements.augment.checked = augmentation.augment;
    element("aug-options").querySelector("output").textContent = "已应用到下一次训练";
  };
  function prepareDataset(custom) {
    const ratios = custom && element("split-mode").value==="custom" ? ratioValues() : null;
    if (ratios && ratios.reduce((a,b)=>a+b,0)!==100) {
      element("load-message").textContent = "训练、验证和测试比例之和须为 100%"; return;
    }
    if (online) {
      element("dataset-details").hidden=false;
      element("load-message").textContent="已加载随站点发布的数据统计和语音样本";
    } else {
      element("load-message").textContent="正在核验本地数据…";
      start({mode:"prepare",data_dir:element("data-directory").value.trim(),ratios},"prepare");
    }
  }
  element("load-dataset").onclick = () => prepareDataset(false);
  if (online) {
    element("split-mode").disabled = element("data-directory").disabled = true;
    element("aug-options").disabled = true;
    element("aug-options").querySelector("output").textContent = "增强组合可在本机完整版设置，浏览器训练页支持频谱遮挡。";
  }

  if (online) {
    element("prepare-data").hidden = true;
    element("prepare-colab").hidden = false;
    element("online-training-links").hidden = false;
    form.elements.mode.options[0].textContent = "浏览器本机训练 · 小样本";
    form.elements.mode.options[1].textContent = "Colab · 完整训练与测试";
    form.elements.epochs.disabled = false;
    form.elements.epochs.value = 3;
  }

  element("native-options").hidden = online;
  async function checkpointAction(action, id) {
    try {
      const response = await fetch("/api/jobs", {method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({action,id})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      await refresh();
    } catch(error) {element("train-status").textContent = error.message;}
  }
  let library = [];
  async function libraryAction(action,id) {
    const status = element("library-status");
    try {
      status.textContent = "正在处理…";
      const response = await fetch("/api/library", {method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({action,id,name:element("model-name").value,run:runSelect.value})});
      const data = await response.json();
      if (!response.ok) throw Error(data.error);
      await refresh();
      status.textContent = action === "load" ? "推理模型已加载" : "操作完成";
    } catch(error) {status.textContent = error.message;}
  }
  element("save-named").onclick = () => libraryAction("save");
  element("export-onnx").onclick = () => libraryAction("export",element("library-select").value);
  element("refresh-models").onclick = refresh;
  function renderLibrary(items) {
    element("save-source").textContent = "当前评估记录 · " + (runSelect.selectedOptions[0]?.textContent || "请选择训练记录");
    const list = element("library-list");
    const key = JSON.stringify(items);
    if (list.dataset.key === key) return;
    library = items;
    list.dataset.key = key;
    list.replaceChildren();
    const select = element("library-select");
    const previous = select.value;
    select.replaceChildren();
    for (const item of items) {
      add(select,"option",item.name).value = item.id;
      const row = add(list,"p");
      add(row,"strong",item.name + " · " + (item.size/1024).toFixed(1) + " KB · " + new Date(item.time).toLocaleString());
      for (const [action,label] of [["load","加载"],["delete","删除"]])
        add(row,"button",label).onclick = () => libraryAction(action,item.id);
      for (const file of ["best_model.pt","model_config.json",...(item.onnx?["model.onnx"]:[])]) {
        const link = add(row,"a","下载 " + file);
        link.href = "/models/"+item.id+"/"+file;
        link.download = item.name + "-" + file;
      }
    }
    if (items.some(item=>item.id===previous)) select.value=previous;
  }
  if (online) {
    const storageKey = "ts3-named-browser-models";
    let links = [];
    const paint = () => {
      try {links = JSON.parse(localStorage.getItem(storageKey) || "[]");}
      catch {links=[];}
      const list = element("library-list");
      list.replaceChildren();
      for (const item of links) {
        const source = imported.get(item.run);
        if (!source) continue;
        const row = add(list,"p");
        add(row,"strong",item.name+" · "+(Object.values(source.blobs).reduce((sum,blob)=>sum+blob.size,0)/1024).toFixed(1)+" KB · "+new Date(item.time).toLocaleString());
        add(row,"button","加载").onclick = async () => {
          try {await globalThis.ts3SelectBrowserModel(source.id,source.blobs); activeRun=source.id;
            renderActiveModel();element("library-status").textContent="已加载 "+item.name;}
          catch(error){element("library-status").textContent=error.message;}
        };
        add(row,"button","下载").onclick = () => {runSelect.value=source.id;renderEvaluation();sectionButtons.find(b=>b.dataset.sectionButton==="evaluation").click();};
        add(row,"button","删除").onclick = () => {localStorage.setItem(storageKey,JSON.stringify(links.filter(link=>link.id!==item.id)));paint();};
      }
    };
    element("refresh-models").onclick = paint;
    element("save-named").onclick = () => {
      const name=element("model-name").value.trim(), run=runSelect.value;
      if (!name || !imported.get(run)?.blobs?.["weights.bin"]) {
        element("library-status").textContent="请先在结果评估选择浏览器训练记录，并输入模型名称";return;
      }
      links.push({id:crypto.randomUUID(),name,run,time:Date.now()});
      localStorage.setItem(storageKey,JSON.stringify(links));paint();
    };
    document.querySelector('[data-section-button=models]').addEventListener("click",paint);
    for (const id of ["export-onnx","library-select"]) element(id).disabled = true;
    element("library-status").textContent = "浏览器模型保存在本机，ONNX 导出请使用本机 PyTorch 版。";
  }
  function renderCheckpoints(data) {
    const stop = element("stop-training");
    stop.hidden = !(data.job?.mode === "full" && data.job.state === "running");
    stop.onclick = () => checkpointAction("stop", data.job.id);
    const list = element("checkpoint-list");
    const key = JSON.stringify(data.checkpoints || []);
    if (list.dataset.snapshot === key) return;
    list.dataset.snapshot = key;
    list.replaceChildren();
    for (const item of data.checkpoints || []) {
      const card = add(list,"article");
      add(card,"h3","检查点 · " + item.id);
      add(card,"p",item.epoch + "/" + item.epochs + " 轮 · 最佳验证准确率 " +
        (item.best_accuracy*100).toFixed(2) + "% · " + new Date(item.saved*1000).toLocaleString());
      for (const [action,label] of [["resume","断点续训"],["delete_checkpoint","删除检查点"]]) {
        add(card,"button",label).onclick = () => checkpointAction(action,item.id);
      }
    }
  }
  function updateOnlineTrainingControls() {
    if (!online) return;
    if (form.elements.mode.value === "full") {
      const gpu = form.elements.device.querySelector('option[value="cuda"]');
      gpu.textContent = "CUDA GPU · Colab";
      gpu.disabled = false;
      element("training-device-info").textContent = "完整训练在 Colab 执行。选 CUDA GPU 时，请先切换到 GPU 运行时。";
      element("training-help").textContent = "下载带当前参数的笔记本，上传到 Colab 后运行。完整训练首次需要下载官方数据。";
      element("start-training").textContent = "下载完整训练笔记本";
      element("train-status").textContent = "配置后可下载 Colab 训练笔记本。";
      for (const id of ["actual-training-device", "train-progress", "train-log", "export-browser-model"]) {
        element(id).hidden = true;
      }
      return;
    }
    const gpu = form.elements.device.querySelector('option[value="cuda"]');
    browserGpu ??= globalThis.ts3BrowserTraining.getGpuRenderer() || false;
    gpu.textContent = "GPU · WebGL";
    element("sidebar-runtime").textContent = "浏览器 · "+(browserGpu || "CPU");
    gpu.disabled = !browserGpu;
    if (gpu.disabled && form.elements.device.value === "cuda") form.elements.device.value = "auto";
    element("training-device-info").textContent = browserGpu
      ? `检测到 WebGL 图形设备：${browserGpu}。自动选择优先用 GPU。`
      : "没有检测到可用的硬件 WebGL。快速验证可用本机 CPU。";
    element("training-help").textContent = "浏览器在本机使用 128 条训练频谱和 64 条验证频谱，按设置连续训练多轮。完成后可下载模型。";
    element("start-training").textContent = "开始训练";
    if (browserJob) renderJob(browserJob);
    else element("train-status").textContent = "选择轮数后可以开始训练。";
    element("export-browser-model").hidden = !browserRun || browserJob?.state === "running";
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
      window.history.replaceState(null, "", "#" + selected);
      if (selected === "configuration" && online && !architectures.keyword_cnn_v1) {
        globalThis.ts3BrowserTraining.describe().then(info => {architectures.keyword_cnn_v1=info;renderArchitecture();})
          .catch(error => {element("architecture-summary").textContent=error.message;});
      }
      if (selected === "training") updateOnlineTrainingControls();
      refresh();
    });
  }

  for (const button of document.querySelectorAll("[data-open-section]")) {
    button.addEventListener("click", () => {
      sectionButtons.find((tab) => tab.dataset.sectionButton === button.dataset.openSection)?.click();
    });
  }

  function add(parent, tag, value) {
    const child = document.createElement(tag);
    if (value !== undefined) child.textContent = value;
    parent.append(child);
    return child;
  }

  const percent = (fraction) => (fraction * 100).toFixed(2) + "%";

  function renderDataset(counts, verification) {
    const view = JSON.stringify([counts, verification]);
    if (view === datasetView) return;
    datasetView = view;
    const body = element("dataset-counts");
    const caption = element("dataset-caption");
    const status = element("dataset-verification");
    body.replaceChildren();
    caption.textContent = verification
      ? "最近一次本机核验的数据划分，单位为片段"
      : "完整训练记录中的数据划分，单位为片段";
    status.hidden = !verification;
    status.textContent = verification
      ? "核验通过。官方清单、说话人隔离、背景录音分组与本地特征缓存一致。"
      : "";
    if (!counts) return;
    const labels = ["go", "yes", "unknown", "silence"];
    const splits = [["train", "训练集"], ["validation", "验证集"], ["test", "测试集"]];
    const totals = splits.map(([key]) => labels.reduce((sum, label) => sum + counts[key][label], 0));
    const total = totals.reduce((sum, count) => sum + count, 0);
    const info = element("dataset-info");
    info.replaceChildren();
    const headline = add(info,"div");
    add(headline,"strong",total.toLocaleString()+" 个音频片段");
    add(headline,"strong",labels.length+" 个类别");
    for (const label of labels) add(info,"span",label+" "+splits.reduce((s,[key])=>s+counts[key][label],0).toLocaleString());
    element("split-totals").replaceChildren();
    if (verification) {
      status.textContent = (verification.ratios ? "自定义目标比例 "+verification.ratios.join("/") : "官方划分") +
        " · 已核验说话人和背景录音跨集合重叠均为 0";
    }
    for (const [index, [key, name]] of splits.entries()) {
      add(element("split-totals"),"strong",name+" "+totals[index].toLocaleString()+" · "+percent(totals[index]/total));
      const row = add(body, "tr");
      add(row, "th", name).scope = "row";
      add(row, "td", totals[index].toLocaleString("zh-CN"));
      add(row, "td", percent(totals[index] / total));
      for (const label of labels) add(row, "td", counts[key][label].toLocaleString("zh-CN"));
    }
  }

  function renderTrainingDevice(device) {
    element("sidebar-runtime").textContent = "PyTorch "+device.torch_version+" · "+(device.gpu_name || "CPU");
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

  function runName(id) {
    const saved = library.find(item => item.id === id);
    if (saved) return saved.name;
    if (runLabels[id]) return runLabels[id];
    const run = imported.get(id) || runs[id];
    const label = run?.mode === "full" ? "本机完整训练" : "本机快速验证";
    return run?.name || (run ? label + " · " + new Date(run.finished_at).toLocaleString("zh-CN") : "历史模型");
  }

  function refreshRunChoices(selection = runSelect.value) {
    const saved = [...Object.entries(runs), ...imported.entries()]
      .filter(([id, run]) => run && (online || !["full", "smoke"].includes(id)));
    saved.sort(([, a], [, b]) => (b.finished_at || "").localeCompare(a.finished_at || ""));
    const newest = saved.find(([id, run]) => id !== "baseline" && run.finished_at)?.[0];
    runSelect.replaceChildren();
    for (const [id] of saved) {
      add(runSelect, "option", (id === newest ? "最近完成 · " : "") + runName(id)).value = id;
    }
    if (saved.some(([id]) => id === selection)) runSelect.value = selection;
    else if (newest) runSelect.value = newest;
    renderEvaluation();
    renderActiveModel();
  }

  function showCompletedRun(id) {
    refreshRunChoices(id);
    if (activeSection === "training") {
      sectionButtons.find((button) => button.dataset.sectionButton === "evaluation").click();
      element("evaluation-title").focus();
    }
  }

  function renderActiveModel() {
    const selected = runSelect.value;
    activateModel.hidden = !(online && imported.get(selected)?.blobs?.["weights.bin"]) && !runs[selected]?.metrics || (!online && selected !== "baseline" && !runs[selected]?.cpu?.passed);
    activateModel.disabled = selected === activeRun;
    activateModel.textContent = selected === activeRun ? "正在用于实时推理" : "用于实时推理";
    element("active-model").textContent = (online ? "浏览器推理 · " : "CPU 推理 · ") +
      runName(activeRun);
  }

  function drawValidationChart(plots, epochs, title, series, ceiling) {
    const figure = add(plots, "figure");
    add(figure, "figcaption", title);
    const canvas = add(figure, "canvas");
    canvas.width = 600;
    canvas.height = 230;
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", title + "。各轮精确数值见下表。");
    const ctx = canvas.getContext("2d");
    const left = 52, right = 575, top = 14, bottom = 194;
    const maximum = ceiling || Math.max(0.01, ...series.flatMap(({key}) => epochs.map((row) => row[key])));
    const step = (right - left) / Math.max(epochs.length - 1, 1);
    ctx.font = "13px sans-serif";
    ctx.textAlign = "right";
    for (let tick = 0; tick <= 4; tick++) {
      const ratio = tick / 4;
      const y = bottom - ratio * (bottom - top);
      ctx.strokeStyle = "#dce4ee";
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillStyle = "#465b74";
      ctx.fillText(ceiling ? Math.round(100 * ratio) + "%" : (maximum * ratio).toFixed(2), left - 8, y + 4);
    }
    for (const {key, color, label} of series) {
      const points = epochs.map((row, i) => [left + i * step, bottom - row[key] / maximum * (bottom - top)]);
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (const [i, point] of points.entries()) {
        if (i) ctx.lineTo(...point);
        else ctx.moveTo(...point);
      }
      ctx.stroke();
      for (const [x, y] of points) {
        ctx.beginPath();
        ctx.arc(x, y, 3, 0, Math.PI * 2);
        ctx.fill();
      }
      const legend = add(figure, "span", label);
      legend.className = key === "validation_loss" ? "chart-legend validation" : "chart-legend";
    }
    ctx.textAlign = "center";
    ctx.fillStyle = "#465b74";
    ctx.fillText("训练轮次", (left + right) / 2, 224);
    ctx.fillText("1", left, 213);
    if (epochs.length > 1) ctx.fillText(String(epochs.length), right, 213);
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
    const rows = element("eval-epochs");
    rows.replaceChildren();
    element("eval-epoch-table").hidden = true;
    element("eval-summary").textContent = "";
    if (!run) return;

    const epochs = Array.isArray(run.history.epochs) ? run.history.epochs : [];
    element("eval-epoch-table").hidden = !epochs.length;
    for (const epoch of epochs) {
      const row = add(rows, "tr");
      add(row, "th", String(epoch.epoch)).scope = "row";
      for (const loss of [epoch.train_loss, epoch.validation_loss]) {
        add(row, "td", Number.isFinite(loss) ? loss.toFixed(4) : "—");
      }
      for (const score of [epoch.validation_accuracy, epoch.validation_macro_recall]) {
        add(row, "td", Number.isFinite(score) ? percent(score) : "—");
      }
    }
    const test = run.metrics;
    const summaryParts = [];
    if (run.finished_at) summaryParts.push("完成于 " + new Date(run.finished_at).toLocaleString("zh-CN"));
    if (epochs.length) summaryParts.push(epochs.length + " 轮");
    if (run.device) summaryParts.push(run.device);
    let summary = summaryParts.length ? summaryParts.join(" · ") + "。" : "";
    if (run.history.best_epoch) summary += "最佳轮次 " + run.history.best_epoch + "。";
    const settings = run.history.settings;
    if (typeof settings?.device === "string") {
      const device = settings.requested_device || settings.device;
      const selectedDevice = {auto: "自动选择", cpu: "CPU", cuda: run.blobs?.["weights.bin"] ? "WebGL GPU" : "CUDA GPU"}[device] || device;
      if (settings.architecture) summary += " 架构 " + settings.architecture + "。";
      if (settings.ratios || settings.split) summary += " 数据划分 " + (settings.split || (settings.ratios==="None" ? "官方清单" : settings.ratios)) + "。";
      summary += " 设备设置 " + selectedDevice + "、批大小 " + settings.batch_size +
        "、学习率 " + settings.learning_rate + "、频谱遮挡" + (settings.augmentation ? "开启。" : "关闭。");
    }
    if (run.cpu?.passed) summary += "已验证 CPU 可加载导出的模型。";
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
      summary += "小样本训练 · 验证集指标。";
      const last = epochs.at(-1);
      if (last) {
        for (const [value, label] of [[last.validation_accuracy, "末轮验证准确率"],
                                      [last.validation_macro_recall, "末轮验证宏平均召回率"]]) {
          if (!Number.isFinite(value)) continue;
          const card = add(metrics, "div");
          add(card, "strong", percent(value));
          add(card, "span", label);
        }
        drawValidationChart(plots, epochs, "训练与验证损失", [
          {key: "train_loss", color: "#2854b6", label: "训练损失"},
          {key: "validation_loss", color: "#b54968", label: "验证损失"},
        ]);
        const score = Number.isFinite(last.validation_accuracy) ? "validation_accuracy" : "validation_macro_recall";
        drawValidationChart(plots, epochs, "验证集表现", [
          {key: score, color: "#2854b6", label: score === "validation_accuracy" ? "验证准确率" : "验证宏平均召回率"},
        ], 1);
      }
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
    for (const [file, label] of [["model.json", "下载 TensorFlow.js 模型"], ["weights.bin", "下载 TensorFlow.js 权重"], ["best_model.pt", "下载 PyTorch 权重"], ["model_config.json", "下载模型配置"], ["training_history.json", "训练记录 JSON"], ["test_metrics.json", "测试结果 JSON"]]) {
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
    if (preparing && job.state !== "running") {
      element("load-message").textContent = job.state === "completed" ? "本次核验成功" : "加载失败，请查看下方日志";
      if (job.state === "completed") element("dataset-details").hidden = false;
    }
    const prefix = preparing ? "prepare" : "train";
    const label = preparing ? "数据准备" : online ? "浏览器本机训练" : runLabels[job.mode].replace("最近一次", "");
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
      const actualDevice = element("actual-training-device");
      if(job.device) element("sidebar-runtime").textContent = (online ? "浏览器 · " : "PyTorch · ") + job.device;
      actualDevice.hidden = !job.device;
      actualDevice.textContent = job.device ? "实际训练设备 · " + job.device : "";
      const plots = element("live-plots");
      const rows = (job.epoch_log || job.log).map(line => /^Epoch (\d+)\/\d+ \| train loss ([\d.]+) \| validation loss ([\d.]+) \| accuracy ([\d.]+)%/.exec(line))
        .filter(Boolean).map(m => ({epoch:+m[1], train_loss:+m[2], validation_loss:+m[3], validation_accuracy:+m[4]/100}));
      const signature = JSON.stringify(rows);
      if (plots.dataset.rows !== signature) {
        plots.dataset.rows = signature;
        plots.replaceChildren();
        if (rows.length) {
          drawValidationChart(plots,rows,"训练与验证损失",[
            {key:"train_loss",color:"#2563eb",label:"训练损失"},{key:"validation_loss",color:"#dc3545",label:"验证损失"}]);
          drawValidationChart(plots,rows,"验证准确率",[{key:"validation_accuracy",color:"#2563eb",label:"验证准确率"}],1);
        }
      }
      const epochs = job.log.map((line) => /^Epoch (\d+)\/(\d+) /.exec(line)).filter(Boolean);
      if (online && busy) {
        progress.max = job.epochs;
        progress.value = job.progress?.value ?? 0;
        progress.hidden = false;
        if (job.progress) message += " · " + job.progress.message;
      } else if (epochs.length) {
        progress.max = Number(epochs.at(-1)[2]);
        progress.value = Number(epochs.at(-1)[1]);
        progress.hidden = false;
        message += " · " + progress.value + "/" + progress.max + " 轮";
      } else {
        progress.hidden = !busy;
        progress.value = 0;
        progress.max = job.epochs || 1;
      }
    }
    if (!preparing && !progress.hidden && progress.max) message += " · " + Math.round(100*progress.value/progress.max) + "%";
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
        renderLibrary(data.library || []);
        renderCheckpoints(data);
        architectures = data.architectures || {};
        renderArchitecture();
        activeRun = data.active_run;
        renderTrainingDevice(data.training_device);
      }
      if (JSON.stringify(runs) !== JSON.stringify(data.runs)) {
        runs = data.runs;
        refreshRunChoices();
      }
      if (!online && data.job?.state === "running" && data.job.mode !== "prepare" && !watchedRun) {
        watchedRun = data.job.id;
      }
      if (!online && data.job?.id === watchedRun && data.job.state !== "running") {
        watchedRun = null;
        if (data.job.state === "completed" && runs[data.job.id]) {
          element("eval-notice").textContent = "";
          showCompletedRun(data.job.id);
        } else if (data.job.state === "failed") {
          element("eval-notice").textContent = "本次训练失败，未生成新的评估记录。详情见训练日志。";
        }
      }
      const verification = data.dataset_verification;
      renderDataset(verification?.dataset_counts || (runs.full || runs.baseline)?.metrics?.dataset_counts,
        verification);
      if (!online || form.elements.mode.value === "smoke") renderJob(online ? browserJob : data.job);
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
      if (prefix === "train") watchedRun = data.id;
    } catch (error) {
      element(prefix + "-status").textContent = error.message;
      if(prefix === "prepare") element("load-message").textContent = error.message;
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
    browserRun = null;
    element("eval-notice").textContent = "";
    const startedAt = new Date().toISOString();
    const epochs = [];
    browserJob = {mode: "smoke", state: "running", log: [], epochs: settings.epochs};
    renderJob(browserJob);
    try {
      const model = await globalThis.ts3BrowserTraining.train(settings, (line, update) => {
        if (line) browserJob.log.push(line);
        if (update?.metrics) epochs.push(update.metrics);
        if (update?.device) browserJob.device = update.device;
        if (update?.value !== undefined) browserJob.progress = update;
        renderJob(browserJob);
      });
      try {
        browserRun = await saveBrowserRun(model, settings, epochs, startedAt);
      } finally {
        model.dispose();
      }
      browserJob.state = "completed";
      download.hidden = false;
      showCompletedRun(browserRun.id);
    } catch (error) {
      browserJob.log.push(error.message || "训练未完成。");
      element("eval-notice").textContent = "本次训练失败，未生成新的评估记录。详情见训练日志。";
      browserJob.state = "failed";
      download.hidden = true;
    } finally {
      form.elements.mode.disabled = false;
      requestPending = false;
      renderJob(browserJob);
    }
  }

  async function saveBrowserRun(model, settings, epochs, startedAt) {
    const blobs = {};
    await model.save(globalThis.tf.io.withSaveHandler(async (artifacts) => {
      const {modelTopology, weightSpecs, weightData, format, generatedBy, convertedBy} = artifacts;
      blobs["model.json"] = new Blob([JSON.stringify({
        modelTopology, format, generatedBy, convertedBy,
        weightsManifest: [{paths: ["weights.bin"], weights: weightSpecs}],
      })], {type: "application/json"});
      blobs["weights.bin"] = new Blob(Array.isArray(weightData) ? weightData : [weightData],
        {type: "application/octet-stream"});
      return {modelArtifactsInfo: globalThis.tf.io.getModelArtifactsInfoForJSON(artifacts)};
    }));
    const history = {epochs, settings: {architecture:"keyword_cnn_v1", split:"小样本 128 训练 / 64 验证", device: browserJob.device, requested_device: settings.device,
      batch_size: Math.min(settings.batch_size, 128), learning_rate: settings.learning_rate, augmentation: settings.augment}};
    blobs["training_history.json"] = new Blob([JSON.stringify(history, null, 2)], {type: "application/json"});
    const finished = new Date();
    const run = {id: "browser-" + crypto.randomUUID(), name: "浏览器本机训练 · " + finished.toLocaleString("zh-CN"),
      started_at: startedAt, finished_at: finished.toISOString(), device: browserJob.device,
      history, cpu: {}, metrics: null, files: Object.keys(blobs), blobs};
    try {
      await globalThis.ts3EvaluationImport.records(run);
    } catch {
      element("eval-notice").textContent = "浏览器无法保存记录。本次结果可查看和下载，刷新后可能丢失。";
    }
    imported.set(run.id, run);
    return run;
  }

  element("export-browser-model").addEventListener("click", () => {
    if (!browserRun) return;
    for (const file of ["model.json", "weights.bin"]) {
      const link = document.createElement("a");
      link.href = URL.createObjectURL(browserRun.blobs[file]);
      link.download = file;
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 30000);
    }
  });

  form.elements.mode.addEventListener("change", () => {
    const smoke = form.elements.mode.value === "smoke";
    form.elements.epochs.disabled = smoke && !online;
    form.elements.epochs.value = smoke ? (online ? 3 : 1) : 8;
    updateOnlineTrainingControls();
  });
  if (!online && new URLSearchParams(window.location.search).get("mode") === "full") {
    form.elements.mode.value = "full";
    form.elements.mode.dispatchEvent(new Event("change"));
  }
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const settings = {
      ...augmentation, optimizer: form.elements.optimizer.value, scheduler:form.elements.scheduler.value,
      weight_decay:form.elements.weight_decay.valueAsNumber, checkpoint_interval:form.elements.checkpoint_interval.valueAsNumber,
      architecture: cards.querySelector(":checked").value,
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
  element("prepare-data").addEventListener("click", () => prepareDataset(true));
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
      if (online) await globalThis.ts3SelectBrowserModel(run, imported.get(run)?.blobs);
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
      for (const record of records) imported.set(record.id, record);
      refreshRunChoices(runSelect.value === "baseline" ? "" : runSelect.value);
    }).catch(() => { status.textContent = "浏览器存储不可用，导入记录仅保留到页面关闭。"; });
    input.addEventListener("change", async () => {
      const files = [...input.files];
      if (!files.length) return;
      input.disabled = true;
      try {
        await restore;
        const run = await importer.read(files);
        run.id = "import-" + crypto.randomUUID();
        run.finished_at = new Date().toISOString();
        run.name = "导入 · " + (files.length === 1 && /\.zip$/i.test(files[0].name)
          ? files[0].name.replace(/\.zip$/i, "") : "完整训练") + " · " + new Date().toLocaleTimeString("zh-CN");
        imported.set(run.id, run);
        refreshRunChoices(run.id);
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
    if (activeSection !== "inference" || watchedRun) refresh();
  }, 1400);
})();
