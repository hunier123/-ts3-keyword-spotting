"use strict";

const get = (id) => document.getElementById(id);
const upload = get("upload");
const uploadZone = get("upload-zone");
const analyze = get("analyze");
const reset = get("reset");
const wakeDemo = get("wake-demo");
const wakePanel = get("status").closest("[data-wake-state]");
const micToggle = get("mic-toggle");
const micLevel = get("mic-level");
const micDevice = get("mic-device");
const audio = get("audio");
const error = get("error");
const sampleButtons = [...document.querySelectorAll("[data-sample]")];
const views = new Map([...document.querySelectorAll("[data-view]")].map((element) => [element.dataset.view, element]));
const labels = {go: "go", yes: "yes", unknown: "其他词", silence: "静音 / 背景声"};
const commands = new Map([["yes", {view: "records", action: "打开识别记录"}]]);
const states = {
  standby: {title: "待唤醒", hint: "说 go 或播放示例，唤醒识别系统。"},
  awake: {title: "已唤醒", hint: "说 yes 或播放示例，打开识别记录。"},
  records: {title: "识别记录已打开", hint: "可返回控制台，或重新待唤醒。"},
};

let state = "standby";
let selected = null;
let audioUrl = null;
let busy = false;
let microphone = null;
const history = [];

function updateControls() {
  const listening = Boolean(microphone?.node);
  const unavailable = busy || microphone !== null;
  analyze.disabled = unavailable || !selected;
  upload.disabled = unavailable;
  reset.disabled = busy;
  micToggle.disabled = busy;
  micToggle.setAttribute("aria-pressed", String(listening));
  micToggle.textContent = microphone ? (listening ? "停止监听" : "取消开启") : "开启麦克风";
  get("mic-state").classList.toggle("active", listening);
  get("mic-state").querySelector("span").textContent = microphone
    ? (listening ? "麦克风监听中" : "等待麦克风连接…")
    : "麦克风未开启";
  get("input-mode").textContent = listening ? "实时麦克风" : "WAV 文件";
  get("file-input").hidden = listening;
  get("live-input").hidden = !listening;
  sampleButtons.forEach((button) => {
    button.disabled = unavailable;
    button.setAttribute("aria-pressed", String(button.dataset.sample === selected?.sample));
  });
}

function setError(message = "") {
  error.textContent = message;
  error.hidden = !message;
}

function renderState() {
  if (wakePanel.dataset.wakeState !== state) {
    wakePanel.dataset.wakeState = state;
    wakePanel.dataset.wakeTransition = state;
  }
  const nextSample = state === "awake" ? "yes" : "go";
  wakeDemo.dataset.sample = nextSample;
  wakeDemo.dataset.filename = nextSample + ".wav";
  wakeDemo.textContent = "播放 " + nextSample + " 示例";
  wakeDemo.hidden = state === "records";
  wakeDemo.setAttribute("aria-pressed", String(nextSample === selected?.sample));
  get("status").textContent = states[state].title;
  get("status-hint").textContent = states[state].hint;
  const activeView = views.has(state) ? state : "console";
  for (const [name, view] of views) view.hidden = name !== activeView;
  get("wake-step").classList.toggle("current", state === "standby");
  get("wake-step").classList.toggle("completed", state !== "standby");
  get("command-step").classList.toggle("current", state === "awake");
  get("command-step").classList.toggle("completed", activeView !== "console");
}

function transition(trigger) {
  if (state === "standby" && trigger === "go") {
    state = "awake";
    return "唤醒成功";
  }
  if (state === "awake" && commands.has(trigger)) {
    const command = commands.get(trigger);
    state = command.view;
    return command.action;
  }
  if (state === "standby" && commands.has(trigger)) return "等待 go 唤醒";
  return "保持当前状态";
}

const canvas = get("spectrum");
const context = canvas.getContext("2d");
const palette = [[21, 34, 61], [48, 86, 171], [55, 154, 196], [86, 215, 188], [246, 244, 174]];

function renderSpectrum(spectrum = null) {
  const plot = {left: 70, top: 22, width: canvas.width - 95, height: canvas.height - 77};
  context.fillStyle = "#111f36";
  context.fillRect(0, 0, canvas.width, canvas.height);
  if (spectrum) {
    const heatmap = document.createElement("canvas");
    heatmap.width = spectrum[0].length;
    heatmap.height = spectrum.length;
    const heatContext = heatmap.getContext("2d");
    const pixels = heatContext.createImageData(heatmap.width, heatmap.height);
    for (let row = 0; row < heatmap.height; row += 1) {
      for (let col = 0; col < heatmap.width; col += 1) {
        const shade = Math.max(0, Math.min(4, (spectrum[row][col] + 80) / 20));
        const start = Math.min(3, Math.floor(shade));
        const offset = 4 * ((heatmap.height - row - 1) * heatmap.width + col);
        for (let channel = 0; channel < 3; channel += 1) {
          const lower = palette[start][channel];
          pixels.data[offset + channel] = lower + (palette[start + 1][channel] - lower) * (shade - start);
        }
        pixels.data[offset + 3] = 255;
      }
    }
    heatContext.putImageData(pixels, 0, 0);
    context.imageSmoothingEnabled = false;
    context.drawImage(heatmap, plot.left, plot.top, plot.width, plot.height);
  }

  context.strokeStyle = "#a2c6f02e";
  context.fillStyle = "#bfd2ec";
  context.lineWidth = 2;
  context.font = "22px system-ui, sans-serif";
  context.textBaseline = "middle";
  context.textAlign = "center";
  for (let tick = 0; tick <= 5; tick += 1) {
    const x = plot.left + plot.width * tick / 5;
    context.beginPath();
    context.moveTo(x, plot.top);
    context.lineTo(x, plot.top + plot.height);
    context.stroke();
    context.fillText((tick / 5).toFixed(1), x, plot.top + plot.height + 24);
  }
  context.textAlign = "right";
  for (const band of [0, 16, 32, 48, 63]) {
    const y = plot.top + plot.height * (1 - band / 63);
    context.beginPath();
    context.moveTo(plot.left, y);
    context.lineTo(plot.left + plot.width, y);
    context.stroke();
    context.fillText(String(band), plot.left - 12, y);
  }
  canvas.setAttribute("aria-label", spectrum ? "对数梅尔频谱图，64 个频带" : "对数梅尔频谱图，等待识别");
  get("spectrum-empty").hidden = Boolean(spectrum);
}

function clearAnalysis() {
  get("result-source").textContent = "";
  for (const field of ["prediction", "confidence", "effect"]) get(field).textContent = "—";
  showScores();
  renderSpectrum();
}

function showScores(scores) {
  const panel = get("class-scores");
  panel.hidden = !scores;
  for (const row of panel.querySelectorAll("[data-score]")) {
    const score = scores?.[row.dataset.score] ?? 0;
    row.querySelector("meter").value = score;
    row.querySelector("output").textContent = (score * 100).toFixed(1) + "%";
  }
}
function updatePlayhead() {
  if (!Number.isFinite(audio.duration) || get("playhead").hidden) return;
  get("playhead").style.left = (100 * audio.currentTime / audio.duration) + "%";
  get("wave-time").textContent = audio.currentTime.toFixed(2) + " / " + audio.duration.toFixed(2) + " 秒";
}
for (const event of ["loadedmetadata", "timeupdate", "seeked", "ended"]) audio.addEventListener(event, updatePlayhead);

function drawWave(canvas, samples) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const mid = canvas.height / 2;
  ctx.fillStyle = getComputedStyle(canvas).getPropertyValue("--signal-ink").trim();
  for (let x = 0; x < canvas.width; x += 3) {
    let low = 0, high = 0;
    const end = Math.min(samples.length, Math.ceil((x+3)*samples.length/canvas.width));
    for (let i = Math.floor(x*samples.length/canvas.width); i < end; i++) {
      low = Math.min(low,samples[i]);
      high = Math.max(high,samples[i]);
    }
    ctx.fillRect(x,mid-high*mid,2,Math.max(1,(high-low)*mid));
  }
}

async function renderWave(blob) {
  const canvas = get("wave");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  get("wave-empty").hidden = false;
  get("wave-empty").textContent = "正在读取波形…";
  get("playhead").hidden = true;
  get("wave-time").textContent = "";
  try {
    const decoder = new OfflineAudioContext(1, 1, 16000);
    const buffer = await decoder.decodeAudioData(await blob.arrayBuffer());
    if (selected?.blob !== blob) return;
    const samples = buffer.getChannelData(0);
    drawWave(canvas, samples);
    get("wave-empty").hidden = true;
    get("playhead").hidden = false;
    updatePlayhead();
  } catch {
    if (selected?.blob === blob) get("wave-empty").textContent = "无法解码此录音的波形";
  }
}
function selectAudio(blob, filename, sample = null) {
  selected = {blob, filename, sample};
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = URL.createObjectURL(blob);
  audio.src = audioUrl;
  renderWave(blob);
  get("filename").textContent = filename;
  setError();
  clearAnalysis();
  updateControls();
}

function validateUpload(file) {
  if (!file || busy || microphone) return;
  if (!file.name.toLowerCase().endsWith(".wav") || file.size === 0 || file.size > 2 * 1024 * 1024) {
    setError("请选择一条不超过 2 MB 的非空 WAV 文件。");
    return;
  }
  selectAudio(file, file.name);
}

function renderHistory() {
  const rows = history.map((record) => {
    const row = document.createElement("tr");
    const stateChange = record.before === record.after
      ? states[record.after].title
      : [states[record.before].title, states[record.after].title].join(" → ");
    for (const value of [record.filename, record.label, record.score, stateChange, record.action]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  });
  get("record-rows").replaceChildren(...rows);
}

async function requestPrediction(clip, endpoint = "/api/predict", signal) {
  if (globalThis.ts3BrowserPredict) return globalThis.ts3BrowserPredict(clip, signal);
  const response = await fetch(endpoint, {
    method: "POST",
    headers: {"Content-Type": "audio/wav"},
    body: clip,
    signal,
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.error || "识别失败。");
  return result;
}

function applyPrediction(result, filename, session = null) {
  const before = state;
  const action = transition(result.trigger);
  const label = labels[result.label] ?? result.label;
  const score = (result.score * 100).toFixed(1) + "%";
  const ignoredCommand = result.trigger !== session?.lastTrigger
    && before === "standby" && commands.has(result.trigger);
  const recordAction = !session || before !== state || ignoredCommand;

  get("result-source").textContent = "输入 · " + filename;
  get("prediction").textContent = result.label;
  get("confidence").textContent = score;
  showScores(result.scores);
  if (recordAction || get("effect").textContent === "—") get("effect").textContent = action;
  renderSpectrum(result.spectrum);
  if (recordAction) {
    history.push({filename, before, after: state, label, score, action});
    renderHistory();
  }
  if (session) session.lastTrigger = result.trigger;
  if (before === state) return;

  renderState();
  views.get(state)?.querySelector("[data-view-title]")?.focus();
  if (session && state === "awake") refreshMicrophoneWindow();
}

function encodeMicrophoneWav(samples, rate, gain) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const header = new DataView(buffer);
  const writeTag = (offset, tag) => {
    for (let i = 0; i < tag.length; i += 1) header.setUint8(offset + i, tag.charCodeAt(i));
  };
  writeTag(0, "RIFF");
  header.setUint32(4, buffer.byteLength - 8, true);
  writeTag(8, "WAVE");
  writeTag(12, "fmt ");
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, rate, true);
  header.setUint32(28, rate * 2, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  writeTag(36, "data");
  header.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i += 1) {
    const sample = Math.max(-1, Math.min(1, samples[i] * gain));
    header.setInt16(44 + i * 2, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return buffer;
}

function refreshMicrophoneWindow() {
  if (!microphone?.node) return;
  microphone.request?.abort();
  microphone.request = null;
  microphone.generation += 1;
  microphone.lastTrigger = null;
  microphone.candidate = null;
  microphone.lastPreview = -Infinity;
  microphone.node.port.postMessage({generation: microphone.generation});
}

function setMicError(message = "") {
  get("mic-error").textContent = message;
  get("mic-error").hidden = !message;
}

function stopMicrophone() {
  const session = microphone;
  if (!session) return;
  microphone = null;
  session.request?.abort();
  session.node?.port.close();
  session.stream?.getTracks().forEach((track) => track.stop());
  session.context.close().catch(() => {});
  updateControls();
}

function updateMicLevel(samples) {
  let power = 0;
  let peak = 0;
  for (const sample of samples) {
    power += sample * sample;
    peak = Math.max(peak, Math.abs(sample));
  }
  const db = Math.max(-70, Math.min(0, 10 * Math.log10(power / samples.length)));
  micLevel.value = db;
  get("mic-db").textContent = db === -70 ? "≤ −70 dBFS" : `${Math.round(db)} dBFS`;
  get("mic-level-hint").textContent = db < -55
    ? "输入很弱。说话时音量条应有变化。"
    : "已收到声音。请单独说一个关键词。";
  return peak;
}

async function updateMicDevices(session, track) {
  get("mic-device-name").textContent = `当前设备：${track.label || "系统默认麦克风"}`;
  const currentId = track.getSettings().deviceId;
  try {
    const devices = await navigator.mediaDevices.enumerateDevices();
    if (microphone !== session) return;
    const inputs = devices.filter(
      (device) => device.kind === "audioinput" && device.deviceId && device.label,
    );
    if (inputs.length < 2 || !inputs.some((input) => input.deviceId === currentId)) return;
    const options = inputs.map((input) => new Option(input.label, input.deviceId));
    micDevice.replaceChildren(...options);
    micDevice.value = currentId;
    get("mic-device-picker").hidden = false;
  } catch {
    // Some browsers expose the active track but not a list of other devices.
  }
}

async function analyzeWindow(session, {samples, generation, sequence}) {
  if (microphone !== session || session.generation !== generation) return;
  const peak = updateMicLevel(samples);
  drawWave(get("mic-wave"), samples);
  if (session.request) return;
  const controller = new AbortController();
  session.request = controller;
  try {
    // Give a weak wake word more level without amplifying a silent input.
    const gain = state === "standby" && peak >= 0.001
      ? Math.max(1, Math.min(4, 0.06 / peak)) : 1;
    const clip = encodeMicrophoneWav(samples, session.context.sampleRate, gain);
    const result = await requestPrediction(clip, "/api/live", controller.signal);
    if (microphone !== session || session.generation !== generation) return;

    const candidate = session.candidate;
    const trigger = result.trigger && candidate?.label === result.trigger
      && sequence - candidate.sequence <= 2 ? result.trigger : null;
    session.candidate = {label: result.trigger, sequence};
    if (!trigger) session.lastTrigger = null;
    const now = performance.now();
    if ((trigger && trigger !== session.lastTrigger) || now - session.lastPreview >= 250) {
      session.lastPreview = now;
      applyPrediction({...result, trigger}, "麦克风", session);
    }
  } catch (failure) {
    if (microphone === session && !controller.signal.aborted) {
      stopMicrophone();
      setMicError("实时分析中断。请刷新演示页面后重新开启麦克风。");
    }
  } finally {
    if (session.request === controller) session.request = null;
  }
}

async function startMicrophone(deviceId) {
  if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext || !window.AudioWorkletNode) {
    setMicError("请用 Edge 或 Chrome 打开演示链接，再开启麦克风。");
    return;
  }
  audio.pause();
  setMicError();
  clearAnalysis();
  const wave = get("mic-wave");
  wave.getContext("2d").clearRect(0, 0, wave.width, wave.height);
  micLevel.value = -70;
  get("mic-db").textContent = "—";
  get("mic-level-hint").textContent = "等待麦克风送入声音…";
  get("mic-device-name").textContent = "";
  get("mic-device-picker").hidden = true;
  const session = {context: new AudioContext(), generation: 0, lastTrigger: null};
  microphone = session;
  updateControls();
  const resumed = session.context.resume().then(() => null, (failure) => failure);
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false,
        ...(deviceId ? {deviceId: {exact: deviceId}} : {}),
      },
    });
    if (microphone !== session) {
      stream.getTracks().forEach((track) => track.stop());
      return;
    }
    session.stream = stream;
    const resumeFailure = await resumed;
    if (resumeFailure) throw resumeFailure;
    await session.context.audioWorklet.addModule("./mic-processor.js");
    if (microphone !== session) return;

    const source = session.context.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(session.context, "microphone-window", {
      channelCount: 1, channelCountMode: "explicit", outputChannelCount: [1],
    });
    session.node = node;
    node.port.onmessage = ({data}) => analyzeWindow(session, data);
    const interrupted = () => {
      if (microphone !== session) return;
      stopMicrophone();
      setMicError("麦克风连接中断，请重新开启。");
    };
    node.addEventListener("processorerror", interrupted);
    stream.getAudioTracks().forEach((track) => track.addEventListener("ended", interrupted));
    source.connect(node);
    node.connect(session.context.destination);
    refreshMicrophoneWindow();
    updateControls();
    updateMicDevices(session, stream.getAudioTracks()[0]);
  } catch (failure) {
    if (microphone !== session) return;
    stopMicrophone();
    const messages = {
      NotAllowedError: "浏览器还未获得麦克风权限。请在地址栏允许使用麦克风后重试。",
      NotFoundError: "没有检测到麦克风。请检查电脑的录音设备。",
      NotReadableError: "无法连接麦克风。请检查系统输入设置或关闭占用设备的应用。",
      OverconstrainedError: "选中的麦克风已不可用。请重新开启以使用系统默认设备。",
    };
    setMicError(messages[failure.name] ?? "无法开启麦克风，请检查设备和本地服务后重试。");
  }
}

micToggle.addEventListener("click", () => {
  if (microphone) stopMicrophone();
  else startMicrophone();
});
micDevice.addEventListener("change", () => {
  if (!microphone?.node) return;
  const deviceId = micDevice.value;
  stopMicrophone();
  startMicrophone(deviceId);
});
window.addEventListener("pagehide", stopMicrophone);

for (const button of sampleButtons) {
  button.addEventListener("click", async () => {
    busy = true;
    updateControls();
    try {
      const response = await fetch("./samples/" + button.dataset.filename);
      if (!response.ok) throw new Error("无法加载样例音频。");
      selectAudio(await response.blob(), button.dataset.filename, button.dataset.sample);
      audio.play().catch(() => setError("浏览器暂停了试听，可用播放器播放原音。"));
      applyPrediction(await requestPrediction(selected.blob), selected.filename);
    } catch (failure) {
      setError(failure.message);
    } finally {
      busy = false;
      updateControls();
    }
  });
}

upload.addEventListener("change", () => {
  validateUpload(upload.files[0]);
  upload.value = "";
});
uploadZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (!busy) uploadZone.classList.add("dragging");
});
uploadZone.addEventListener("dragleave", () => uploadZone.classList.remove("dragging"));
uploadZone.addEventListener("drop", (event) => {
  event.preventDefault();
  uploadZone.classList.remove("dragging");
  validateUpload(event.dataTransfer.files[0]);
});

analyze.addEventListener("click", async () => {
  if (busy || microphone || !selected) return;
  busy = true;
  setError();
  updateControls();
  analyze.textContent = "识别中…";
  try {
    applyPrediction(await requestPrediction(selected.blob), selected.filename);
  } catch (failure) {
    setError(failure.message);
  } finally {
    analyze.textContent = "开始识别";
    busy = false;
    updateControls();
  }
});

reset.addEventListener("click", () => {
  state = "standby";
  audio.pause();
  setError();
  clearAnalysis();
  refreshMicrophoneWindow();
  renderState();
});
for (const button of document.querySelectorAll("[data-return]")) {
  button.addEventListener("click", () => {
    state = "awake";
    refreshMicrophoneWindow();
    renderState();
    (microphone ? micToggle : wakeDemo).focus();
  });
}

renderState();
renderSpectrum();
updateControls();
