"use strict";

// Static inference for the same folded CNN and preprocessing used by demo.py.
(() => {
  function bessel0(value) {
    let sum = 1;
    let term = 1;
    for (let i = 1; i <= 16; i++) {
      term *= (value * value) / (4 * i * i);
      sum += term;
    }
    return sum;
  }

  function resample(wave, sourceRate, targetRate, length) {
    if (sourceRate === targetRate) {
      const padded = new Float64Array(length);
      padded.set(wave.subarray(0, length));
      return padded;
    }
    let a = sourceRate;
    let b = targetRate;
    while (b) [a, b] = [b, a % b];
    const up = targetRate / a;
    const down = sourceRate / a;
    const scale = Math.max(up, down);
    const half = 10 * scale;
    const coefficients = new Float64Array(2 * half + 1);
    const windowScale = bessel0(5);
    let total = 0;
    for (let k = -half; k <= half; k++) {
      const angle = Math.PI * k / scale;
      const sinc = k === 0 ? 1 : Math.sin(angle) / angle;
      const weight = sinc * bessel0(5 * Math.sqrt(1 - (k / half) ** 2)) / windowScale;
      coefficients[k + half] = weight;
      total += weight;
    }
    const result = new Float64Array(length);
    const count = Math.min(length, Math.ceil(wave.length * up / down));
    const gain = up / total;
    for (let i = 0; i < count; i++) {
      const center = i * down;
      const start = Math.max(0, Math.ceil((center - half) / up));
      const end = Math.min(wave.length - 1, Math.floor((center + half) / up));
      let value = 0;
      for (let j = start; j <= end; j++) value += wave[j] * coefficients[center - j * up + half];
      result[i] = value * gain;
    }
    return result;
  }

  function readWave(buffer, config) {
    const data = new DataView(buffer);
    const tag = (offset) => String.fromCharCode(...new Uint8Array(buffer, offset, 4));
    if (data.byteLength < 44 || !["RIFF", "RIFX"].includes(tag(0)) || tag(8) !== "WAVE") {
      throw new Error("请选择有效的 WAV 文件。");
    }
    const little = tag(0) === "RIFF";
    let format;
    let offset = 0;
    let bytes = 0;
    for (let chunk = 12; chunk + 8 <= data.byteLength;) {
      const name = tag(chunk);
      const size = data.getUint32(chunk + 4, little);
      const start = chunk + 8;
      if (start + size > data.byteLength) throw new Error("WAV 文件不完整。");
      if (name === "fmt " && size >= 16) {
        let type = data.getUint16(start, little);
        if (type === 0xfffe && size >= 40) type = data.getUint16(start + 24, little);
        format = {
          type,
          channels: data.getUint16(start + 2, little),
          rate: data.getUint32(start + 4, little),
          stride: data.getUint16(start + 12, little),
          bits: data.getUint16(start + 14, little),
        };
      } else if (name === "data" && !offset) {
        offset = start;
        bytes = size;
      }
      chunk = start + size + size % 2;
    }
    if (!format || !bytes) throw new Error("WAV 不含有效音频。");
    const {type, channels, rate, stride, bits} = format;
    const width = bits / 8;
    if (channels < 1 || channels > 8 || rate < 8000 || rate > 192000 || stride !== channels * width) {
      throw new Error("请使用 8–192 kHz、最多 8 声道的标准 WAV。");
    }
    const count = Math.floor(bytes / stride);
    if (count === 0 || count > rate * 10) throw new Error("请上传 10 秒以内的有效音频。");
    let read;
    if (type === 3 && bits === 32) read = (i) => data.getFloat32(i, little);
    if (type === 3 && bits === 64) read = (i) => data.getFloat64(i, little);
    if (type === 1 && bits === 8) read = (i) => (data.getUint8(i) - 128) / 128;
    if (type === 1 && bits === 16) read = (i) => data.getInt16(i, little) / 32768;
    if (type === 1 && bits === 24) read = (i) => little
      ? (data.getInt16(i + 1, true) * 256 + data.getUint8(i)) / 8388608
      : (data.getInt16(i, false) * 256 + data.getUint8(i + 2)) / 8388608;
    if (type === 1 && bits === 32) read = (i) => data.getInt32(i, little) / 2147483648;
    if (!read) throw new Error("请使用 PCM 或浮点编码的 WAV。");
    const mono = new Float64Array(count);
    for (let i = 0; i < count; i++) {
      let sample = 0;
      for (let channel = 0; channel < channels; channel++) {
        sample += read(offset + i * stride + channel * width);
      }
      if (!Number.isFinite(sample)) throw new Error("WAV 包含无效采样。");
      mono[i] = sample / channels;
    }
    return resample(mono, rate, config.sample_rate, config.clip_samples);
  }

  function spectrumCalculator(config, filters) {
    const {fft_size: size, hop_length: hop, power_floor: floor} = config;
    const [bands, frames] = config.feature_shape;
    const bins = size / 2 + 1;
    const real = new Float64Array(bins * size);
    const imaginary = new Float64Array(bins * size);
    for (let k = 0; k < bins; k++) {
      for (let j = 0; j < size; j++) {
        const phase = 2 * Math.PI * j / size;
        const window = (1 - Math.cos(phase)) / size;
        real[k * size + j] = window * Math.cos(phase * k);
        imaginary[k * size + j] = window * Math.sin(phase * k);
      }
    }
    return (wave) => {
      const power = new Float64Array(bins);
      const padded = new Float64Array(wave.length + size);
      padded.set(wave, size / 2);
      const spectrum = Array.from({length: bands}, () => Array(frames));
      for (let frame = 0; frame < frames; frame++) {
        const start = frame * hop;
        for (let k = 0; k < bins; k++) {
          let re = 0;
          let im = 0;
          for (let j = 0, index = k * size; j < size; j++, index++) {
            re += real[index] * padded[start + j];
            im += imaginary[index] * padded[start + j];
          }
          power[k] = re * re + im * im;
        }
        for (let band = 0; band < bands; band++) {
          let energy = 0;
          for (const [index, weight] of filters[band]) energy += weight * power[index];
          spectrum[band][frame] = 10 * Math.log10(Math.max(floor, energy));
        }
      }
      return spectrum;
    };
  }

  function convolve(input, layer) {
    const {values, channels, height, width} = input;
    const {kernel, padding, stride, weights, bias} = layer;
    const outHeight = Math.floor((height + 2 * padding - kernel) / stride) + 1;
    const outWidth = Math.floor((width + 2 * padding - kernel) / stride) + 1;
    const output = new Float32Array(bias.length * outHeight * outWidth);
    for (let oc = 0, index = 0; oc < bias.length; oc++) {
      for (let row = 0; row < outHeight; row++) {
        for (let col = 0; col < outWidth; col++, index++) {
          const y = row * stride - padding;
          const x = col * stride - padding;
          let sum = bias[oc];
          for (let ic = 0; ic < channels; ic++) {
            for (let ky = Math.max(0, -y); ky < Math.min(kernel, height - y); ky++) {
              const weightOffset = ((oc * channels + ic) * kernel + ky) * kernel;
              const inputOffset = (ic * height + y + ky) * width + x;
              for (let kx = Math.max(0, -x); kx < Math.min(kernel, width - x); kx++) {
                sum += weights[weightOffset + kx] * values[inputOffset + kx];
              }
            }
          }
          output[index] = Math.max(0, sum);
        }
      }
    }
    return {values: output, channels: bias.length, height: outHeight, width: outWidth};
  }

  function averagePool(input, rows, columns) {
    const {values, height, width, channels} = input;
    const pooled = [];
    for (let channel = 0; channel < channels; channel++) {
      for (let row = 0; row < rows; row++) {
        for (let column = 0; column < columns; column++) {
          const yStart = Math.floor(row * height / rows);
          const yEnd = Math.ceil((row + 1) * height / rows);
          const xStart = Math.floor(column * width / columns);
          const xEnd = Math.ceil((column + 1) * width / columns);
          let sum = 0;
          for (let y = yStart; y < yEnd; y++) {
            for (let x = xStart; x < xEnd; x++) sum += values[(channel * height + y) * width + x];
          }
          pooled.push(sum / ((yEnd - yStart) * (xEnd - xStart)));
        }
      }
    }
    return pooled;
  }

  function createPredictor(model, trained) {
    const {config, filters, convolutions, pool, classifier} = model;
    const toSpectrum = spectrumCalculator(config.preprocessing, filters);
    const [height, width] = config.preprocessing.feature_shape;
    const [low, high] = config.preprocessing.input_db_range;
    for (const layer of convolutions) layer.weights = Float32Array.from(layer.weights);
    return (buffer) => {
      const spectrum = toSpectrum(readWave(buffer, config.preprocessing));
      const values = Float32Array.from(spectrum.flat(), (dB) => (Math.max(low, Math.min(high, dB)) - low) / (high - low));
      let logits;
      if (trained) {
        logits = globalThis.tf.tidy(()=>Array.from(trained.predict(globalThis.tf.tensor4d(values,[1,height,width,1])).dataSync()));
      } else {
      const features = convolutions.reduce(convolve, {values, channels: 1, height, width});
      const pooled = averagePool(features, ...pool);
      logits = classifier.bias.map((bias, label) => pooled.reduce((sum, value, index) =>
        sum + value * classifier.weights[label * pooled.length + index], bias));
      }
      const maximum = Math.max(...logits);
      const index = logits.indexOf(maximum);
      const weights = logits.map((logit) => Math.exp(logit - maximum));
      const weightTotal = weights.reduce((sum, value) => sum + value, 0);
      const scores = Object.fromEntries(config.labels.map((label, i) => [label, weights[i] / weightTotal]));
      const label = config.labels[index];
      const score = scores[label];
      const threshold = config.thresholds[label] ?? null;
      return {label, score, scores, threshold, trigger: threshold !== null && score >= threshold ? label : null,
              spectrum: spectrum.map((row) => row.map(Math.round))};
    };
  }

  if (typeof module === "object" && module.exports) {
    module.exports = {createPredictor};
    return;
  }
  const modelFiles = new Map([["baseline", "./model.json"], ["full", "./model-gpu.json"]]);
  const predictors = new Map();
  let current = "baseline";

  async function loadModel(run) {
    if (predictors.has(run)) return predictors.get(run);
    if (!modelFiles.has(run)) throw new Error("这一训练记录没有浏览器模型。");
    if (!predictors.has(run)) {
      const pending = fetch(modelFiles.get(run)).then((response) => {
        if (!response.ok) throw new Error("模型加载失败，请检查网络后重试。");
        return response.json();
      }).then(createPredictor).catch((error) => {
        predictors.delete(run);
        throw error;
      });
      predictors.set(run, pending);
    }
    return predictors.get(run);
  }

  let library;

  function loadLibrary() {
    library ??= new Promise((resolve, reject) => {
      const script = document.createElement("script");
      script.src = "./vendor/tf.min.js";
      script.onload = () => resolve(globalThis.tf);
      script.onerror = () => {
        script.remove();
        reject(new Error("浏览器训练组件加载失败，请刷新后重试。"));
      };
      document.head.append(script);
    }).catch((error) => {
      library = null;
      throw error;
    });
    return library;
  }

  let userModel;
  globalThis.ts3SelectBrowserModel = async (run, blobs) => {
    if (blobs?.["weights.bin"]) {
      const tf = await loadLibrary();
      const spec = JSON.parse(await blobs["model.json"].text());
      const template = await (await fetch("./model.json")).json();
      const restored = await tf.loadLayersModel(tf.io.fromMemory({modelTopology:spec.modelTopology,
        weightSpecs:spec.weightsManifest[0].weights,weightData:await blobs["weights.bin"].arrayBuffer()}));
      template.config.thresholds = {go:0.5,yes:0.5};
      const predict = createPredictor(template,restored);
      if (userModel) {predictors.delete(userModel.run); userModel.dispose();}
      restored.run = run;
      userModel = restored;
      current = run;
      predictors.set(run,predict);
      return;
    }
    await loadModel(run);
    current = run;
  };

  globalThis.ts3BrowserPredict = async (clip, signal) => {
    const [predict, buffer] = await Promise.all([
      loadModel(current), clip instanceof ArrayBuffer ? clip : clip.arrayBuffer(),
    ]);
    signal?.throwIfAborted();
    return predict(buffer);
  };
})();
