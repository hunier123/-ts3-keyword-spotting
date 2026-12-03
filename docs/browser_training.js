"use strict";

(() => {
  const shape = [64, 101, 1];
  const classes = ["go", "yes", "unknown", "silence"];
  const trainCount = 128;
  const validationCount = 64;
  const exampleSize = shape[0] * shape[1];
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

  function getGpuRenderer() {
    const canvas = document.createElement("canvas");
    const gl = canvas.getContext("webgl2", {failIfMajorPerformanceCaveat: true})
      || canvas.getContext("webgl", {failIfMajorPerformanceCaveat: true});
    if (!gl) return null;
    const debug = gl.getExtension("WEBGL_debug_renderer_info");
    const renderer = debug ? gl.getParameter(debug.UNMASKED_RENDERER_WEBGL) : "浏览器图形设备";
    gl.getExtension("WEBGL_lose_context")?.loseContext();
    return /swiftshader|llvmpipe|softpipe|software/i.test(renderer) ? null : renderer;
  }

  function makeModel(tf) {
    const model = tf.sequential();
    for (const [index, filters, kernel] of [[0, 12, 5], [1, 24, 3], [2, 32, 3]]) {
      const p = Math.floor(kernel / 2);
      model.add(tf.layers.zeroPadding2d({padding: [[p, p], [p, p]], ...(index ? {} : {inputShape: shape})}));
      model.add(tf.layers.conv2d({filters, kernelSize: kernel, strides: 2, useBias: false,
        kernelInitializer: tf.initializers.heUniform({seed: 42 + index})}));
      model.add(tf.layers.batchNormalization({momentum: 0.9, epsilon: 1e-5}));
      model.add(tf.layers.activation({activation: "relu"}));
    }
    // For the final 8 × 13 activation, these windows match the reference pool to 2 × 4.
    model.add(tf.layers.averagePooling2d({poolSize: [4, 4], strides: [4, 3]}));
    model.add(tf.layers.flatten());
    model.add(tf.layers.dense({units: classes.length, kernelInitializer: tf.initializers.glorotUniform({seed: 45})}));
    return model;
  }

  function parseExamples(buffer) {
    if (buffer.byteLength !== (trainCount + validationCount) * exampleSize * 4) {
      throw new Error("训练样本不完整，请刷新后重试。");
    }
    const values = new Float32Array(buffer);
    return [values.subarray(0, trainCount * exampleSize), values.subarray(trainCount * exampleSize)];
  }

  function shuffledIndices(length, seed) {
    const indices = Array.from({length}, (_, i) => i);
    for (let i = indices.length - 1; i > 0; i--) {
      seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
      const j = seed % (i + 1);
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
    return indices;
  }

  function maskFeatures(batch, count) {
    const timeWidth = Math.floor(Math.random() * 11);
    const melWidth = Math.floor(Math.random() * 7);
    const time = Math.floor(Math.random() * (shape[1] - timeWidth + 1));
    const mel = Math.floor(Math.random() * (shape[0] - melWidth + 1));
    for (let i = 0; i < count; i++) {
      const start = i * exampleSize;
      batch.fill(0, start + mel * shape[1], start + (mel + melWidth) * shape[1]);
      for (let row = 0; row < shape[0]; row++) {
        const offset = start + row * shape[1] + time;
        batch.fill(0, offset, offset + timeWidth);
      }
    }
  }

  function batchTensors(tf, values, indices, perClass, augment) {
    const samples = new Float32Array(indices.length * exampleSize);
    const labels = new Int32Array(indices.length);
    for (const [i, index] of indices.entries()) {
      samples.set(values.subarray(index * exampleSize, (index + 1) * exampleSize), i * exampleSize);
      labels[i] = Math.floor(index / perClass);
    }
    if (augment) maskFeatures(samples, indices.length);
    return {
      inputs: tf.tensor4d(samples, [indices.length, ...shape]),
      targets: tf.oneHot(tf.tensor1d(labels, "int32"), classes.length),
      labels,
    };
  }

  const crossEntropy = (tf, targets, logits) => tf.losses.softmaxCrossEntropy(targets, logits).mean();

  async function train(settings, report) {
    if (!Number.isInteger(settings.epochs) || settings.epochs < 1 || settings.epochs > 100) {
      throw new Error("请输入 1–100 轮。");
    }
    report("正在加载训练组件与真实小样本…");
    const resource = fetch("./quick-training.f32").catch(() => { throw new Error("无法读取训练样本，请重试。"); }).then((response) => {
      if (!response.ok) throw new Error("无法读取训练样本，请重试。");
      return response.arrayBuffer();
    });
    const [tf, bytes] = await Promise.all([loadLibrary(), resource]);
    const renderer = settings.device === "cpu" ? null : getGpuRenderer();
    if (settings.device === "cuda" && !renderer) throw new Error("此浏览器未检测到可用的硬件 WebGL，请选择 CPU。");
    let useGpu = Boolean(renderer);
    if (useGpu && !(await tf.setBackend("webgl").catch(() => false))) {
      if (settings.device === "cuda") throw new Error("WebGL 后端启动失败，请选择 CPU。");
      useGpu = false;
    }
    if (!useGpu && !(await tf.setBackend("cpu"))) throw new Error("CPU 后端启动失败。");
    await tf.ready();
    report("Training device: " + (useGpu ? "browser GPU (WebGL)" : "browser CPU"));
    if (useGpu) report("GPU: " + renderer);
    const device = useGpu ? "浏览器 GPU（WebGL） · " + renderer : "浏览器 CPU";
    report("实际训练设备 · " + device, {device});
    const [training, validation] = parseExamples(bytes);
    report("Training counts: go 32 · yes 32 · unknown 32 · silence 32");
    const model = makeModel(tf);
    const optimizer = tf.train.adam(settings.learning_rate, 0.9, 0.999, 1e-8);
    const start = performance.now();
    try {
      const weights = model.trainableWeights.map((weight) => weight.val);
      const batchSize = Math.min(settings.batch_size, trainCount);
      // One model and optimizer retain their state between epochs.
      for (let epoch = 1; epoch <= settings.epochs; epoch++) {
        const before = Float32Array.from(await weights[0].data());
        // This sample pack is class-balanced, so the reference class weights are all equal.
        const indices = shuffledIndices(trainCount, 41 + epoch);
        let loss = 0;
        for (let offset = 0; offset < trainCount; offset += batchSize) {
          const selected = indices.slice(offset, offset + batchSize);
          const batchLoss = tf.tidy(() => {
            const {inputs, targets} = batchTensors(tf, training, selected, 32, settings.augment);
            const {value, grads} = tf.variableGrads(() =>
              crossEntropy(tf, targets, model.apply(inputs, {training: true})), weights);
            for (const weight of weights) weight.assign(weight.mul(1 - 0.01 * settings.learning_rate));
            optimizer.applyGradients(grads);
            return value;
          });
          try {
            loss += (await batchLoss.data())[0] * selected.length;
          } finally {
            batchLoss.dispose();
          }
          const used = offset + selected.length;
          report(null,
            {value: epoch - 1 + 0.9 * used / trainCount,
             message: `第 ${epoch}/${settings.epochs} 轮 · ${used}/${trainCount} 条训练样本`});
          await tf.nextFrame();
        }
        let validationLoss = 0;
        const matches = [0, 0, 0, 0];
        for (let offset = 0; offset < validationCount; offset += 16) {
          const selected = Array.from({length: 16}, (_, i) => offset + i);
          const result = tf.tidy(() => {
            const {inputs, targets, labels} = batchTensors(tf, validation, selected, 16, false);
            const logits = model.predict(inputs);
            return {labels, predicted: logits.argMax(1), loss: crossEntropy(tf, targets, logits)};
          });
          try {
            const [predicted, batchLoss] = await Promise.all([result.predicted.data(), result.loss.data()]);
            validationLoss += batchLoss[0] * selected.length;
            predicted.forEach((label, i) => { if (label === result.labels[i]) matches[label]++; });
          } finally {
            tf.dispose([result.predicted, result.loss]);
          }
          await tf.nextFrame();
        }
        const correct = matches.reduce((sum, n) => sum + n, 0);
        const score = (correct / validationCount * 100).toFixed(2) + "%";
        if (!Number.isFinite(loss) || !Number.isFinite(validationLoss)) {
          throw new Error(`第 ${epoch} 轮损失无效，请降低学习率后重试。`);
        }
        const after = await weights[0].data();
        const weightDelta = Math.max(...after.map((v,i)=>Math.abs(v-before[i])));
        report(`Epoch ${epoch}/${settings.epochs} | train loss ${(loss / trainCount).toFixed(4)} | validation loss ${(validationLoss / validationCount).toFixed(4)} | accuracy ${score} | macro recall ${score} | ${((performance.now() - start) / 1000).toFixed(1)}s`,
          {value: epoch, message: `已完成 ${epoch}/${settings.epochs} 轮`,
           metrics: {epoch, weight_max_delta:weightDelta, train_loss: loss / trainCount, validation_loss: validationLoss / validationCount,
                     validation_accuracy: correct / validationCount, validation_macro_recall: correct / validationCount}});
      }
      return model;
    } catch (error) {
      model.dispose();
      throw error;
    } finally {
      optimizer.dispose();
    }
  }

  globalThis.ts3BrowserTraining = {train, getGpuRenderer, loadLibrary, async describe() {
    const tf = await loadLibrary();
    const model = makeModel(tf);
    try {
      const lines = [];
      model.summary(undefined, undefined, line => lines.push(line));
      return {parameters:model.countParams(),summary:lines.join("\n")};
    } finally {model.dispose();}
  }};
})();
