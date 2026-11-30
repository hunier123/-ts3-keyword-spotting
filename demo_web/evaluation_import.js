"use strict";

(() => {
  const names = new Set(["test_metrics.json", "training_history.json", "cpu_verification.json",
    "training_curves.png", "confusion_matrix.png", "best_model.pt", "model_config.json"]);
  const limit = 16 * 1024 * 1024;

  async function unzip(file) {
    if (file.size > limit) throw new Error("请选择小于 16 MB 的训练结果 ZIP。");
    const bytes = new Uint8Array(await file.arrayBuffer());
    const view = new DataView(bytes.buffer);
    const u16 = (i) => view.getUint16(i, true);
    const u32 = (i) => view.getUint32(i, true);
    let end = bytes.length - 22;
    while (end >= Math.max(0, bytes.length - 65557) && u32(end) !== 0x06054b50) end--;
    if (end < Math.max(0, bytes.length - 65557)) throw new Error("无法读取这个 ZIP。");
    const files = {};
    let cursor = u32(end + 16);
    let total = 0;
    for (let i = 0; i < u16(end + 10); i++) {
      if (u32(cursor) !== 0x02014b50) throw new Error("ZIP 文件目录损坏。");
      const length = u16(cursor + 28);
      const name = new TextDecoder().decode(bytes.subarray(cursor + 46, cursor + 46 + length)).split("/").at(-1);
      if (names.has(name)) {
        const local = u32(cursor + 42);
        const method = u16(cursor + 10);
        const size = u32(cursor + 24);
        total += size;
        if (total > limit || u32(local) !== 0x04034b50 || files[name]) throw new Error("ZIP 内容过大或含重复文件。");
        const start = local + 30 + u16(local + 26) + u16(local + 28);
        const compressed = new Blob([bytes.subarray(start, start + u32(cursor + 20))]);
        if (method === 0) files[name] = compressed;
        else if (method === 8) {
          const reader = compressed.stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
          const chunks = [];
          let length = 0;
          try {
            for (let part = await reader.read(); !part.done; part = await reader.read()) {
              length += part.value.length;
              if (length > size) throw new Error("ZIP 解压大小无效。");
              chunks.push(part.value);
            }
          } finally {
            await reader.cancel();
          }
          files[name] = new Blob(chunks);
        } else throw new Error("ZIP 使用了不支持的压缩格式。");
        if (files[name].size !== size) throw new Error("ZIP 内的训练文件不完整。");
      }
      cursor += 46 + length + u16(cursor + 30) + u16(cursor + 32);
    }
    return files;
  }

  async function read(selection) {
    if (selection.reduce((total, file) => total + file.size, 0) > limit) throw new Error("训练文件合计须小于 16 MB。");
    const files = selection.length === 1 && /\.zip$/i.test(selection[0].name)
      ? await unzip(selection[0])
      : Object.fromEntries(selection.filter((f) => names.has(f.name)).map((f) => [f.name, f]));
    const parse = async (name) => files[name] ? JSON.parse(await files[name].text()) : null;
    const metrics = await parse("test_metrics.json");
    const keys = ["go_miss_rate", "go_false_trigger_rate", "yes_success_rate_when_awake"];
    if (!metrics || !Number.isFinite(metrics.test_accuracy_top1) ||
        !keys.every((key) => Number.isFinite(metrics[key]?.rate) && Number.isInteger(metrics[key]?.count)
          && Number.isInteger(metrics[key]?.total))) {
      throw new Error("请选择完整训练产生的 test_metrics.json 或结果 ZIP。");
    }
    const history = await parse("training_history.json") || {best_epoch: metrics.best_epoch};
    const cpu = await parse("cpu_verification.json") || {};
    const blobs = {};
    for (const [name, file] of Object.entries(files)) {
      blobs[name] = name.endsWith(".png") ? file.slice(0, file.size, "image/png") : file;
    }
    return {metrics, history, cpu, files: Object.keys(blobs), blobs};
  }

  function database() {
    return new Promise((resolve, reject) => {
      const request = indexedDB.open("ts3-evaluation", 1);
      request.onupgradeneeded = () => request.result.createObjectStore("records", {keyPath: "id"});
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error);
    });
  }

  async function records(record) {
    const db = await database();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction("records", record ? "readwrite" : "readonly");
      const store = transaction.objectStore("records");
      const request = record ? store.put(record) : store.getAll();
      transaction.oncomplete = () => { db.close(); resolve(request.result); };
      transaction.onabort = () => { db.close(); reject(transaction.error); };
    });
  }

  globalThis.ts3EvaluationImport = {read, records};
})();
