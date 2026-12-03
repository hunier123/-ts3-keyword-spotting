# TS-3 语音关键词识别

**[打开浏览器训练界面](https://hunier123.github.io/-ts3-keyword-spotting/#training)** · **[打开在线推理演示](https://hunier123.github.io/-ts3-keyword-spotting/)** · [在 Colab 现场训练一轮](https://colab.research.google.com/github/hunier123/-ts3-keyword-spotting/blob/main/ts3_training.ipynb)

答辩时打开「浏览器训练界面」，选择「浏览器本机训练 · 小样本」，填写轮数并点击「开始训练」。同一个 CNN 和优化器会连续训练，页面逐轮显示进度、训练损失和验证指标，并可下载 TensorFlow.js 模型。自动选择优先使用硬件 WebGL，未检测到时使用 CPU。

训练成功后会自动打开「结果评估」并选中本次记录。浏览器训练在当前浏览器保存模型与验证曲线，重新打开页面后可以从训练记录列表找回。本机 PyTorch 的完整训练在 `data/workbench/` 中按运行编号保存，结果评估显示独立测试指标、混淆矩阵和模型下载。训练失败时可在训练页查看原因，已有评估记录仍可切换。

在线演示与本地版使用同样的四个功能区。数据准备展示官方划分的片段数、占比、四类明细和预处理，本地版可复查实际划分。浏览器训练使用与 PyTorch 版相同的四分类 CNN 结构和小样本频谱。导出的 TensorFlow.js 模型标签顺序为 `go`、`yes`、`unknown`、`silence`。需要用完整数据在本机训练时，先启动 `start_demo.cmd`，再点网页上的「打开本机完整训练」。结果评估提供已完成的 CPU 和 RTX 4060 完整测试结果。实时推理支持内置样例、上传 WAV 和麦克风，音频留在使用者的设备上。

用内置样例时，每次选择关键词后点击「开始识别」。依次试 `yes` 保持待唤醒、`go` 唤醒，再用 `yes` 打开识别记录。

| 查看内容 | 入口 |
| --- | --- |
| 复现训练 | [Colab GPU 训练笔记本](https://colab.research.google.com/github/hunier123/-ts3-keyword-spotting/blob/main/ts3_training.ipynb) · [训练代码包](ts3_training_code.zip) · [本地 GPU / CPU 说明](#本地-cpu-演示) |
| 已完成的训练与测试 | [CPU 基准结果](outputs/training/full/) · [RTX 4060 训练结果](outputs/training/gpu/) |
| 答辩材料 | [答辩 PPT](outputs/defense/TS-3_语音关键词识别_结课答辩.pptx) · [90 秒录屏脚本](outputs/defense/TS-3_90秒录屏脚本.txt) |

项目用短 WAV 的对数梅尔频谱训练四分类 CNN，识别 `go`、`yes`、其他词和静音／背景声。

| 当前状态 | 识别结果 | 演示行为 |
| --- | --- | --- |
| 待唤醒 | `go` | 显示「已唤醒」 |
| 待唤醒 | `yes` | 保持待唤醒 |
| 已唤醒 | `yes` | 打开「识别记录」 |
| 任一状态 | 其他词或背景声 | 保持当前状态 |

未来增加子界面时，在同一套关键词分类流程里扩充标签，在已唤醒状态的指令映射里增加对应页面。

## 在 Google Colab 验证音频预处理

1. 打开 [Google Colab](https://colab.research.google.com/)，选「文件 → 上传笔记本」，上传 [ts3_preprocessing.ipynb](ts3_preprocessing.ipynb)。
2. 使用 Python 运行时，硬件加速器设为「无」。选择「运行时 → 全部运行」。需要安装依赖的本地 Python 环境可以运行 `python -m pip install numpy scipy matplotlib`。
3. 首次运行会下载官方测试样本包。最后一格会显示两张频谱图。在 Colab 左侧「文件」面板打开 `outputs/`，即可下载图和特征。

## 音频来源与输出

笔记本下载 [Speech Commands v0.02 官方测试样本包](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz)，保存到 `data/` 并读取 `go`、`yes` 各一条。试听和验证可用 `data/examples/` 下的原始 WAV。样本文件名写在 `outputs/preprocessing.json` 中。后续训练使用训练集，验证集用于选择模型和阈值，测试样本用于最终评估。[数据集论文和划分说明](https://arxiv.org/html/1804.03209#S7)

| 输出 | 内容 |
| --- | --- |
| [go_log_mel.png](outputs/go_log_mel.png) 和 [yes_log_mel.png](outputs/yes_log_mel.png) | 两个关键词的频谱图，共用分贝色标 |
| `outputs/go_log_mel.npy` 和 `outputs/yes_log_mel.npy` | 两个 `64 × 101` 的 NumPy 特征数组 |
| [preprocessing.json](outputs/preprocessing.json) | 音频来源、原始文件名、预处理参数和特征形状 |

流程为 WAV → 16 kHz 单声道 → 保留或补齐到 16,000 个采样点 → 64 个频带的对数梅尔频谱。笔记本在保存前检查波形长度、特征形状和数值。

## 在 Google Colab 训练与下载结果

1. [在 Colab 打开现场训练](https://colab.research.google.com/github/hunier123/-ts3-keyword-spotting/blob/main/ts3_training.ipynb)，或在在线演示的「模型训练」下载带参数的笔记本，再上传到 Colab。
2. 默认 `mode` 为 `smoke`，训练一轮并验证 CPU 权重加载。在「运行时 → 更改运行时类型」可选 GPU。要复现完整实验，在第一格把 `mode` 改为 `full`，把 `batch_size` 改为 128，保留 8 轮。
3. 从上往下运行。代码包和小样本包均从公开仓库下载。完整训练首次需要下载约 2.43 GB 官方数据并生成约 2.8 GB 特征缓存。同一运行时里的后续训练可复用缓存。
4. 运行最后一格查看结果并下载产物 ZIP。完整训练会生成测试指标、训练曲线和混淆矩阵。

小样本包包含由 Pete Warden / Google 发布的 Speech Commands v0.02 数据生成的 128 条训练与 64 条验证频谱特征，按官方划分抽取并保留独立的背景声划分。可用 `python build_quick_training_data.py` 从官方数据重新生成。小样本指标用于验证流程，答辩成绩请引用独立测试集结果。[数据来源](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) · [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)

本地也可运行。安装项目依赖后，在项目目录执行：

```powershell
python train_ts3.py --mode smoke --device cpu
python train_ts3.py --mode full --device auto --epochs 8
```

### 数据划分与评估

- 语音使用 [Speech Commands v0.02 原始包](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz) 的 `validation_list.txt` 和 `testing_list.txt`，其余语音归训练集。程序检查说话人是否跨集合。类别顺序为 `go`、`yes`、`unknown`、`silence`。其余词归 `unknown`，背景声片段归 `silence`。
- 官方包的六条背景录音按原始文件划分。训练使用 `doing_the_dishes`、`dude_miaowing`、`pink_noise`、`white_noise`，验证使用 `exercise_bike`，测试使用 `running_tap`。训练片段每 0.5 秒取窗，验证和测试每 1 秒取窗。背景声测试反映的是这条独立原录音上的表现。
- 按四类验证集宏平均召回率选最佳权重，同分时取验证损失较小的一轮。对两个目标词分别在验证集搜索阈值，以最大化该词召回率减误触发率，同分时优先取误触发率较低的阈值。触发需同时满足该词得分最高且达到阈值。
- `go` 的漏唤醒率分母是测试集中所有 `go` 片段。误唤醒率分母是其余测试片段。评估 `yes` 时把系统视为已唤醒，分母是所有 `yes` 片段。指标基于短音频片段，混淆矩阵使用阈值判定前的四类最高分。

### 训练产物

| 文件 | 用途 |
| --- | --- |
| `best_model.pt`、`model_config.json` | 最佳模型权重、类别顺序、预处理参数与触发阈值。两份文件一起使用 |
| `cpu_verification.json` | CPU 加载及预测分数一致性检查 |
| `training_history.json`、`training_curves.png` | 各轮指标、最佳轮次与曲线 |
| `test_metrics.json`、`confusion_matrix.png` | 测试次数、总样本数、比率与混淆矩阵 |

小样本产物保存在 `outputs/training/smoke/`，完整实验产物保存在 `outputs/training/full/`。后续本地程序可直接复用 [keyword_model.py](keyword_model.py) 中的 `load_cpu_model` 和 `predict_wav`。

### 本地 CPU 实验结果

完整训练 8 轮，验证集选中第 6 轮。验证集校准得到 `go` 阈值 0.50，`yes` 阈值 0.42。用固定权重和阈值评估 11,066 条独立测试片段，得到以下结果。

| 指标 | 次数 / 总数 | 比率 |
| --- | ---: | ---: |
| `go` 漏唤醒 | 54 / 402 | 13.43% |
| `go` 误唤醒 | 407 / 10,664 | 3.82% |
| 已唤醒时 `yes` 触发成功 | 376 / 419 | 89.74% |

407 次误唤醒均来自其他词。419 条 `yes` 和 61 条独立背景声在待唤醒状态下均未触发 `go`。

[测试结果](outputs/training/full/test_metrics.json) · [训练曲线](outputs/training/full/training_curves.png) · [混淆矩阵](outputs/training/full/confusion_matrix.png) · [权重](outputs/training/full/best_model.pt) · [模型配置](outputs/training/full/model_config.json)

## 本地 CPU 演示

解压完整项目后，在包含 `demo.py` 的目录安装依赖并启动服务，然后打开 [本地演示](http://127.0.0.1:8765/)。程序加载包内的最佳权重和配置，可以直接识别。服务只监听本机。

在 Windows 上，安装依赖后也可以双击 [start_demo.cmd](start_demo.cmd)。看到演示地址后保持启动窗口打开，再用浏览器访问该地址。电脑重启后可用这个文件再次启动。

```powershell
python -m pip install "torch>=2.6" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python demo.py
```

若当前工作区使用 Codex 随附的 Python 和已安装的 `.torch-deps`、`.local-deps`，可直接在项目目录运行：

```powershell
& "$env:USERPROFILE\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -c 'import sys; sys.path[:0] = [".torch-deps", ".local-deps"]; import demo; demo.main()'
```

端口冲突时可启动 `python demo.py --port 8766`，然后访问对应端口。

本地训练页会显示当前训练环境检测到的显卡和 CUDA 版本。「自动选择」会优先用 CUDA，未检测到时使用 CPU。手动选择「CUDA GPU」时，训练日志会列出实际使用的显卡。实时推理仍使用 CPU。

CUDA 训练需要支持 CUDA 的 NVIDIA 显卡、可用的驱动和当前 Python 环境中的 [CUDA 版 PyTorch](https://pytorch.org/get-started/locally/)。安装后重启演示服务。在启动服务的同一个环境中运行 `python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"`，应看到 CUDA 版本和 `True`。在此工作区使用 Codex 随附的 Python 时，`start_demo.cmd` 会优先使用项目中已安装的 `.cuda-deps`。

### 答辩演示的四个功能区

| 功能区 | 展示与操作 |
| --- | --- |
| 数据准备 | 查看 Speech Commands v0.02 的官方数据划分、四类计数和预处理流程。点击「准备或验证本地数据」复用现有缓存，首次运行会下载并生成特征。 |
| 模型训练 | 选择「快速验证」演示一轮训练与 CPU 权重回读，或选择「完整训练与测试」。可设置批大小、学习率、计算设备和完整训练轮数，也可开启仅应用于训练集的频谱时间与频带遮挡。日志显示实际训练损失、验证损失、验证准确率与宏平均召回率。 |
| 结果评估 | 初始完整训练和最近一次完整训练均可查看独立测试集指标、训练曲线和混淆矩阵，也可下载权重与模型配置。最近一次快速验证可查看训练信息与导出产物。 |
| 实时推理 | 使用本机麦克风或短 WAV，查看频谱、预测及置信度。说 `go` 唤醒，再说 `yes` 打开识别记录。 |

答辩时依次打开「数据准备」「模型训练」「结果评估」「实时推理」。现场用「快速验证」展示运行过程，再切到「初始完整训练」讲解独立测试指标。先输入 `yes`，接着输入 `go` 和 `yes`，最后重置并测试背景声。

网页训练使用本机算力。Colab 训练仍可使用 [训练笔记本](ts3_training.ipynb)。本机训练日志和产物位于 `data/workbench/<运行编号>/`。服务启动时加载初始完整训练权重。在「结果评估」选择通过 CPU 加载验证的完整训练记录，点击「用于实时推理」即可切换本次服务运行使用的模型。重启服务会恢复初始权重。

在命令行也可以自定义参数。例如下面的命令会训练完整数据集并开启频谱遮挡。

```powershell
python train_ts3.py --mode full --epochs 8 --batch-size 128 --learning-rate 0.002 --device auto --augment
```

### 麦克风实时分析

在 Edge 或 Chrome 中打开本地演示，点击「开启麦克风」，按浏览器提示允许访问。看到「麦克风监听中」后，直接对电脑说话。浏览器约在 320 ms 后开始分析，首段不足 1 秒的音频用前置静音补齐。随后每 80 ms 分析最近 1 秒的音频，界面通常每 250 ms 刷新，确认新指令时立即更新。相邻窗口的预测达到阈值并指向同一关键词后才会执行。程序复用已有的四类模型，`go` 阈值为 0.50，`yes` 阈值为 0.42。

「重新待唤醒」会清除当前分析窗口并继续监听。「停止监听」会释放麦克风。实时音频在本机处理，不写入音频文件。记录页显示本次会话触发的指令和状态变化。

开启后，「麦克风输入音量」显示网页实际收到的声音强度，下面会显示当前输入设备。如果说话时读数一直很低，可在页面切换输入设备，或在 Windows「设置 → 系统 → 声音 → 输入」测试麦克风。如果读数有变化，查看右侧「模型预测」可以判断模型把声音分到了哪一类。待唤醒时，实时推理会为偏弱的输入提供有限增益，音量条仍显示采集时的原始音量。

暂停监听后也可上传短 WAV 或使用内置样例。上传上限为 2 MB、10 秒。播放器播放原始音频，频谱和模型使用前 1 秒，短片段补零。点击「开始识别」执行一次分析。

### 录屏顺序

| 顺序 | 音频或操作 | 画面 |
| --- | --- | --- |
| 1 | 开启麦克风并授权，看到「监听中」后说 `yes` | 预测是 `yes`，系统保持「待唤醒」 |
| 2 | 单独说 `go`，等状态更新 | 显示「已唤醒」、模型预测和梅尔频谱图 |
| 3 | 单独说 `yes` | 打开「识别记录」，显示触发和状态变化 |
| 4 | 点击「重新待唤醒」，保留几秒环境声 | 保持「待唤醒」，实时频谱继续更新 |
| 5 | 点击「停止监听」 | 浏览器释放麦克风 |

也可以在唤醒前输入「其他词」样例，展示系统保持待唤醒。新子界面的关键词可在 `demo_web/app.js` 的指令映射中登记，同用现有唤醒逻辑。

四条样例保存于 [demo_samples](demo_samples/)，来自 Pete Warden / Google 的 Speech Commands v0.02 官方测试包。文件按用途重命名，WAV 内容保持原样。[样例来源和原文件名](demo_samples/sources.json) · [CC BY 4.0 许可](https://creativecommons.org/licenses/by/4.0/)

[麦克风端到端测试](outputs/demo/live-verification.json) · [实时控制台截图](outputs/demo/live-console.png) · [实时识别记录截图](outputs/demo/live-records.png) · [WAV 演示实测记录](outputs/demo/verification.json)

## 答辩材料

[可编辑答辩 PPT](outputs/defense/TS-3_语音关键词识别_结课答辩.pptx) · [90 秒录屏脚本](outputs/defense/TS-3_90秒录屏脚本.txt)

## 更新在线演示

在已安装项目依赖的环境运行 `python build_pages.py`。脚本将已发布训练记录的 PyTorch 权重导出为浏览器模型，把网页、测试产物和训练笔记本组装到 `docs/`。GitHub Pages 从 `main` 分支的 `/docs` 发布。

## 本地答辩演示

运行 `start_demo.cmd`，打开启动窗口显示的地址，从「数据管理」加载数据。默认读取项目 data 目录，也可指定存放 speech_commands_v0.02.tar.gz 的目录。官方划分使用数据集清单，自定义划分按说话人分组，以整条背景录音为分配单位。比例滑块指定目标，页面显示核验后的实际数目。

在「模型配置」选择轻量 CNN 或本机深度可分离 CNN，再到「训练管理」选择完整训练、设备和轮数。「本轮结束后停止并保存」会写入模型、优化器、调度器、历史指标和随机数状态。刷新后可从检查点继续。训练完成后自动打开本次评估。模型管理支持命名保存、加载、下载和在 PyTorch 版导出 ONNX。浏览器小样本模型保存在训练时使用的浏览器内。实时推理支持 WAV 和麦克风，先说 go 唤醒，再说 yes 打开记录。
