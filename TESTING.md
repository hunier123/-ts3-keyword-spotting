# 测试版说明（test 分支）

这个分支是把 `main` 的结课项目做成**可验证的测试版**：内容与 `main` 一致，另外加了自检脚本和文件指纹。目的是让人拿到后能先用一条命令确认“文件没坏、依赖齐不齐、模型能不能跑”，再去跑演示。

`main` 保持答辩交付状态的稳定版本，测试、试用、反馈都在这条分支上进行。

## 与 main 的差异

| 新增 | 作用 |
| --- | --- |
| `tools/smoke_check.py` | 一条命令完成环境与产物自检 |
| `tools/manifest.sha256` | 48 个原始文件的 SHA-256 指纹，用于检测下载损坏或误改 |
| `TESTING.md` | 本文件 |

没有修改任何原有代码、模型或数据。

## 快速验证（约 3 分钟）

```powershell
# 1. 装依赖（CPU 版 torch，不需要显卡）
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 2. 自检
python tools/smoke_check.py

# 3. 启动演示，浏览器打开 http://127.0.0.1:8765/
python demo.py
```

Windows 上也可以在资源管理器里双击 `start_demo.cmd`。

## 自检会检查什么

| 检查项 | 说明 | 缺少依赖时 |
| --- | --- | --- |
| Python 版本 | 需要 3.9 及以上 | — |
| 文件完整性 | 逐个比对 48 个文件的 SHA-256 | — |
| 依赖 | numpy / scipy / matplotlib / torch | SKIP |
| 模型配置 | 四类顺序、阈值 `go=0.5`、`yes=0.42`、预处理参数一致 | — |
| 模型推理 | 加载 `best_model.pt`，对 4 个内置样例推理并核对阈值判定 | SKIP |

`--strict` 会把缺失的可选依赖也算作失败，适合 CI 或答辩前的最终检查：

```powershell
python tools/smoke_check.py --strict
```

退出码：`0` 通过，`1` 有失败项。

## 演示怎么测

| 步骤 | 操作 | 预期 |
| --- | --- | --- |
| 1 | 点「开启麦克风」并授权，先说 `yes` | 预测 `yes`，状态仍是「待唤醒」 |
| 2 | 单独说 `go` | 变为「已唤醒」 |
| 3 | 再说 `yes` | 打开「识别记录」 |
| 4 | 点「重新待唤醒」，保留几秒环境声 | 保持「待唤醒」，不误触发 |

没有麦克风时，用「实时推理」里的内置样例或上传短 WAV（≤2 MB、≤10 秒）同样能验证。

## 已知限制

- 演示服务只监听本机 `127.0.0.1`，局域网内其它设备无法直接访问；需要共享请自行改绑定地址。
- 麦克风采集要求 `localhost` 或 HTTPS，用 `127.0.0.1` 打开即可；`file://` 直接打开 HTML 不行。
- 首次运行「准备或验证本地数据」会下载约 2.43 GB 的 Speech Commands v0.02，只做推理验证的话不需要这一步。
- 仓库里没有 `data/` 数据集，训练相关功能需要重新下载数据集后才能用。

## 反馈

发现问题请开 Issue，附上 `python tools/smoke_check.py` 的完整输出和系统信息（`python -V`、`pip show torch`）。
