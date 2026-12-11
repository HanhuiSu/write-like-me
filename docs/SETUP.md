# 安装、硬件和故障恢复

## CPU 操作端

Python 3.11+，核心和网页无第三方运行依赖。建议新建虚拟环境后安装 `pip install -e .`。
macOS/Linux 用 `source .venv/bin/activate`；Windows PowerShell 用
`.venv\Scripts\Activate.ps1`。这只是 CPU 操作端，不能把 Mac 的 GPU 当 CUDA 使用。

## NVIDIA GPU 端

训练目标环境：Linux 或 WSL2、支持 BF16 的 NVIDIA GPU、Python 3.11。
历史实测机器是 12GB RTX 4070 SUPER。不同卡、文本长度和软件版本需要重新试跑；
不要仅凭显存数字承诺一定能运行。4B BF16 不一定比 9B NF4 更省显存。

准备一个新的训练虚拟环境，不升级用户已经定版的实验环境：

```bash
python3.11 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-training.txt
python -m pip install -e .
```

这些版本来自原项目实测环境。新环境安装与 GPU 验证状态详见 VALIDATION.md；
不能在安装失败时自动改为浮动最新版并声称复现。保存 pip freeze 和错误，按兼容性另测。
CUDA 运行库由 PyTorch wheel 携带，宿主 NVIDIA 驱动仍需兼容且正常工作。

本机 voice.toml：

```toml
[execution]
mode = "local"
host = ""
remote_dir = ""
python = "/absolute/path/to/.venv-gpu/bin/python"
```

Windows 用户在 WSL2 内训练时应在 WSL2 内运行 CLI；原生 Windows GPU 训练不在首版验收范围。

## SSH 模式

先确认用户已有 `ssh my-gpu` 可连接，不在配置中保存密码。远端环境按上节准备。
Mac/Windows 操作端只需要 CPU 包和 OpenSSH。远端不必手工复制整个私人项目。

```toml
[execution]
mode = "ssh"
host = "my-gpu"
remote_dir = "/home/your-user/write-like-me-work"
python = "/home/your-user/venvs/write-like-me/bin/python"
```

路径使用真实绝对路径，不支持 `~`，不要使用根目录或其他项目目录。
仅同步包代码和当前冻结训练 bundle。远端运行在 remote_dir/runs/run_id，
完整 checkpoint 留在远端；adapter、tokenizer、对比和日志报告会 collect 回本机。
SSH 模式下 smoke/train/compare 在远端以独立会话后台运行，日志写到远端 bundle 的
`.job-<阶段>.log`，本机每 10 秒拉取一次进度。断线会自动重试 30 分钟；本机 Control+C
只停止等待，不停止远端任务。远端目录按 `run_id-训练配置指纹` 区分。
基模按固定 revision 缓存在 GPU 主机，不把数十 GB 权重放进 Git。
网页经 SSH 标准输入/输出调用模型，不使用公网推理端口。

## 常见问题

| 问题 | 处理 |
|---|---|
| nvidia-smi 驱动/库不匹配 | 停止 GPU 阶段，由主机管理员恢复匹配驱动；Agent 不自动重启/重装 |
| CUDA 不可用 / 不支持 BF16 | 按 doctor 报告修复或显式选择另一台支持的主机，不转 CPU 假装训练 |
| GPU 显存不足 | 查看其他进程和最长样本试跑；不自动杀进程、换模型、删语料或截断 |
| 首次很慢 | 区分基模下载、量化加载、编译和实际生成时间 |
| 无法安装固定依赖 | 保留安装日志，单独验证兼容组合，不能宣布已复现 |
| 原文或输出太长 | 按自然段处理；输入明确拒绝，输出达到上限明确提示 |
| 配置/材料已变化 | 重新 ingest，旧 run 保留；0.2.0 可复用符合条件的原决定，查看 status.lineage |
| 某一条整理错了 | reopen --record-id ID --from-stage clean/pair/review --reason 原因；阶段三选一，不改旧文件 |
| 运行正忙，无法 build | 结束该运行的训练或推理后重建；不要删除锁文件绕过检查 |
| SSH 中断 | 远端阶段独立于 SSH 会话运行，断线不会中止。恢复后重新执行同一命令即可接回（不会重复启动）；断线期间已结束会直接报告结果。进程不在但未完成时再用 train --resume |
| 端口占用 | serve --port 8766；不要停止无关服务 |
| 停止网页 | 在启动终端 Control+C；模型空闲 20 分钟自动释放，页面也可手动释放 |

复制备份反馈时先停止服务，再复制整个 local-data 目录，避免遗漏 SQLite WAL。
准备空间需要包含基模缓存、adapter、checkpoint 和虚拟环境；doctor 报告可用空间，
具体下载大小会随模型变化，不会自动删除用户已有文件来腾空间。
