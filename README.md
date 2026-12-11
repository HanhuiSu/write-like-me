# Write Like Me｜让 AI 写得像你

放入你平时写的文字、说话的录音转写，让 Codex 或其他 Agent 帮你整理数据、微调模型，做出一个保留你个人语气的改写工具。

## 先看一个真实改写例子

下面来自作者已完成的历史个人实验，输入是专门编写的展示文字；不是本次通用代码的新 GPU 验收。

| 输入 | 历史 9B 全量版输出 |
|---|---|
| 我并不是认为这个方案完全不可行，而是认为现有证据还不足以证明它值得投入。至少在本周，我不会继续增加预算。 | 我不是说这个方案完全不可行，我是说这个方案目前来看，证据还不足以证明它值得投入。至少本周我不会再给它加预算了。 |

口语风格更像本人，不代表含义永远保留完整。其他样例仍出现过限定遗漏，详见[历史对比与局限](docs/METHOD.md)。

## 用起来是什么样

![Write Like Me 改写界面：合成内容演示，非模型实测结果](assets/rewrite-demo.png)

*截图中的输入、输出均为合成演示内容，没有加载模型或使用私人反馈。真实使用时可以直接编辑结果并保存。*

```mermaid
flowchart LR
    A[准备材料：本人文字与录音转写] --> B[交给 Agent：整理、配对、复核与微调]
    B --> C[使用：粘贴改写、修改与保存反馈]
```

准备自己的材料和支持的 NVIDIA GPU 后，从下面的[开始方式](#给普通使用者的开始方式)进入。
还没准备 GPU，可以先运行[合成示例流程](#先体验流程不需要-gpu)。

## 为什么做这个项目

我平时会把自己的一些想法记下来，然后让 AI 帮我整理成帖子或者长文。但我发现一个问题，整理完之后，意思是那个意思，读起来也挺通顺的，就是不像我说的话，AI 味还是很重。

我也试过改提示词，把自己之前写的东西给它参考，让它写得更像我一点。改来改去，我觉得效果还是不太理想。

所以我就想，那能不能直接拿我自己平时说的话、写的东西，去微调一个模型？让它帮我整理内容的时候，也能保留我的用词、说话的语气，还有我自己的表达习惯。我想试一下这个，所以就做了这个项目。

## 这个项目怎么做

**材料 → 最小清洗 → AI 表达与本人表达配对 → 复核 → LoRA 微调 → 对比 → 改写与反馈。**

这里最重要的经验是：清洗不能把人的表达“优化掉”。保留“我觉得”、
重复强调、判断强弱和自然语序，只修确定的错字、机械口吃。

[English quickstart](docs/QUICKSTART_EN.md) · [完整 Agent 指引](docs/RUN_WITH_AGENT.md) ·
[安装与硬件](docs/SETUP.md) · [数据格式](docs/DATA.md) · [方法与案例](docs/METHOD.md) · [验证状态](docs/VALIDATION.md)

## 准备什么材料

**放什么：** 你自己写或说的原话。比如发过的帖子、笔记、日记、聊天里你本人的发言、
会议或口述录音的文字转写。越接近你平时自然表达的越好。

**不要放：** 别人写的内容、转发和摘抄、AI 帮你写或润色过的文字、模板化的通知/邮件。
它们会把别人的风格当成“你”来学。混有他人发言的材料（聊天、会议）可以放，
但要用说话人标签标明哪个是你，其他人的发言会被自动排除。

**格式：** UTF-8 的 TXT、Markdown、JSON、JSONL。录音需先自行转成文字。
TXT/Markdown 按空行分段，一段一条。详见 [数据格式](docs/DATA.md)。

**多少：** 没有验证过的最低数量。作者的案例用了 1,666 条和 3,238 条有效配对。
经验上建议至少准备几百段本人原话；太少时模型可能只学到零星口头禅。
材料会经过筛除，最终进入训练的条数会少于你放入的段数。

**隐私：** 清洗、配对和复核由你使用的 Agent（Codex、Claude 等）逐条完成，
**材料原文会发送给该 Agent 的服务商处理**，适用其数据政策。介意的内容请先删除或替换。
本仓库本身不上传你的材料、模型或反馈，网页只在本机运行。

## 给普通使用者的开始方式

1. 下载仓库，在仓库内建立 `workspaces/my-voice/input/`，按上一节放入材料。
2. 用 Codex、Claude Code 或其他能读写文件、执行命令的 Agent 打开仓库。
3. 复制下面这段话，填好自己的硬件与说话人信息：

```text
请先阅读 AGENTS.md 和 docs/RUN_WITH_AGENT.md，按仓库流程完成我的文风模型。
材料在 workspaces/my-voice/input/。请保留原话和语气，不要润色我的训练目标。
材料归属：[全部是我的文字 / 按文件说明本人说话人标签，其他人排除]。
GPU：[本机 NVIDIA / 我的 SSH 别名、远端专用目录、Python 虚拟环境路径]。
我授权在上述资源上准备数据、下载指定基模、试跑、训练一轮、生成对比并启动本机界面。
使用默认 9b-nf4 配置；若环境不满足，报告具体问题，不擅自改模型或租用 GPU。
清洗、配对和复核由你逐条完成，不需要额外模型 API。可疑材料留档，其他材料继续。
不要每阶段都停下来问我；持续检查已启动的任务，完成后给我结果和使用入口。
不要公开我的材料、上传模型或自动开始下一轮训练。
```

“当前 Agent 完成”意味着消耗该 Agent 的上下文/额度，不代表数据处理免费。
长任务仍受 Agent 会话和权限限制；本工具保存批次和 checkpoint，支持接着跑。

## 自己操作或检查流程

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
write-like-me init --workspace workspaces/my-voice
# 编辑 voice.toml / sources.json，确认材料归属和 GPU 位置
write-like-me doctor --workspace workspaces/my-voice --gpu
write-like-me run --workspace workspaces/my-voice
```

`run` 若返回 `awaiting_agent`，表示还没有完成：Agent 要读取返回的批次和对应
`prompts/` 文件，保存真正的逐条回答，然后执行 `accept`。循环直到可 build。

```bash
write-like-me accept --workspace workspaces/my-voice --batch /path/to/batch.json --response /path/to/response.jsonl
write-like-me next --workspace workspaces/my-voice
# 全部语义步骤完成后：
write-like-me run --workspace workspaces/my-voice --train
write-like-me serve --workspace workspaces/my-voice --port 8765
```

完成后打开 `http://127.0.0.1:8765`，粘贴文字、改写、直接修改并保存反馈。
原文、模型输出、最终版本分别保存，反馈不会自动进入训练集。
本机网页不公开到互联网；SSH 模式也不在远端开放 HTTP 端口。

## 补充材料和修正一条数据

0.2.0 支持增量整理：补入材料后再次 `ingest`，可确认未变的记录复用原决定，只处理新增、变更和待处理项。
查看 `status.lineage` 了解复用数量与原因。规则版本或 `curation_revision` 改变时不复用。

```bash
write-like-me ingest --workspace workspaces/my-voice
write-like-me status --workspace workspaces/my-voice
# 某一条的 AI 输入写错：另建派生运行，从配对阶段返修
write-like-me reopen --workspace workspaces/my-voice --record-id RECORD_ID --from-stage pair --reason "输入增加了原文没有的理由"
write-like-me next --workspace workspaces/my-voice
```

原决定和模型不覆盖，其他记录保持可追溯；返修不会自动训练。
旧版工作区缺少规则版本时不会自动复用。详见[数据与返修说明](docs/DATA.md)。

## 先体验流程，不需要 GPU

```bash
python scripts/demo.py --workspace workspaces/demo
write-like-me status --workspace workspaces/demo
```

这会回放 32 条人工编写的合成示例及预先给定的配对，验证格式与流程。
**它不会训练，也不是“脚本自动生成了个人语料”。** 决定来源标记为 `fixture_replay`。

## 第一版范围

- 中文文风为主；保留来源语言。英文/其他语言的个人风格效果尚未验证。
- 输入：TXT、Markdown、JSON、JSONL，包含已有录音转写；不自动转录音频。
- GPU：NVIDIA、BF16 支持；Linux 为历史实测路线，WSL2 是待实测目标。
- 操作端：Python 3.11+；macOS 可控制远端 GPU。原生 Windows/WSL2 实测状态见验证表。
- 默认：Qwen3.5-9B-Base、NF4 QLoRA；可选 4B BF16 LoRA。不是任意模型适配框架。
- 不支持 Apple Silicon 本机训练，不内置付费 API、云 GPU 购买、公开托管或自动发布。
- 不附带作者的私人语料和 LoRA 权重。每位用户训练自己的版本。

## 为什么采用配对

输入是较中性、规整的 AI 表达，目标是本人尽量不改动的原话。
模型学的是“同样的意思怎样换成我的表达”，不是直接学会回答语料里的问题。
我们的历史案例中，过度清洗曾使结果不像本人；恢复原话后，用户评价改善。
最终用户更喜欢 9B 全量版，但仍会编辑发帖文字。详见 [完整方法与限制](docs/METHOD.md)。

## 成本与结果边界

总成本包括 Agent 语料处理、约数十 GB 的基模下载/存储、GPU 训练与推理。
历史 9B 正式训练约 9 分 55 秒，不包含下载、清洗、配对、加载、试跑和评估。
更长文本和不同环境会改变显存与耗时；先运行 doctor 和最长样本试跑。
训练 loss、八个展示样例或保存出权重，都不能单独证明“更像你”。

## 开发与发布

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
node --check src/write_like_me/web/app.js
node --test tests/test_web.js
python scripts/release_check.py
```

代码 MIT；模型及依赖遵循各自许可证。参考与致谢见 [REFERENCES](docs/REFERENCES.md)。
发布采用文件白名单；不要直接把你的工作区或个人项目整体上传。
本人用户名、主机、IP、邮箱等写进被 git 忽略的 `.release-private-patterns`（每行一个正则），
不要写进公开的检查脚本。
