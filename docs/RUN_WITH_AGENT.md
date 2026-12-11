# 给 Codex / 其他 Agent 的完整执行说明

目标：在用户已授权的机器上，从材料到可使用的个人改写界面完成一次运行。
你需要有文件读写和终端权限。当前模式如果禁止执行，只能报告计划，不能宣称已执行。
`AGENTS.md` 是 Codex 的仓库入口，Claude Code 通过 `CLAUDE.md` 自动加载它；其他 Agent 不保证自动读取，应明确打开本文件。

## 0. 确认一次必要信息

先看用户要求、已有配置和材料说明。能查到的不要再问：

- 原始材料目录；哪些文件/说话人是本人。用户说“全部是我的材料”可以配置 self。
- GPU 在本机还是 SSH 主机；用户已有的专用目录和虚拟环境。
- 资源使用授权。不要自行租 GPU、购买 API、改驱动或公开上传。

缺本人身份时只问身份；缺 GPU 时可以先完成 CPU 数据流程，报告训练未开始。
不能因为不知道前文就自动排除表达完整的材料，也不能补前文。

## 1. 初始化与环境检查

在仓库安装 CPU 包：`python -m pip install -e .`。生产工作建议在虚拟环境中进行。
工作区若没有 voice.toml，执行 `write-like-me init --workspace WORKSPACE`。
`init` 不覆盖已有输入目录；已有配置不能再次 init 覆盖。
设置来源映射（docs/DATA.md）和执行环境（docs/SETUP.md）。

执行 `write-like-me doctor --workspace WORKSPACE --gpu`。GPU 不通过也可以继续
准备数据，但不能把训练或推理标成完成。报告缺包/驱动/BF16/连接等具体原因。

## 2. 导入与逐批处理

执行 `write-like-me ingest --workspace WORKSPACE`，记录当前 run_id。
先看 status.lineage：未变记录可能已从上一运行复用，不需要重新生成。
复用不代表这次重新审核，保留其原 actor；新增和待处理批次仍须逐条完成。
执行 `write-like-me next --workspace WORKSPACE`，读取返回的 JSON 批次：

| stage | 必读提示词 | 必须完成的工作 |
|---|---|---|
| clean | prompts/clean.md | 对照原文，最小清洗、类别、保留/排除/待核 |
| pair | prompts/pair.md | 逐条生成真实的 AI 侧表达，不使用模板冒充 |
| review | prompts/review.md | 回看原文、目标、AI 稿，检查含义、语气等六项 |

把回答存到工作区的 JSONL 文件，运行：

```bash
write-like-me accept --workspace WORKSPACE --batch BATCH_JSON --response RESPONSE_JSONL
write-like-me next --workspace WORKSPACE
```

每批必须覆盖所有 ID。hold/exclude 也是处理结果，写清真实理由。不要求人逐条校准，
但不能谎称人已经认可。除非用户明确要求，不调用其他 API 发送私人语料。
你可以在工具调用中保存自己实际写出的文本；Python 循环只能保存/汇总，不能冒充生成。

一直处理到 `ready_to_build`。如果有漏条、改动过的来源、过期批次或无法解释的数字差异，
修复对应回答后重试；不要删除校验。已经接受的决定不能原地覆盖。
单条错误使用 `write-like-me reopen --workspace WORKSPACE --record-id ID --from-stage clean|pair|review --reason "具体问题"`。
命令中的阶段三选一；从出错的最早阶段开始，后续阶段失效，其他记录保留。
它会建立派生运行，之后 next/accept/build 均使用新 run；不自动训练，也不覆盖历史。
若要全部重做，增加 voice.toml 的 `curation_revision` 后 ingest。
旧版工作区缺规则版本信息，不能假定其审核方式相同，按 DATA.md 的兼容说明处理。

## 3. 构建训练集

执行 `write-like-me build --workspace WORKSPACE`。检查 data_report 和 reviewed_records：
所有源记录均有结果；进入训练的必须完成三个阶段；排除、待核保留来源和理由。
不把 standalone 好的/没问题等低信息项混进训练。保留有价值的问题和指令。
默认全部有效配对训练，无验证/测试切分；examples 是回归展示，不称为独立测试。

训练唯一输入是 bundle/train.messages.jsonl，不要把所有 JSONL 文件一起训练。
顺序固定为 system、user（AI 侧）、assistant（本人目标），只监督 assistant tokens。

## 4. 真正启动、监督训练

GPU 环境可用后，依次执行：

```bash
write-like-me smoke --workspace WORKSPACE
write-like-me train --workspace WORKSPACE
write-like-me compare --workspace WORKSPACE
```

也可用 `write-like-me run --workspace WORKSPACE --train` 顺序执行。
smoke 使用最长的至多 16 条做两步；正式训练从固定基模重新开始。
每条都检查模板边界、长度和 loss mask。长度不合适时停止并报告，不静默截断。
看阶段返回码、events/status 和最终产物。工具返回会话号时继续检查，不能把启动当完成。
SSH 模式下远端任务独立于会话运行；断线或本地等待超时后，重新执行同一命令会接回正在运行的任务，
不会重复启动；GPU 文件锁也会拒绝重叠运行。

检查点存在且训练未完成时：`write-like-me train --workspace WORKSPACE --resume`。
远端完成而本地缺产物时：`write-like-me collect --workspace WORKSPACE`。
不得把 smoke_adapter 当作正式 adapter；不得在已有个人定版模型目录训练。
已完成的正式训练再次执行会校验并返回已有结果，不再多训一轮。

## 5. 对比、界面、反馈

compare 必须从保存的 adapter 重载，生成同精度基模与微调后的同一组样例。
打开 bundle/comparison.html，查看截断、think 标签、语义缺漏，保留原始输出。
不要挑选几个好例子就声称整体变好。是否像用户由用户自己判断。

启动 `write-like-me serve --workspace WORKSPACE --port 8765`，打开本机地址。
验证一次粘贴、改写、编辑、保存、重开、导出；使用独立验收工作区，不能把测试评价当作本人反馈。
右侧修改稿不覆盖模型原文，差评不能当作好的训练答案。反馈必须先复核和去重。

## 6. 完成与交接

完成报告必须分别写清：数据条数与筛除原因、GPU/模型/参数、训练和准备时间、
实际验证项目、八例对比入口、使用入口、失败与未验证事项。
只有真实训练、保存权重重载、对比与页面链路都通过，才可说完整 GPU 流程完成。

上下文或额度不足时，保存以下信息到工作区交接文本：run_id、当前阶段、最后成功批次、
仍运行的 PID/日志位置、失败原因、下一条准确命令。下一 Agent 先读 status 和这些文件继续。

### 恢复提示词

```text
阅读 AGENTS.md、docs/RUN_WITH_AGENT.md 和我的工作区交接记录。
先运行 write-like-me status --workspace WORKSPACE，并检查已有任务状态。
从尚未完成的阶段继续，不重新生成已接受批次，不覆盖权重，也不把启动当作完成。
遇到环境阻塞时完成不受影响的部分，明确报告阻塞和下一步。
```
