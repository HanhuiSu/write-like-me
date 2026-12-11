# 材料格式与可追溯记录

## 选材

适合：本人原创的帖子、笔记、日记、文章草稿；聊天或会议中本人的发言；
本人口述录音的文字转写。口头词、重复、自我修正都是风格的一部分，不需要事先整理。

不适合：他人文字、转发摘抄、引用段落、AI 生成或 AI 润色过的文字、
格式化模板（通知、公文、代码、表格）。只有一两个字的回复（“好的”“收到”）
信息太少，清洗阶段通常排除。

数量：没有验证过的最低数量。作者案例的有效配对为 1,666 条（恢复版）和
3,238 条（全量）。建议至少准备几百段本人原话；最终训练条数会少于输入段数，
因为非本人、重复、空白、归属不明和含义不清的记录会被排除或待核。

隐私：分批处理由用户选用的 Agent 完成，材料原文会发送给该 Agent 的服务商，
适用其数据与保留政策。介意的人名、地址、联系方式、账号等请在放入前删除或替换为
占位词；本工具不做自动脱敏，Agent 也不会擅自改写原文。

## 输入

所有文件使用 UTF-8。TXT/Markdown 按空行分段，保留原始段落及字符偏移；
不是自动转录、语义切段或自动提取标题。Markdown 标记是否保留由清洗阶段逐条判断。

JSON 可以是记录数组或 `{"records":[...]}`，JSONL 一行一条。默认文本字段是 text。
字符串数组也可导入。空材料、非本人和精确重复被留档；不支持的文件格式明确报错。
JSONL 行必须是合法 JSON；不要把 JSONL 包在 Markdown 代码块内。

```json
[{"text":"我觉得这个先做小一点，看看有没有人用。","speaker":"我"},
 {"text":"我建议你直接扩张。","speaker":"同事"}]
```

在工作区 sources.json 指定映射：

```json
[
  {"glob":"meeting.json","text_field":"text","speaker_field":"speaker","self_speakers":["我"]},
  {"glob":"exports/*.json","records_field":"data.records","text_field":"transcript.text","owner":"self"},
  {"glob":"posts/*.md","owner":"self"}
]
```

规则必须唯一匹配，不能重叠。支持点分隔的嵌套字典字段，不执行 JSONPath 或用户代码。
无 speaker_field 时使用该规则的 owner，再使用 voice.toml 的 default_owner。
有 speaker_field 时只能使用已给定的 self_speakers；缺说话人是 unknown，其他标签排除。
ChatGPT 等嵌套树形导出需先转换成一条一记录的格式；Agent 必须保留来源 ID/说明，
不能把助手回答当成用户文字。第一版不宣称兼容所有平台的原始导出。

## 中间记录

- corpus.jsonl：稳定 ID、来源相对路径和 SHA256、索引/偏移、原文与归属。
- decisions：clean / pair / review 的每条决定，不接受伪造的 user_approved 字段。
- batches / receipts：输入批次、完整覆盖、回答 SHA256 和回答快照。
- reviewed_records.jsonl：原文、清洗、配对、复核和是否进入训练的全记录。
- bundle：冻结 config、train.messages、行级 manifest、展示样例和数据报告。

数字/术语检查保留重复次数，并比较原文→目标、目标→AI；不是语义证明。
不同表述的同义转换可以由 Agent 逐项说明，不确定则 hold。
精确配对重复在构建时去重；第一版不宣称做了自动语义去重。

修改材料、来源规则、展示样例、`default_owner`、`input_dir` 或 `curation_revision` 后，
旧 active 状态会拒绝继续；重新 ingest 创建独立 run，旧文件保留。

## 增量整理（0.2.0）

`ingest` 从当前工作区的上一运行复用可确认未变的决定。匹配依赖原文、来源文件、
说话人/归属、实际匹配的来源规则、默认归属和输入目录；不凭行号或近似文本匹配。
同一文件插入新条目导致旧记录的索引和 ID 改变时，仍能找到完全一致的记录。
归属、空白和重复检查重新执行；规则自动排除/待核项不能绕过这些检查。
新增或改动的材料正常进入 next/accept；没有复用到的条目需要真实 Agent 再处理。

`status.lineage` 显示 added / changed / removed / unchanged、reused_records、
reused_decisions、reopened_records 及 reuse_status。changed 是同一来源中未匹配条目的
数量对账，不能推断两句话是同一条历史记录，也不用于授权复用。各阶段 pending 表示待处理数。
新决定中的 reused_from 保留来源 run、record、stage 和决定 SHA256；实际 actor 与
user_approved 原样保留，不生成虚假的新审核 receipt。旧运行是追溯依据，请一起保留。

增加 `curation_revision` 强制全部重新整理；整理规则版本不同也不复用。
修改 examples.json 只重建运行与展示样例，符合条件的配对仍可复用；build 继续拒绝样例重合。
重复 ingest 保持当前未变运行，包括返修产生的派生运行。

旧版工作区缺少规则版本时：原有状态、训练包仍可使用；跨运行自动复用和单条返修不启用。
若要进入新整理流程，增加 curation_revision 后重新整理一次，不改写旧记录。

## 单条返修

```bash
write-like-me reopen --workspace workspaces/my-voice --record-id RECORD_ID --from-stage pair --reason "输入增加了原文没有的理由"
write-like-me next --workspace workspaces/my-voice
```

RECORD_ID 来自当前 corpus.jsonl 或批次。reopen 创建新运行并切换 active，不覆盖旧决定、
训练包或模型。clean 起点重做三个阶段；pair 起点保留清洗、重做配对和复核；review 只重做复核。
上游必须已经 keep，不能跳过失败阶段；自动归属/重复/空白决定应修正来源后重新 ingest。
其他记录保留可追溯决定，仍待处理的记录继续待处理。新运行不复制旧 GPU 产物，
需处理完成、重新 build 并显式训练；返修和新增材料都不会自动启动训练。

GPU 位置（`[execution]`）、模型 profile、`[training]` 参数和批次大小不影响已完成的
整理结果，修改后继续使用同一个 run。训练参数或 profile 改变后，smoke/train/compare
会拒绝使用旧训练包，需先重新 build；已产生 GPU 结果的旧训练包会改名为
`bundle-<旧配置指纹>` 保留，SSH 远端也使用按配置区分的新目录。
本机 build 与训练/推理共用运行目录中的生命周期锁；忙碌时拒绝重建，目录不会被移动。

## 训练数据

只使用三角色 messages：system 是固定改写提示词；user 是“待改写文本：\n”加 AI 表达；
assistant 是最小清洗后的本人表达。默认一轮全部有效数据，不留验证/测试分割。
类别数量在 build 报告，目标 token 占比在训练前的 tokenizer audit 报告；它不等于梯度贡献。
长记录不截断：应回到材料副本按自然边界分段并保留原文件引用，然后创建新 run。

## 反馈

网页数据库位于工作区 local-data/run_id。分别保留 generation 原文、模型输出、版本元数据，
以及每次保存的最终文字、评价、备注和时间。再次修改另存，不覆盖历史。
导出 JSONL 全部标 pending_review；rejected 记录不等于训练目标。
新一轮数据需要再次审核、去重和显式训练，不会由保存按钮自动触发。

## 隐私与演示

默认忽略 workspaces、input、runs、反馈数据库、权重和密钥。发布工具采用白名单。
示例库是本项目为说明流程编写的合成文字，没有导出作者的私人讲话。
scripts/demo.py 使用现成示例重放，actor=fixture_replay，不能冒充真实 Agent 清洗验收。
使用在线 Agent 时，材料会进入你选择的 Agent 服务；“没有额外 API”不等于离线处理。
