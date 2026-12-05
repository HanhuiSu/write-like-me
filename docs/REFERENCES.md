# 参考与致谢

参考这些项目的文档和接口组织，训练方法继续使用我们的“保留原话 + AI→本人配对”。

- [Unsloth](https://github.com/unslothai/unsloth)：本项目沿用的训练/推理库。
- [Unsloth Notebooks](https://github.com/unslothai/notebooks)：按模型组织数据准备、训练和推理的完整示例。
- [Qwen3.5 微调指南](https://unsloth.ai/docs/models/qwen3.5/fine-tune)：模型特定限制和配置说明。
- [LLaMA-Factory 数据文档](https://github.com/hiyouga/LlamaFactory/blob/main/data/README.md)：字段映射与数据格式示例的组织参考；未把 LLaMA-Factory 作为运行依赖。
- [MLX-LM LoRA 文档](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md)：调研过苹果芯片路线；第一版未集成，不能宣称支持。
- [Codex AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md)：仓库级 Agent 指引的官方机制。其他 Agent 需显式读取文档。
- [QLoRA](https://arxiv.org/abs/2305.14314)：冻结低比特基模、训练低秩适配参数的研究。

这些链接是阅读参考，不表示参考项目为我们的数据方法或结果背书。
本仓库原创代码采用 MIT；依赖代码和基模仍按各自许可证使用。
发布前应阅读所选基模的模型卡，本仓库不分发原始基模或作者个人 adapter。
