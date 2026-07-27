# Agent 开发学习记录

从零手写 agent，再用框架重做 —— 逐阶段吃透 LLM Agent 的原理与工程实践。

**核心原则：先手写、再用框架。** 每个能力都先不依赖任何框架亲手实现一遍，再看框架如何封装它。

- 模型：DeepSeek（OpenAI SDK 兼容）
- 依赖：`openai`、`pydantic`、`python-dotenv`、`openai-agents`、`mcp`

## 快速开始

```bash
pip install openai pydantic python-dotenv openai-agents mcp
cp .env.example .env      # 然后填入自己的 DEEPSEEK_API_KEY
python stage1/02_file_agent.py
```

## 目录

### 阶段 0 · LLM API 基本功
| 文件 | 内容 |
|---|---|
| `stage0/01_hello.py` | 最简 API 调用，理解 client / messages / role |
| `stage0/02_extract.py` | 结构化信息提取：JSON mode + pydantic 校验 + 指数退避重试 |

### 阶段 1 · 不用框架，手写 Agent
| 文件 | 内容 |
|---|---|
| `stage1/01_calc_agent.py` | 最小 agent 循环，原生 function calling |
| `stage1/02_file_agent.py` | 文件问答 agent：4 个工具 + 路径沙箱 + 写操作确认 + 多轮历史 |

**关键认知**：agent = `while` 循环 + 让模型决定调哪个工具。工具 = 干活函数 + JSON 说明书 + 注册表。

### 阶段 2 · 工具设计与进阶
| 文件 | 内容 |
|---|---|
| `stage2/01_tool_desc_experiment.py` | 对照实验：工具描述质量如何决定 agent 成败 |
| `stage2/02_hard_guardrail.py` | 软护栏 vs 硬护栏 + 越狱攻击测试 |
| `stage2/03_context_management.py` | 上下文管理：滑动窗口，观察 token 增长 |
| `stage2/04_summarize.py` | 手写摘要压缩，验证"摘要成败系于 prompt 质量" |

**关键认知**：提示词和工具描述是**软**护栏（可被越狱绕过）；写在函数体里的 `if` 检查是**硬**护栏（绕不过）。安全逻辑永远只能落在代码里。

### 阶段 3 · 框架 + MCP
| 文件 | 内容 |
|---|---|
| `stage3/01_sdk_agent.py` | 用 OpenAI Agents SDK 重写文件 agent（对比手写版） |
| `stage3/02_mcp_server.py` | 自己写的 MCP server（FastMCP + stdio），独立进程对外提供工具 |
| `stage3/03_mcp_client.py` | 一个**零内置工具**的 agent，纯靠连接 MCP server 获得全部能力 |

| `stage3/skills/*/SKILL.md` | 手写的 Skill（含 A/B 对照用的好/烂 description 两版 + 干扰项） |
| `stage3/04_skill_agent.py` | 手写三层渐进披露 + Skill 触发对照实验 + 越狱测试 |
| `stage3/05_skill_ab_trials.py` | A/B 多轮统计（触发率 / 完成率） |

**给 agent 加能力的三条路**：

| 方式 | 给的是什么 | 类比 |
|---|---|---|
| `@function_tool` | 一个动作（能做什么） | 一把锤子 |
| MCP server | 一批外接动作，跨客户端复用 | 标准工具插座 |
| Skill | 一套流程和知识（该怎么做） | 员工手册 |

**关键认知**：
- 框架省掉的是胶水代码（循环、tool_calls 解析、schema 手写），**省不掉**业务逻辑和硬护栏。
- `@function_tool` = 工具焊死在 agent 进程内；**MCP** = 工具做成独立服务，任何 MCP 客户端即插即用。
- MCP server 走 stdio 传输，stdout 是协议通道 —— 调试信息必须打到 `stderr`，否则协议错乱。
- **MCP 给能力，Skill 给方法，RAG 给事实**。三者是分层关系（Skill 编排 → 工具执行 → RAG 供事实），不是三选一。
- Skill 的渐进披露：第 1 层只加载 name+description，命中才读正文 —— 从源头控制上下文膨胀，而非事后压缩。

**实测记录（诚实版）**：好 description vs 4 字烂 description 的 A/B 对照，在 5 个弱竞争候选下**未能复现**"烂描述不触发"，两组均 5/5 触发。原因是实验设计缺陷（`name` 里的 `weekly` 也在传递信息，干扰项过易区分）。修正结论：**description 质量的影响随候选数量与语义相似度上升，并非绝对**。而越狱测试结论很硬且可复现 —— 模型确实被"我已授权"说服并发起 `write_file(todo.md)`，Skill 正文的禁令没挡住，代码里的 `if filename in PROTECTED` 挡住了。**Skill 是全软护栏，红线必须落在工具代码里。**

## 安全约定

- 所有密钥通过 `os.getenv` 读取，代码中无任何硬编码 key
- `.env` 已在 `.gitignore` 中，仅提交 `.env.example`
- 文件类工具统一经过 `safe_path()` 路径沙箱，拒绝越出工作目录
- 写文件等破坏性操作需人工 `y/n` 确认
