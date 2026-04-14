# AI Agent 核心概念：生产环境实践指南

本文档基于 [agent-playground](../README.md) 项目的课程体系，为每个主题补充生产环境中的实际实践方案、行业案例和快速入门资料。

---

## 第一阶段：理解 LLM

### 1. 基础对话（Lesson 01）— 生产级 LLM API 调用

**教学项目要点**：LLM 是无状态函数、消息角色、流式输出

#### 生产实践

- **API Gateway / 统一代理层**：生产环境通常不直接调模型 API，而是通过 API Gateway（如 LiteLLM、Portkey、OneAPI）统一管理多模型路由、负载均衡和 fallback。这一层屏蔽了不同模型提供商的 API 差异，使业务代码只需对接一套统一接口。
- **流式输出 (SSE)**：面向用户的产品几乎 100% 使用流式输出。关键工程问题包括：Server-Sent Events 的断连重试、前端渲染优化（逐字 vs 逐句 vs 逐段）、流式 JSON 解析（工具调用场景）。
- **重试与容错**：指数退避重试（exponential backoff）、多 provider failover（OpenAI 挂了自动切 Azure / Anthropic）、请求级超时控制。
- **System Prompt 管理**：版本化管理 prompt（Prompt Registry），支持 A/B 测试和灰度发布。生产中 system prompt 的修改频率可能比代码更高。
- **速率限制与配额**：Token-level rate limiting、按用户/租户的配额管理，防止单个用户消耗过多资源。

#### 参考资料

| 资料 | 说明 |
|------|------|
| [OpenAI Production Best Practices](https://platform.openai.com/docs/guides/production-best-practices) | 官方生产环境最佳实践 |
| [LiteLLM](https://github.com/BerriAI/litellm) | 统一 LLM API 代理，支持 100+ 模型 |
| [Portkey AI Gateway](https://github.com/Portkey-ai/gateway) | AI Gateway，含缓存、重试、负载均衡 |

---

### 2. 多轮对话与上下文管理（Lesson 02）— 上下文压缩与长期记忆

**教学项目要点**：对话历史管理、上下文窗口限制

#### 生产实践

**上下文压缩（Context Compression）**

| 策略 | 原理 | 适用场景 |
|------|------|----------|
| 滑动窗口 + 摘要 | 保留最近 N 轮原文，更早的对话让 LLM 生成摘要后替换 | 通用对话场景，最常用 |
| 递归摘要 | 对话每达到阈值，让 LLM 把当前摘要 + 新对话合并成更新摘要 | 超长会话（如客服工单） |
| 语义裁剪 | 用 embedding 相似度只保留与当前问题相关的历史轮次 | 话题跳跃频繁的对话 |
| Token 预算控制 | 为 system prompt、工具定义、历史消息、用户输入分别设 token 预算，自动裁剪 | 工具多、prompt 复杂的 Agent |

**长期记忆**

| 方案 | 原理 | 代表项目 |
|------|------|----------|
| 用户画像记忆 | 从对话中提取关键信息（偏好、身份）存入结构化 Profile | [Mem0](https://github.com/mem0ai/mem0) |
| 向量记忆库 | 每轮对话 embedding 后存入向量数据库，查询时检索相关历史 | [Letta/MemGPT](https://github.com/letta-ai/letta) |
| 知识图谱记忆 | 将实体关系存为图，支持复杂关联推理 | Neo4j + LLM 抽取 |

#### 参考资料

| 资料 | 说明 |
|------|------|
| [Mem0](https://github.com/mem0ai/mem0) | 为 AI 应用提供长期记忆层 |
| [Letta (MemGPT)](https://github.com/letta-ai/letta) | 基于虚拟上下文管理的无限记忆 Agent |
| [LangChain Conversation Memory](https://python.langchain.com/docs/modules/memory/) | 多种记忆策略的参考实现 |

---

## 第二阶段：构建 Agent

### 3. 工具调用 / Function Calling（Lesson 03）— 生产级工具集成

**教学项目要点**：Function Calling 机制、并行工具调用

#### 生产实践

- **MCP 协议（Model Context Protocol）**：Anthropic 主导的开放标准，将工具定义与执行标准化为 client-server 协议，实现工具的"即插即用"。已获得 OpenAI、Google、Microsoft 等主要厂商支持，正在成为行业标准。
- **工具注册中心（Tool Registry）**：动态工具发现与注册，根据用户意图动态加载相关工具子集。一次给模型太多工具（>20）会导致选择准确率显著下降。
- **工具描述工程（Tool Description Engineering）**：工具的 `description` 和参数描述质量直接影响模型选择准确率，需要像写 prompt 一样迭代优化。常见做法是在描述中加入使用示例和边界条件说明。
- **幂等性设计**：生产工具必须幂等——执行失败后重试不应产生副作用（如重复下单、重复转账）。通常通过请求 ID + 去重逻辑实现。
- **权限与沙箱**：代码执行类工具需要沙箱隔离（Docker / gVisor / Firecracker / E2B），API 调用需细粒度权限控制（最小权限原则）。

#### 参考资料

| 资料 | 说明 |
|------|------|
| [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) | 工具集成开放标准 |
| [OpenAI Function Calling Guide](https://platform.openai.com/docs/guides/function-calling) | 官方 Function Calling 文档 |
| [Gorilla](https://gorilla.cs.berkeley.edu/) | LLM 工具调用能力基准测试 |
| [E2B](https://e2b.dev/) | 云端代码执行沙箱 |

---

### 4. Agent 循环 / ReAct 模式（Lesson 04）— 生产级 Agent Loop

**教学项目要点**：ReAct 模式、多步推理、自主决策

#### 生产实践

**循环安全（三重保险）**

```
┌─────────────────────────────────────────────────┐
│  Agent Loop                                     │
│  ┌───────────┐                                  │
│  │ 最大步数   │ ← 防止无限循环（通常 10-30 步）   │
│  │ 最大 Token │ ← 防止成本失控                    │
│  │ 最大时间   │ ← 防止长时间挂起（通常 5-10 分钟） │
│  └───────────┘                                  │
│  + 循环检测（Stuck Detection）                    │
│  + Human-in-the-Loop（敏感操作审批）              │
└─────────────────────────────────────────────────┘
```

- **循环检测**：检测 Agent 是否在重复调用相同的工具、相同的参数——如果连续 N 次工具调用的签名相同，强制中断并返回。
- **Human-in-the-Loop**：敏感操作（写入数据库、发送邮件、支付）前暂停等待人工确认，是生产环境最常见的安全模式。
- **错误恢复**：工具执行失败后将错误信息回传 LLM 让它自行修正（self-healing）；设置 checkpoint，失败后从最近的 checkpoint 重试。
- **可观测性**：每一步的 input/output、token 消耗、延迟全部记录到 tracing 系统。这是生产 Agent 的刚需。

#### 参考资料

| 资料 | 说明 |
|------|------|
| [ReAct 原论文](https://arxiv.org/abs/2210.03629) | 推理 + 行动的经典范式 |
| [Langfuse](https://github.com/langfuse/langfuse) | 开源 LLM 可观测性平台 |
| [Braintrust](https://www.braintrust.dev/) | AI 产品评测与观测平台 |
| [Arize Phoenix](https://github.com/Arize-ai/phoenix) | 开源 LLM 追踪与评测 |

---

### 5. 结构化输出（Lesson 05）— 可靠的数据提取与格式控制

**教学项目要点**：Pydantic 集成、JSON Schema、验证与重试

#### 生产实践

- **Structured Outputs（受限解码）**：OpenAI / Gemini 等支持 JSON Schema 级别的输出约束，模型在解码时就保证格式合法（Constrained Decoding），比在 prompt 中写"请输出 JSON"可靠得多。推荐在所有需要结构化输出的场景使用。
- **验证 + 重试循环**：Pydantic 验证失败 → 把验证错误信息连同原始输出反馈给 LLM → 让它修正 → 通常 1-2 次重试即可。Instructor 库封装了这个模式。
- **信息抽取流水线**：从非结构化文本（合同、简历、发票、病历）批量提取结构化数据，是企业 LLM 应用最高频的场景之一。
- **输出分类器**：用结构化输出实现意图分类、情感分析、内容审核等分类任务——让模型输出 `{"category": "...", "confidence": 0.95}` 而非自由文本。

#### 参考资料

| 资料 | 说明 |
|------|------|
| [OpenAI Structured Outputs](https://platform.openai.com/docs/guides/structured-outputs) | 官方结构化输出文档 |
| [Instructor](https://github.com/jxnl/instructor) | 结构化输出 Python 库，支持重试 |
| [Outlines](https://github.com/dottxt-ai/outlines) | 开源受限文本生成（本地模型适用） |

---

## 第三阶段：增强 Agent

### 6. RAG — 检索增强生成（Lesson 06）— 企业知识库

**教学项目要点**：Embedding、余弦相似度、检索 + 生成

#### 生产实践

**文档处理流水线**

```
原始文档 (PDF/Word/HTML/Markdown)
    │
    ▼
[解析] Unstructured / Docling / LlamaParse
    │
    ▼
[分块] 按语义段落分块，重叠窗口（overlap）避免断句
       chunk 大小通常 256-1024 tokens
    │
    ▼
[向量化] 批量 embedding（OpenAI / Cohere / BGE / Jina）
    │
    ▼
[存储] 向量数据库（Pinecone / Milvus / Qdrant / pgvector）
```

**检索优化**

| 技术 | 原理 | 效果 |
|------|------|------|
| 混合检索（Hybrid Search） | 向量检索 + BM25 关键词检索加权融合 | 兼顾语义相似和关键词精确匹配 |
| 重排序（Reranking） | 用 Cross-Encoder 模型对初步结果精排 | 显著提升 Top-K 相关性 |
| 查询改写（Query Rewriting） | 让 LLM 将口语化问题改写为检索友好形式 | 提升召回率 |
| HyDE | 先让 LLM 生成假设性答案，用答案的 embedding 检索 | 适合开放式问题 |

**高级 RAG 模式**

| 模式 | 特点 | 代表项目 |
|------|------|----------|
| Graph RAG | 结合知识图谱，擅长多跳推理和全局性问题 | [Microsoft GraphRAG](https://github.com/microsoft/graphrag) |
| Agentic RAG | Agent 自主决定是否需要检索、检索什么、结果是否足够 | LangGraph RAG Agent |
| Self-RAG | 模型自己判断是否需要检索，并评估检索结果相关性 | [Self-RAG 论文](https://arxiv.org/abs/2310.11511) |
| Corrective RAG | 检索后评估文档质量，不满意则换策略重新检索 | CRAG 论文 |

**常用向量数据库对比**

| 数据库 | 特点 | 适用场景 |
|--------|------|----------|
| Pinecone | 全托管、开箱即用 | 快速上手，不想运维 |
| Milvus / Zilliz | 高性能、可扩展 | 大规模生产环境 |
| Qdrant | Rust 实现、过滤性能强 | 需要复杂过滤的场景 |
| pgvector | PostgreSQL 扩展 | 已有 PG 基础设施 |
| Chroma | 轻量、嵌入式 | 原型开发、小规模应用 |

#### 参考资料

| 资料 | 说明 |
|------|------|
| [RAG 技术全景综述](https://arxiv.org/abs/2312.10997) | 系统性了解 RAG 各种变体 |
| [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/) | 实操入门 |
| [Unstructured](https://github.com/Unstructured-IO/unstructured) | 文档解析库 |
| [Microsoft GraphRAG](https://github.com/microsoft/graphrag) | 知识图谱 + RAG |
| [RAGAS](https://github.com/explodinggradients/ragas) | RAG 评测框架 |

---

### 7. 多 Agent 协作（Lesson 07）— 编排模式与框架

**教学项目要点**：Router、Pipeline、Debate 模式

#### 生产实践

**编排模式**

| 模式 | 原理 | 典型场景 |
|------|------|----------|
| Router（路由） | 调度 Agent 根据意图分发给专家 Agent | 客服：退款 / 物流 / 技术 Agent |
| Pipeline（流水线） | 多 Agent 串行，前者输出作为后者输入 | 调研 → 写作 → 审稿 |
| Supervisor（监督者） | Manager Agent 分配任务、检查质量 | 复杂项目的任务协调 |
| Swarm（群体智能） | Agent 之间通过 handoff 自主转接 | 灵活的多轮多角色对话 |
| Map-Reduce | 并行处理子任务后汇总结果 | 长文档分段处理后合并 |

**状态共享与通信**

- 多 Agent 间通过共享 memory / blackboard / message bus 传递信息
- 需要设计好 Agent 间的"协议"——传递什么数据、什么格式、如何标记完成状态
- 防止"传话失真"：关键信息直接传递原文，不经 LLM 二次转述

**生产框架选型**

| 框架 | 特点 | 适用场景 |
|------|------|----------|
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | 官方出品，handoff 模式 | 快速构建多 Agent 应用 |
| [LangGraph](https://langchain-ai.github.io/langgraph/) | 状态图驱动，精细控制流 | 需要复杂流程控制的场景 |
| [CrewAI](https://github.com/crewAIInc/crewAI) | 角色扮演式，配置简单 | 角色分工明确的任务 |
| [AutoGen](https://github.com/microsoft/autogen) | 对话式多 Agent（微软） | 研究与探索性场景 |
| [Google ADK](https://google.github.io/adk-docs/) | Google 官方 Agent 开发工具 | Google 生态集成 |

#### 参考资料

| 资料 | 说明 |
|------|------|
| [Anthropic: Building Effective Agents](https://docs.anthropic.com/en/docs/build-with-claude/agent-patterns) | **强烈推荐**，阐述"从简单开始"的设计哲学 |
| [OpenAI Agents SDK](https://github.com/openai/openai-agents-python) | 官方多 Agent 框架 |
| [LangGraph 文档](https://langchain-ai.github.io/langgraph/) | 状态图编排文档 |
| [CrewAI](https://github.com/crewAIInc/crewAI) | 角色扮演式多 Agent |

---

## 第四阶段：可靠的 Agent

### 8. Deep Agent — 规划、反思与动态重规划（Lesson 08）

**教学项目要点**：显式 Planning、Step Reflection、Replanning

#### 生产实践

**规划策略**

| 策略 | 原理 | 适用场景 |
|------|------|----------|
| Plan-and-Execute | 先生成完整计划，再逐步执行 | 任务明确、步骤可预知 |
| Iterative Planning | 每完成一步后根据结果动态调整下一步 | 探索性任务、信息不完整 |
| Tree of Thoughts | 分支探索多条推理路径，选最优 | 复杂推理、数学问题 |

**反思与自我修正**

| 方法 | 原理 | 效果 |
|------|------|------|
| Reflexion | Agent 对自己的输出进行批判性审查，发现问题后修正 | 提升任务完成率 |
| Self-consistency | 多次采样，投票选最一致的答案 | 提升准确率（以成本换质量） |
| Generator-Critic | 一个 LLM 生成，另一个 LLM 审查，循环修正 | 高质量内容生成 |

**实际应用案例**

- **代码生成 Agent**（如 Cursor、Devin）：规划修改方案 → 编码实现 → 运行测试 → 根据报错修复 → 不行就重规划
- **研究 Agent**（如 Deep Research）：制定调研计划 → 多源搜索 → 信息整合 → 发现不足 → 补充调研
- **数据分析 Agent**：理解需求 → 规划分析步骤 → 写 SQL/Python → 检查结果 → 生成报告

#### 参考资料

| 资料 | 说明 |
|------|------|
| [Reflexion 论文](https://arxiv.org/abs/2303.11366) | 语言 Agent 的自我反思机制 |
| [Tree of Thoughts 论文](https://arxiv.org/abs/2305.10601) | 分支搜索式推理 |
| [Plan-and-Execute (LangGraph)](https://langchain-ai.github.io/langgraph/tutorials/plan-and-execute/plan-and-execute/) | 实操教程 |

---

### 9. 评测与护栏（Lesson 09）— 上线前的质量保障

**教学项目要点**：LLM-as-Judge、自动化测试套件、Prompt Injection 防护

#### 9a. 评测（Evaluation）

**评测维度**

| 维度 | 含义 | 评测方式 |
|------|------|----------|
| 正确性 | 答案是否事实准确 | LLM Judge / Golden set 对比 |
| 相关性 | 回答是否切题 | LLM Judge / 人工标注 |
| 完整性 | 是否覆盖了所有要求 | Checklist 检查 |
| 安全性 | 是否产生有害内容 | 分类模型 / 规则 |
| 延迟与成本 | 响应时间、token 消耗 | 自动统计 |

**评测方法**

| 方法 | 特点 | 适用场景 |
|------|------|----------|
| LLM-as-Judge | 最灵活，用强模型评弱模型 | 开放式回答、主观质量 |
| 基于规则 | 关键词命中、正则、格式校验 | 确定性验证、快速检查 |
| 人工评测 | Golden set，定期抽样标注 | Ground truth 建设 |
| 对比评测（Pairwise） | A/B 测试，Judge 比较两版本 | Prompt/模型迭代对比 |

**评测基础设施**

- **持续评测（CI/CD 集成）**：每次 prompt 修改自动跑回归测试。像代码测试一样对 Agent 做自动化测试。
- **评测数据集管理**：版本化的 test case 集合，覆盖正常 / 边界 / 对抗样本。建议至少包含 50-100 个高质量测试用例。
- **LLM-as-Judge 的注意事项**：
  - 位置偏差（Position Bias）：Judge 倾向于选择第一个/最后一个答案
  - 自我偏好（Self-preference）：GPT-4 当 Judge 倾向于给 GPT-4 的输出更高分
  - 缓解策略：随机位置、多次评判取平均、使用不同模型交叉评判

#### 9b. 护栏（Guardrails）

**输入护栏**

| 防护项 | 方法 | 代表工具 |
|--------|------|----------|
| Prompt Injection | 专用分类模型检测恶意输入 | [Lakera Guard](https://www.lakera.ai/)、Prompt Guard |
| 内容审核 | 检测有害/违规输入 | [OpenAI Moderation](https://platform.openai.com/docs/guides/moderation)、Azure Content Safety |
| PII 脱敏 | 检测并遮盖个人身份信息 | [Presidio](https://github.com/microsoft/presidio)、正则规则 |
| 话题限制 | 限制 Agent 只处理业务范围内的话题 | 意图分类器 + 白名单 |

**输出护栏**

| 防护项 | 方法 |
|--------|------|
| 内容过滤 | 检测输出中的有害内容、不当言论 |
| 格式验证 | 确保输出符合预期 schema（Pydantic 验证） |
| 事实核查 | 将 LLM 输出与知识库交叉验证，检测幻觉 |
| 品牌安全 | 防止输出涉及竞品名称、敏感话题 |
| 引用溯源 | 要求输出标注信息来源，便于核实 |

**工具调用护栏**

- 白名单/黑名单机制：只允许调用预定义的工具集合
- 参数范围校验：金额上限、路径范围、时间范围等
- 敏感操作审批（Human-in-the-Loop）：涉及数据修改、支付、通信的操作需人工确认
- 速率限制：防止 Agent 在循环中高频调用同一工具产生大量副作用

#### 参考资料

| 资料 | 说明 |
|------|------|
| [Guardrails AI](https://github.com/guardrails-ai/guardrails) | 输入/输出验证框架 |
| [NeMo Guardrails (NVIDIA)](https://github.com/NVIDIA/NeMo-Guardrails) | 对话护栏框架 |
| [Lakera Guard](https://www.lakera.ai/) | Prompt Injection 防护服务 |
| [Braintrust Eval](https://www.braintrust.dev/docs/guides/evals) | 评测平台 |
| [OpenAI Evals](https://github.com/openai/evals) | 开源评测框架 |
| [RAGAS](https://github.com/explodinggradients/ragas) | RAG 专用评测框架 |

---

## 附：教学项目中"有意省略"话题的生产实践

### 提示词工程（Prompt Engineering）

- **版本管理**：用 Git 或专用平台（PromptLayer、Helicone）管理 prompt 版本和变更历史
- **模板引擎**：Jinja2 / Mustache 模板化 prompt，通过变量注入实现复用
- **优化技巧**：Few-shot、Chain-of-Thought、Self-consistency、Prompt Chaining
- 参考：[Prompt Engineering Guide](https://www.promptingguide.ai/)

### 可观测性 / Tracing

- **全链路追踪**：记录每一次 LLM 调用的 prompt、response、token 数、延迟、模型版本
- **常用平台**：Langfuse（开源）、LangSmith、Arize Phoenix、Braintrust
- **告警与监控**：异常延迟、高 token 消耗、错误率飙升自动报警
- 参考：[Langfuse 文档](https://langfuse.com/docs)

### 成本优化

| 策略 | 原理 | 效果 |
|------|------|------|
| 模型路由 | 简单任务用小模型，复杂任务用大模型 | 降低 50-80% 成本 |
| 语义缓存 | 相同/相似请求复用结果 | 减少重复调用 |
| Prompt 压缩 | LLMLingua 等工具压缩 prompt | 减少 token 消耗 |
| Batch API | 非实时场景批量处理 | OpenAI Batch 价格减半 |

- 参考：[OpenAI Batch API](https://platform.openai.com/docs/guides/batch)、[LLMLingua](https://github.com/microsoft/LLMLingua)

### Agent 框架选型

| 适用场景 | 推荐框架 | 理由 |
|---------|---------|------|
| 快速原型 | LangChain / LlamaIndex | 生态丰富、集成多 |
| 复杂编排 | LangGraph | 状态图精细控制 |
| 多 Agent | CrewAI / AutoGen / OpenAI Agents SDK | 各有特色 |
| 生产部署 | 自研 + 轻量框架 | 可控性与灵活性 |

> **建议**：先用原生 API 理解原理（正如本项目所做的），再根据实际需求选择框架。
> 参考：[Anthropic - Building Effective Agents](https://docs.anthropic.com/en/docs/build-with-claude/agent-patterns) — 强烈推荐，阐述了为什么"从简单开始"比框架更重要。

---

## 推荐学习路径

1. **入门**：OpenAI 官方 Cookbook + Anthropic Agent 设计文档
2. **深入**：各主题对应的论文（ReAct、RAG Survey、Reflexion、Tree of Thoughts）
3. **工程化**：Langfuse（可观测性）→ Braintrust / RAGAS（评测）→ Guardrails / NeMo（护栏）
4. **前沿跟踪**：
   - [Awesome LLM Apps](https://github.com/Shubhamsaboo/awesome-llm-apps)
   - [Awesome AI Agents](https://github.com/e2b-dev/awesome-ai-agents)
   - [OpenAI Cookbook](https://cookbook.openai.com/)
