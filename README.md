# Agent Playground — 渐进式 Agent 开发学习项目

从最基础的 LLM API 调用开始，逐步构建功能完整的 AI Agent。

## 环境准备

1. 安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)
2. 复制环境变量文件并填入你的 API 密钥：
   ```bash
   cp .env.example .env
   ```
3. 安装依赖：
   ```bash
   uv sync
   ```

## 课程体系

课程按 **"从零搭积木"** 的逻辑组织，每一课对应 Agent 架构的一个核心组件：

```
Agent = LLM + 记忆 + 工具 + 循环 + 知识 + 编排 + 质量保障
```

### 第一阶段：理解 LLM

| 课程 | 主题 | 核心概念 |
|------|------|----------|
| lesson01 | 基础对话 | LLM 是无状态函数，消息角色，流式输出 |
| lesson02 | 多轮对话 | 对话历史管理，上下文窗口 |

### 第二阶段：构建 Agent

| 课程 | 主题 | 核心概念 |
|------|------|----------|
| lesson03 | 工具调用 | Function Calling，LLM 驱动工具选择 |
| lesson04 | Agent 循环 | ReAct 模式，多步推理，自主决策 |
| lesson05 | 结构化输出 | Pydantic 集成，可靠的数据提取 |

### 第三阶段：增强 Agent

| 课程 | 主题 | 核心概念 |
|------|------|----------|
| lesson06 | RAG | 向量检索，知识增强生成 |
| lesson07 | 多 Agent 协作 | 角色分工，任务委派，工作流编排 |

### 第四阶段：可靠的 Agent

| 课程 | 主题 | 核心概念 |
|------|------|----------|
| lesson08 | Deep Agent | 显式规划，反思评估，动态重规划 |
| lesson09 | 评测与护栏 | LLM-as-Judge，自动化测试，安全防护 |

## 运行示例

每个 lesson 目录下的脚本都可以独立运行：

```bash
uv run python -m agents.lesson01.main
```

## 设计原则

### 最简依赖

项目只依赖两个包：`openai` 和 `python-dotenv`。

- 不引入 LangChain、LlamaIndex 等框架——目的是让学习者理解底层原理，而非学习某个框架的 API
- `pydantic` 作为 `openai` 的传递依赖已可用，无需额外安装
- RAG 使用纯 Python 实现向量存储和余弦相似度，不依赖向量数据库
- 所有外部服务调用（天气、搜索等）使用 mock 数据，无需真实 API

### 每课独立

- 每个 lesson 是一个独立的 `main.py`，可以单独运行
- 课程之间概念上递进，但代码上不强依赖（不会 import 前序课程）
- 共享基础设施通过顶层模块集中管理：`config`（配置）、`tools`（工具）、`runner`（Agent 循环）、`streaming`（流式输出）、`display`（UI）

### 概念优先

- 每课只聚焦一个核心概念，避免一次引入太多新东西
- 代码注释解释"为什么"而非"是什么"，重点放在设计决策而非语法
- 提供多个演示模式（通常包含一个交互模式），方便动手体验

## 架构说明

```
src/agents/
├── config.py              # 共享配置：OpenAI client、模型名称
├── streaming.py           # 流式输出辅助函数
├── tools.py               # 共享工具函数与 Schema 注册表
├── runner.py              # 通用 Agent 循环（tool-calling loop）
├── display.py             # 菜单等终端 UI 辅助
├── lesson01/main.py       # 各课程独立脚本
├── lesson02/main.py
├── ...
└── lesson09/main.py
```

- `config.py` 提供 `get_client()`、`DEFAULT_MODEL`、`DEFAULT_EMBEDDING_MODEL`，所有课程共用
- `tools.py` 集中定义工具函数和 JSON Schema，各课程通过 `select_tools()` 按需选取
- `runner.py` 封装通用 Agent 循环，lesson04 因教学需要保留内联实现
- 模型和 API 地址通过 `.env` 环境变量配置，支持 OpenAI 兼容的第三方服务

## 延伸阅读

- [生产环境实践指南](docs/production-practices.md)：各课程主题在实际公司生产环境中的最佳实践、行业案例和参考资料

## 未覆盖的话题

以下主题在本项目中**有意省略**，它们更偏向工程实践或框架生态，不属于 Agent 核心概念：

| 话题 | 省略原因 |
|------|----------|
| 提示词工程 | 贯穿所有课程的横切面，在每课中自然体现，不单独成课 |
| 长期记忆 | lesson02 的延伸方向，核心原理（向量存储）已在 lesson06 覆盖 |
| 可观测性 / Tracing | 工程运维话题，学习阶段用 print 即可 |
| MCP 协议 | 生态标准，非核心概念 |
| 代码沙箱 | 特定场景的安全实现 |
| 成本优化 | 生产化话题，学习阶段不需要关心 |
| Agent 框架 | 本项目的目的就是不依赖框架，理解底层原理 |
