"""
通用 Agent 循环。

封装 LLM 驱动的 tool-calling loop，供各 lesson 复用。
lesson04 因教学需要保留内联实现，其余课程推荐直接导入。

使用方式：
    from agents.runner import run_agent_loop
"""

import json
from collections.abc import Callable

from agents.config import DEFAULT_MODEL


def execute_tool_call(
    tool_call,
    tool_functions: dict[str, Callable],
) -> str:
    """安全执行单个工具调用，统一解析参数与错误处理。"""
    fn_name = tool_call.function.name
    fn_args = json.loads(tool_call.function.arguments)

    fn = tool_functions.get(fn_name)
    if fn is None:
        return f"错误：未知工具 '{fn_name}'"
    try:
        return fn(**fn_args)
    except Exception as e:
        return f"工具执行错误：{type(e).__name__}: {e}"


def run_agent_loop(
    client,
    system_prompt: str,
    user_message: str,
    tools: list[dict] | None = None,
    tool_functions: dict[str, Callable] | None = None,
    max_steps: int = 5,
) -> str:
    """运行通用 Agent 循环，返回最终文本回复。

    流程：
      1. 将 system_prompt + user_message 发给 LLM
      2. 若 LLM 返回 tool_calls → 逐个执行 → 结果回传 → 回到 1
      3. 若 LLM 返回文本（finish_reason="stop"）→ 返回内容
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    step = 0
    while step < max_steps:
        kwargs = {"model": DEFAULT_MODEL, "messages": messages}
        if tools:
            kwargs["tools"] = tools

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            return choice.message.content

        if choice.finish_reason == "tool_calls" and tool_functions:
            messages.append(choice.message.model_dump(exclude_none=True))
            for tool_call in choice.message.tool_calls:
                step += 1
                result = execute_tool_call(tool_call, tool_functions)
                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })
        else:
            return choice.message.content or ""

    return "Agent 达到最大步数限制。"
