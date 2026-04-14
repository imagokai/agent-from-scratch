"""
第三课：工具调用（Function Calling）

学习目标：
  - 理解 Function Calling 是 Agent 的核心能力：LLM 不直接执行操作，
    而是"告诉你它想调用什么函数、传什么参数"，由你的代码执行后把结果返回给它
  - 掌握工具定义（JSON Schema）、工具执行、结果回传的完整流程
  - 理解 parallel tool calls（LLM 同时请求调用多个工具）

运行方式：
  uv run python -m agents.lesson03.main
"""

import json

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.tools import select_tools

# ============================================================
# 工具配置：从共享模块按需选取
# ============================================================

TOOLS, TOOL_FUNCTIONS = select_tools("get_current_time", "calculate", "get_weather")


# ============================================================
# 演示
# ============================================================


def single_tool_call_demo():
    """演示单次工具调用的完整流程。

    流程：
      1. 用户发消息 + 工具定义 → 发给 LLM
      2. LLM 判断需要调用工具 → 返回 tool_calls（不是文本回复！）
      3. 我们执行对应的函数 → 拿到结果
      4. 将工具结果作为 tool message 发回 LLM
      5. LLM 基于工具结果生成最终的文本回复
    """
    client = get_client()

    print("=" * 60)
    print("示例 1：单次工具调用流程")
    print("=" * 60)

    messages = [
        {"role": "user", "content": "现在几点了？"},
    ]

    # 第一次请求：LLM 决定要调用什么工具
    print("\n[1] 发送用户消息给 LLM（附带工具定义）...")
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        tools=TOOLS,
    )

    assistant_message = response.choices[0].message
    print(f"[2] LLM 返回 finish_reason: {response.choices[0].finish_reason}")

    if assistant_message.tool_calls:
        tool_call = assistant_message.tool_calls[0]
        fn_name = tool_call.function.name
        fn_args = json.loads(tool_call.function.arguments)
        print(f"    LLM 想调用: {fn_name}({fn_args})")

        # 执行工具函数
        fn = TOOL_FUNCTIONS[fn_name]
        result = fn(**fn_args)
        print(f"[3] 工具执行结果: {result}")

        # 将 assistant 的 tool_calls 消息和 tool 结果都加入历史
        messages.append(assistant_message.model_dump())
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })

        # 第二次请求：LLM 基于工具结果生成最终回复
        print("[4] 将工具结果发回 LLM...")
        final_response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
        )
        print(f"[5] 最终回复: {final_response.choices[0].message.content}")
    else:
        print(f"    LLM 直接回复（未调用工具）: {assistant_message.content}")


def parallel_tool_calls_demo():
    """演示 LLM 同时请求调用多个工具（parallel tool calls）。

    当用户问题涉及多个工具时，LLM 可能一次返回多个 tool_calls，
    而不是一个一个地调用。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 2：并行工具调用")
    print("=" * 60)

    messages = [
        {"role": "user", "content": "北京和上海今天天气怎么样？顺便帮我算一下 123 * 456"},
    ]

    print("\n[1] 发送涉及多个工具的问题...")
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        tools=TOOLS,
    )

    assistant_message = response.choices[0].message

    if assistant_message.tool_calls:
        print(f"[2] LLM 请求调用 {len(assistant_message.tool_calls)} 个工具：")
        messages.append(assistant_message.model_dump())

        for tool_call in assistant_message.tool_calls:
            fn_name = tool_call.function.name
            fn_args = json.loads(tool_call.function.arguments)
            print(f"    - {fn_name}({fn_args})")

            fn = TOOL_FUNCTIONS[fn_name]
            result = fn(**fn_args)
            print(f"      结果: {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result,
            })

        print("[3] 将所有工具结果发回 LLM...")
        final_response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
        )
        print(f"[4] 最终回复:\n{final_response.choices[0].message.content}")


def tool_choice_demo():
    """演示 tool_choice 参数控制工具调用行为。

    - "auto"（默认）：LLM 自己决定是否调用工具
    - "required"：强制 LLM 必须调用至少一个工具
    - "none"：禁止 LLM 调用工具，只能直接回复文本
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 3：tool_choice 参数对比")
    print("=" * 60)

    question = "你好，今天天气怎么样？"

    for choice in ["auto", "none"]:
        print(f"\n--- tool_choice='{choice}' ---")
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[{"role": "user", "content": question}],
            tools=TOOLS,
            tool_choice=choice,
        )
        msg = response.choices[0].message
        if msg.tool_calls:
            calls = [tc.function.name for tc in msg.tool_calls]
            print(f"  LLM 要求调用工具: {calls}")
        else:
            print(f"  LLM 直接回复: {msg.content}")


if __name__ == "__main__":
    run_menu([
        ("单次工具调用流程", single_tool_call_demo),
        ("并行工具调用", parallel_tool_calls_demo),
        ("tool_choice 参数对比", tool_choice_demo),
    ])
