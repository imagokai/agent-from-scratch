"""
第四课：Agent 循环（ReAct 模式）

学习目标：
  - 理解 Agent Loop：LLM 在循环中持续推理，自主决定下一步行动，直到任务完成
  - 实现 ReAct（Reasoning + Acting）模式
  - 掌握 Agent 的安全机制：最大步数限制、错误恢复

对比 lesson03：
  lesson03 中我们手动处理了"一次"工具调用。但真实的 Agent 需要能够：
  1. 连续调用多个工具（比如先搜索信息，再基于结果计算，再格式化输出）
  2. 根据工具返回结果动态决定下一步
  3. 自主判断任务是否完成

运行方式：
  uv run python -m agents.lesson04.main
"""

import json

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.tools import select_tools

# ============================================================
# 工具配置：从共享模块选取，比 lesson03 更丰富（支持文件读写）
# ============================================================

TOOLS, TOOL_FUNCTIONS = select_tools(
    "get_current_time", "calculate", "read_file", "write_file", "list_files",
)


# ============================================================
# 核心：Agent Loop
# ============================================================


def run_agent(user_task: str, max_steps: int = 10, verbose: bool = True) -> str:
    """运行 Agent 循环。

    这是 Agent 的核心模式——一个 while 循环：
      1. 把当前对话历史发给 LLM
      2. 如果 LLM 返回 tool_calls → 执行工具 → 把结果加入历史 → 回到步骤 1
      3. 如果 LLM 返回文本回复（finish_reason="stop"）→ 任务完成，退出循环

    Args:
        user_task: 用户的任务描述
        max_steps: 最大工具调用步数，防止无限循环
        verbose: 是否打印每一步的详细信息
    """
    client = get_client()

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个能使用工具完成任务的 AI 助手。\n"
                "请一步一步思考，合理使用工具来完成用户的任务。\n"
                "完成任务后，给出清晰的总结。"
            ),
        },
        {"role": "user", "content": user_task},
    ]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"任务: {user_task}")
        print(f"最大步数: {max_steps}")
        print(f"{'=' * 60}")

    step = 0
    while step < max_steps:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
        )

        choice = response.choices[0]

        if choice.finish_reason == "stop":
            final_reply = choice.message.content
            if verbose:
                print(f"\n[完成] Agent 最终回复：\n{final_reply}")
            return final_reply

        elif choice.finish_reason == "tool_calls":
            messages.append(choice.message.model_dump(exclude_none=True))

            for tool_call in choice.message.tool_calls:
                step += 1
                fn_name = tool_call.function.name
                fn_args = json.loads(tool_call.function.arguments)

                if verbose:
                    print(f"\n[步骤 {step}] 调用工具: {fn_name}({json.dumps(fn_args, ensure_ascii=False)})")

                fn = TOOL_FUNCTIONS.get(fn_name)
                if fn is None:
                    result = f"错误：未知工具 '{fn_name}'"
                else:
                    try:
                        result = fn(**fn_args)
                    except Exception as e:
                        result = f"工具执行错误：{type(e).__name__}: {e}"

                if verbose:
                    preview = result[:200] + "..." if len(result) > 200 else result
                    print(f"        结果: {preview}")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        elif choice.finish_reason == "length":
            if verbose:
                print("\n[警告] 输出被截断（达到 max_tokens 限制）")
            return "回复被截断，请简化任务或分步执行。"

        else:
            if verbose:
                print(f"\n[警告] 未预期的 finish_reason: {choice.finish_reason}")
            return f"生成异常终止（{choice.finish_reason}）"

    # 超过最大步数
    if verbose:
        print(f"\n[警告] 达到最大步数 {max_steps}，强制停止")
    return "Agent 因达到最大步数限制而停止。"


# ============================================================
# 演示
# ============================================================


def demo_multi_step_task():
    """演示需要多步推理的任务。"""
    print("\n" + "=" * 60)
    print("演示 1：多步推理任务")
    print("=" * 60)
    run_agent(
        "请帮我完成以下任务：\n"
        "1. 获取当前时间\n"
        "2. 计算 (15 + 27) * 3 - 18 / 2 的结果\n"
        "3. 把以上信息写入 /tmp/agent_report.txt 文件中\n"
        "4. 读取这个文件确认内容正确",
        verbose=True,
    )


def demo_error_recovery():
    """演示工具执行出错时 Agent 的恢复能力。"""
    print("\n" + "=" * 60)
    print("演示 2：错误恢复")
    print("=" * 60)
    run_agent(
        "请读取文件 /tmp/nonexistent_file_12345.txt 的内容，如果文件不存在就创建它，内容为 'Hello, Agent!'，然后读取确认。",
        verbose=True,
    )


def interactive_agent():
    """交互式 Agent：用户持续下达任务。"""
    print("\n" + "=" * 60)
    print("交互式 Agent（输入任务，Agent 会自主使用工具完成）")
    print("输入 'quit' 退出")
    print("=" * 60)

    while True:
        task = input("\n请输入任务: ").strip()
        if not task:
            continue
        if task.lower() == "quit":
            print("再见！")
            break
        run_agent(task, verbose=True)


if __name__ == "__main__":
    run_menu([
        ("多步推理任务演示", demo_multi_step_task),
        ("错误恢复演示", demo_error_recovery),
        ("交互式 Agent", interactive_agent),
    ])
