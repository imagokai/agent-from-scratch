"""
第二课：多轮对话与上下文管理

学习目标：
  - 理解 LLM 本身没有记忆——每次请求都是独立的
  - "记忆"的实现方式：把完整的对话历史作为 messages 列表传入
  - 当对话过长超出 context window 时的处理策略

运行方式：
  uv run python -m agents.lesson02.main
"""

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.streaming import print_stream

SYSTEM_PROMPT = "你是一个友好的 AI 助手。回答简洁明了。"


def chat_loop():
    """交互式多轮对话。

    关键机制：维护一个 messages 列表，每次都把完整历史发给 LLM。
    LLM 本身不记得任何事情——是我们在代码里"替它记住"。
    """
    client = get_client()

    # 对话历史列表，system 消息设定助手的角色
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    print("=" * 60)
    print("多轮对话聊天机器人")
    print("输入消息开始对话，输入 'quit' 退出，输入 'history' 查看对话历史")
    print("=" * 60)

    while True:
        user_input = input("\n你: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            print("再见！")
            break
        if user_input.lower() == "history":
            print_history(messages)
            continue

        messages.append({"role": "user", "content": user_input})

        stream = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            stream=True,
        )

        assistant_reply = print_stream(stream, prefix="助手: ")

        # 把助手回复也加入历史，这样下次请求 LLM 就能"看到"它之前说了什么
        messages.append({"role": "assistant", "content": assistant_reply})

        msg_count = len(messages) - 1  # 不算 system 消息
        print(f"  [对话轮次: {msg_count // 2} | 历史消息数: {msg_count}]")


def print_history(messages: list[dict]):
    """打印完整对话历史，帮助理解 messages 列表的结构。"""
    print("\n--- 对话历史（即每次发给 LLM 的 messages 列表）---")
    for i, msg in enumerate(messages):
        role = msg["role"]
        content = msg["content"]
        preview = content[:80] + "..." if len(content) > 80 else content
        print(f"  [{i}] {role}: {preview}")
    print("--- 结束 ---")


def context_window_demo():
    """演示上下文窗口管理：使用滑动窗口策略截断过长的历史。

    真实场景中，对话历史可能超出模型的 context window（如 GPT-4o-mini 为 128K tokens）。
    最简单的策略是只保留最近 N 轮对话。
    """
    client = get_client()
    max_history_rounds = 3  # 只保留最近 3 轮对话

    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
    ]

    print("\n" + "=" * 60)
    print(f"上下文窗口管理演示（只保留最近 {max_history_rounds} 轮对话）")
    print("输入 'quit' 退出")
    print("=" * 60)

    while True:
        user_input = input("\n你: ").strip()

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break

        messages.append({"role": "user", "content": user_input})

        # 滑动窗口：system + 最近 N 轮（每轮 = 1条 user + 1条 assistant = 2条消息）
        system_msg = messages[0]
        history = messages[1:]
        max_messages = max_history_rounds * 2
        if len(history) > max_messages:
            trimmed = len(history) - max_messages
            history = history[-max_messages:]
            print(f"  [已截断 {trimmed} 条早期消息]")

        # 构造实际发送的消息列表
        messages_to_send = [system_msg] + history

        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages_to_send,
        )

        assistant_reply = response.choices[0].message.content
        print(f"助手: {assistant_reply}")

        messages.append({"role": "assistant", "content": assistant_reply})


if __name__ == "__main__":
    run_menu([
        ("基础多轮对话", chat_loop),
        ("上下文窗口管理演示", context_window_demo),
    ])
