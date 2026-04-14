"""
第一课：基础对话

学习目标：
  - 理解 LLM 是一个无状态函数：输入消息列表 → 输出一条回复
  - 掌握消息的三种角色：system（设定行为）、user（用户输入）、assistant（模型回复）
  - 体验流式输出（streaming）与非流式输出的区别

运行方式：
  uv run python -m agents.lesson01.main
"""

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.streaming import print_stream


def basic_chat():
    """最基础的单轮对话：发送一条消息，获取完整回复。"""
    client = get_client()

    print("=" * 60)
    print("示例 1：基础单轮对话")
    print("=" * 60)

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "user", "content": "用一句话解释什么是 Agent"}
        ],
    )

    # response.choices 是一个列表，通常只有一个元素
    # choice.message.content 是模型生成的文本
    reply = response.choices[0].message.content
    print(f"\n模型回复：{reply}")

    # 查看 token 用量
    print(f"\nToken 用量：{response.usage}")


def system_prompt_demo():
    """演示 system prompt 如何影响模型行为。

    同样的用户问题，不同的 system prompt 会得到完全不同的回答风格。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 2：System Prompt 的作用")
    print("=" * 60)

    user_question = "什么是递归？"

    personas = [
        ("你是一位幼儿园老师，用最简单的语言和比喻解释概念，回答控制在两三句话。", "幼儿园老师"),
        ("你是一位资深软件工程师，用精确的技术语言解释概念，回答控制在两三句话。", "软件工程师"),
    ]

    for system_prompt, persona_name in personas:
        print(f"\n--- 角色：{persona_name} ---")
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_question},
            ],
        )
        print(response.choices[0].message.content)


def streaming_demo():
    """演示流式输出：像打字机一样逐字显示回复。

    非流式调用会等待模型生成完所有内容后才返回（可能等待数秒）。
    流式调用则通过 stream=True 让模型一边生成一边返回，用户体验更好。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 3：流式输出（Streaming）")
    print("=" * 60)

    stream = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {"role": "user", "content": "用三句话介绍 Python 语言的特点"},
        ],
        stream=True,
    )

    print_stream(stream, prefix="\n模型回复：")


if __name__ == "__main__":
    run_menu([
        ("基础单轮对话", basic_chat),
        ("System Prompt 演示", system_prompt_demo),
        ("流式输出演示", streaming_demo),
    ])
