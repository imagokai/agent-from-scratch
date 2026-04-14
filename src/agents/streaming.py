"""
流式输出相关的通用辅助函数。

使用方式：
    from agents.streaming import print_stream
"""

from typing import Any


def safe_delta_content(chunk: Any) -> str | None:
    """从流式 chunk 中安全提取文本内容。

    一些模型在流式末尾会返回 choices 为空的 chunk（常用于携带 usage 等元信息）。
    该函数统一处理这类边界情况，避免直接访问 choices[0] 导致 IndexError。
    """
    if not getattr(chunk, "choices", None):
        return None

    delta = getattr(chunk.choices[0], "delta", None)
    if delta is None:
        return None

    return getattr(delta, "content", None)


def print_stream(stream: Any, prefix: str = "") -> str:
    """打印流式响应并返回完整文本。

    逐块从流式响应中提取内容，实时打印到终端（打字机效果），
    同时收集完整文本并返回。

    Args:
        stream: OpenAI 流式响应迭代器
        prefix: 打印前缀（如 "助手: "），会在第一个 chunk 前输出
    """
    if prefix:
        print(prefix, end="", flush=True)

    full_text = ""
    for chunk in stream:
        content = safe_delta_content(chunk)
        if content:
            full_text += content
            print(content, end="", flush=True)

    print()  # 换行
    return full_text
