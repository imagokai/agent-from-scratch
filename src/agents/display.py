"""
菜单等终端 UI 辅助函数。

使用方式：
    from agents.display import run_menu

    if __name__ == "__main__":
        run_menu([
            ("基础对话演示", basic_chat),
            ("流式输出演示", streaming_demo),
        ])
"""

from collections.abc import Callable


def run_menu(options: list[tuple[str, Callable]]) -> None:
    """显示编号菜单，运行用户选择的函数。

    输入无效时默认运行最后一个选项（通常是交互模式）。
    """
    print("选择模式：")
    for i, (label, _) in enumerate(options, 1):
        print(f"  {i}. {label}")

    choice = input(f"请输入 1-{len(options)}: ").strip()

    try:
        idx = int(choice) - 1
    except ValueError:
        idx = len(options) - 1

    idx = max(0, min(idx, len(options) - 1))
    options[idx][1]()
