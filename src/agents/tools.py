"""
共享工具函数与 Schema 注册表。

各 lesson 中反复出现的工具函数（calculate、get_weather 等）和对应的
JSON Schema 定义集中在此模块，通过 select_tools() 按名选取子集。

使用方式：
    from agents.tools import select_tools

    TOOLS, TOOL_FUNCTIONS = select_tools("calculate", "get_weather")
"""

import os
from datetime import datetime, timezone

# ============================================================
# 工具函数
# ============================================================


def get_current_time(**_kwargs) -> str:
    """获取当前 UTC 时间。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def calculate(expression: str) -> str:
    """计算数学表达式（仅允许数字和基本运算符）。"""
    allowed_chars = set("0123456789+-*/(). ")
    if not all(c in allowed_chars for c in expression):
        return "错误：表达式包含不允许的字符"
    try:
        result = eval(expression)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"计算错误：{e}"


def get_weather(city: str) -> str:
    """获取城市天气（模拟数据）。"""
    mock_weather = {
        "北京": "晴，气温 22°C，湿度 45%",
        "上海": "多云，气温 25°C，湿度 70%",
        "深圳": "小雨，气温 28°C，湿度 85%",
        "东京": "晴，气温 20°C，湿度 50%",
    }
    return mock_weather.get(city, f"{city}：暂无天气数据（这是模拟接口）")


def read_file(filepath: str) -> str:
    """读取文件内容。"""
    try:
        with open(filepath) as f:
            return f.read()
    except FileNotFoundError:
        return f"错误：文件 '{filepath}' 不存在"
    except Exception as e:
        return f"读取文件错误：{e}"


def write_file(filepath: str, content: str) -> str:
    """写入文件内容。"""
    try:
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        with open(filepath, "w") as f:
            f.write(content)
        return f"成功写入文件 '{filepath}'（{len(content)} 字符）"
    except Exception as e:
        return f"写入文件错误：{e}"


def list_files(directory: str = ".") -> str:
    """列出目录下的文件。"""
    try:
        entries = os.listdir(directory)
        return "\n".join(entries) if entries else f"目录 '{directory}' 为空"
    except Exception as e:
        return f"列出目录错误：{e}"


def web_search(query: str) -> str:
    """模拟网络搜索（实际项目中接入真实搜索 API）。"""
    mock_results = {
        "python 异步": (
            "Python asyncio 模块提供异步编程支持。核心概念：事件循环（Event Loop）"
            "负责调度协程；协程（Coroutine）用 async def 定义；await 暂停当前协程等待"
            "结果；Task 将协程包装为可调度单元。asyncio.gather() 可并发运行多个协程。"
            "适合 I/O 密集型场景，如网络请求、数据库查询。"
        ),
        "asyncio 最佳实践": (
            "1) 避免在协程中调用阻塞函数（如 time.sleep），改用 asyncio.sleep；"
            "2) 用 asyncio.gather 并发执行独立任务；3) 用 Semaphore 控制并发上限；"
            "4) 异步上下文管理器用 async with；5) 生产环境用 uvloop 替代默认事件循环"
            "可提升 2-4 倍性能。"
        ),
        "异步 vs 多线程": (
            "asyncio（异步）：单线程协作式并发，切换开销极小，适合高并发 I/O。"
            "threading（多线程）：受 GIL 限制，同一时刻只有一个线程执行 Python 字节码。"
            "multiprocessing（多进程）：绕过 GIL，每个进程独立内存，适合 CPU 密集型。"
            "选择建议：网络爬虫/API 服务用 asyncio，数据处理/科学计算用 multiprocessing。"
        ),
        "rust 所有权": (
            "Rust 的所有权系统是其内存安全的核心机制。三条规则：1) 每个值有且仅有一个所有者；"
            "2) 值在所有者离开作用域时被释放；3) 赋值或传参会转移所有权（move）。"
            "借用（Borrowing）允许不转移所有权地访问值：&T 为不可变借用，&mut T 为可变借用。"
            "生命周期（Lifetime）标注确保引用不会悬垂。这套机制在编译期消除了数据竞争和悬垂指针。"
        ),
        "rust 错误处理": (
            "Rust 用 Result<T, E> 和 Option<T> 处理错误，不使用异常。"
            "Result::Ok(T) 表示成功，Result::Err(E) 表示失败。? 运算符可简化错误传播。"
            "自定义错误类型通常实现 std::error::Error trait。thiserror 库简化错误类型定义，"
            "anyhow 库适合应用层的错误处理。panic! 用于不可恢复的错误，会展开调用栈。"
        ),
    }
    for key, value in mock_results.items():
        if any(keyword in query.lower() for keyword in key.split()):
            return value
    return f"搜索 '{query}' 的结果：未找到精确匹配的内容，建议换用更具体的关键词。"


# ============================================================
# 工具 JSON Schema 定义
# ============================================================

_TOOL_SCHEMAS: dict[str, dict] = {
    "get_current_time": {
        "type": "function",
        "function": {
            "name": "get_current_time",
            "description": "获取当前 UTC 时间",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    "calculate": {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "计算数学表达式，支持加减乘除和括号",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "数学表达式，如 '(1 + 2) * 3'",
                    },
                },
                "required": ["expression"],
            },
        },
    },
    "get_weather": {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，如 '北京'、'上海'",
                    },
                },
                "required": ["city"],
            },
        },
    },
    "read_file": {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "读取指定文件的内容",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "文件路径"},
                },
                "required": ["filepath"],
            },
        },
    },
    "write_file": {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "将内容写入指定文件",
            "parameters": {
                "type": "object",
                "properties": {
                    "filepath": {"type": "string", "description": "文件路径"},
                    "content": {"type": "string", "description": "要写入的内容"},
                },
                "required": ["filepath", "content"],
            },
        },
    },
    "list_files": {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "列出指定目录下的文件和子目录",
            "parameters": {
                "type": "object",
                "properties": {
                    "directory": {
                        "type": "string",
                        "description": "目录路径，默认为当前目录",
                        "default": ".",
                    },
                },
            },
        },
    },
    "web_search": {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "搜索互联网获取信息",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                },
                "required": ["query"],
            },
        },
    },
}

_TOOL_FUNCTIONS: dict[str, callable] = {
    "get_current_time": get_current_time,
    "calculate": calculate,
    "get_weather": get_weather,
    "read_file": read_file,
    "write_file": write_file,
    "list_files": list_files,
    "web_search": web_search,
}


# ============================================================
# 工具选择 API
# ============================================================


def select_tools(
    *names: str,
) -> tuple[list[dict], dict[str, callable]]:
    """按名称选取一组工具，返回 (schemas_list, functions_dict)。

    用法：
        TOOLS, TOOL_FUNCTIONS = select_tools("calculate", "get_weather")
    """
    unknown = set(names) - _TOOL_FUNCTIONS.keys()
    if unknown:
        raise ValueError(f"未知工具：{unknown}，可选：{list(_TOOL_FUNCTIONS)}")

    schemas = [_TOOL_SCHEMAS[name] for name in names]
    functions = {name: _TOOL_FUNCTIONS[name] for name in names}
    return schemas, functions
