"""
第五课：结构化输出

学习目标：
  - 理解为什么需要结构化输出：自由文本不可靠，程序需要可解析的数据
  - 使用 Pydantic 定义输出 schema，让 LLM 返回符合结构的 JSON
  - 掌握 OpenAI 的 Structured Outputs 功能（beta API）
  - 实现带验证和重试的可靠输出

Pydantic 简介（类比 Java）：
  Pydantic 是 Python 中的数据验证库，类似于 Java 中定义一个带注解的 POJO/DTO：
    - Pydantic BaseModel ≈ Java Record/POJO + @Valid
    - Field(description=...) ≈ @Schema(description=...)
    - 类型注解 ≈ Java 泛型
  区别在于 Pydantic 在运行时做验证，而 Java 的类型检查在编译时。

运行方式：
  uv run python -m agents.lesson05.main
"""

import json

from pydantic import BaseModel, Field

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu

# ============================================================
# 第一步：用 Pydantic 定义输出结构
# ============================================================


class MovieReview(BaseModel):
    """电影评论的结构化数据。"""

    title: str = Field(description="电影名称")
    rating: float = Field(description="评分，1-10 分", ge=1, le=10)
    genre: list[str] = Field(description="电影类型标签")
    summary: str = Field(description="一句话评价")
    recommend: bool = Field(description="是否推荐")


class ContactInfo(BaseModel):
    """从文本中提取的联系人信息。"""

    name: str = Field(description="姓名")
    email: str | None = Field(default=None, description="邮箱地址")
    phone: str | None = Field(default=None, description="电话号码")
    company: str | None = Field(default=None, description="公司名称")
    role: str | None = Field(default=None, description="职位")


class TaskBreakdown(BaseModel):
    """任务分解结构。"""

    class SubTask(BaseModel):
        step: int = Field(description="步骤编号")
        description: str = Field(description="任务描述")
        estimated_minutes: int = Field(description="预计耗时（分钟）")
        difficulty: str = Field(description="难度：easy/medium/hard")

    goal: str = Field(description="总体目标")
    tasks: list[SubTask] = Field(description="分解后的子任务列表")
    total_estimated_minutes: int = Field(description="总预计耗时（分钟）")


# ============================================================
# 演示
# ============================================================


def json_mode_demo():
    """使用 response_format=json_object 获取 JSON 输出。

    这是最基础的方式：告诉 LLM 返回 JSON，但不保证结构。
    需要在 prompt 中明确说明期望的 JSON 格式。
    """
    client = get_client()

    print("=" * 60)
    print("示例 1：JSON Mode（基础）")
    print("=" * 60)

    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是一个数据提取助手，始终返回 JSON 格式。",
            },
            {
                "role": "user",
                "content": (
                    "请分析这部电影并返回 JSON：\n"
                    "《肖申克的救赎》是一部 1994 年的经典电影，讲述了银行家安迪被冤入狱后的故事。"
                    "影片深刻探讨了希望与自由的主题，被广泛认为是史上最伟大的电影之一。\n"
                    "返回格式：{title, rating(1-10), genre(数组), summary, recommend(bool)}"
                ),
            },
        ],
        response_format={"type": "json_object"},
    )

    result = json.loads(response.choices[0].message.content)
    print(f"\n原始 JSON 响应：")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n注意：JSON Mode 不保证返回的字段与你期望的完全一致")


def structured_output_demo():
    """使用 Pydantic + Structured Outputs 获取严格结构化输出。

    OpenAI 的 Structured Outputs（通过 beta API）直接接受 Pydantic model，
    保证返回结果 100% 符合定义的 schema。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 2：Structured Outputs + Pydantic（推荐）")
    print("=" * 60)

    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是一个电影分析助手。",
            },
            {
                "role": "user",
                "content": (
                    "请分析这部电影：\n"
                    "《星际穿越》是克里斯托弗·诺兰执导的科幻巨作，讲述了一组宇航员穿越虫洞寻找人类新家园的故事。"
                    "影片的视觉效果和科学设定令人叹为观止，汉斯·季默的配乐也成为经典。"
                ),
            },
        ],
        response_format=MovieReview,
    )

    # .parsed 直接返回 Pydantic 对象，带完整类型提示
    review: MovieReview = response.choices[0].message.parsed
    print(f"\n电影：{review.title}")
    print(f"评分：{review.rating}/10")
    print(f"类型：{', '.join(review.genre)}")
    print(f"评价：{review.summary}")
    print(f"推荐：{'是' if review.recommend else '否'}")
    print(f"\nPydantic 对象类型：{type(review).__name__}")


def info_extraction_demo():
    """实战：从非结构化文本中提取联系人信息。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 3：信息提取 — 从文本中提取联系人")
    print("=" * 60)

    texts = [
        "嗨，我是张伟，在腾讯做后端开发，邮箱是zhangwei@tencent.com，手机 13800138000。",
        "李经理下午来电话了，说项目进度要加快。她是阿里云的产品总监，电话没留，邮箱是 li.manager@alicloud.com。",
        "收到一封来自 hello@startup.io 的邮件，发件人是王小明，CTO。",
    ]

    for i, text in enumerate(texts, 1):
        print(f"\n--- 文本 {i} ---")
        print(f"原文：{text}")

        response = client.beta.chat.completions.parse(
            model=DEFAULT_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": "从文本中提取联系人信息。如果某项信息未提及，保留为 null。",
                },
                {"role": "user", "content": text},
            ],
            response_format=ContactInfo,
        )

        contact: ContactInfo = response.choices[0].message.parsed
        print(f"提取结果：")
        print(f"  姓名：{contact.name}")
        print(f"  邮箱：{contact.email or '未知'}")
        print(f"  电话：{contact.phone or '未知'}")
        print(f"  公司：{contact.company or '未知'}")
        print(f"  职位：{contact.role or '未知'}")


def nested_structure_demo():
    """演示嵌套结构：任务分解。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 4：嵌套结构 — 任务分解")
    print("=" * 60)

    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是一个项目管理助手，擅长将复杂任务分解为可执行的子任务。",
            },
            {
                "role": "user",
                "content": "帮我分解这个任务：开发一个用户登录功能，包括前端页面和后端 API",
            },
        ],
        response_format=TaskBreakdown,
    )

    breakdown: TaskBreakdown = response.choices[0].message.parsed
    print(f"\n目标：{breakdown.goal}")
    print(f"预计总耗时：{breakdown.total_estimated_minutes} 分钟")
    print(f"\n子任务：")
    for task in breakdown.tasks:
        print(f"  {task.step}. [{task.difficulty}] {task.description} (~{task.estimated_minutes}min)")


if __name__ == "__main__":
    run_menu([
        ("JSON Mode（基础）", json_mode_demo),
        ("Structured Outputs + Pydantic", structured_output_demo),
        ("信息提取 — 联系人", info_extraction_demo),
        ("嵌套结构 — 任务分解", nested_structure_demo),
    ])
