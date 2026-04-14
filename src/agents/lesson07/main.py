"""
第七课：多 Agent 协作

学习目标：
  - 理解多 Agent 系统的设计思想：将复杂任务分解给不同角色的专家
  - 实现路由模式（Router）：协调者根据任务类型智能分发给专家 Agent
  - 实现流水线模式（Pipeline）：多个 Agent 串联，逐步完善输出
  - 实现辩论模式（Debate）：多个 Agent 从不同角度讨论后得出结论

对比 lesson04：
  lesson04 是单个 Agent 使用多种工具。本课是多个 Agent 各司其职，
  通过协作完成单个 Agent 难以高质量完成的复杂任务。
  核心思想：与其让一个"全能选手"做所有事，不如让多个"专家"各展所长。

运行方式：
  uv run python -m agents.lesson07.main
"""

from pydantic import BaseModel, Field

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.runner import run_agent_loop

# ============================================================
# 基础：单个 Agent 的运行函数
# 直接复用 agents.runner.run_agent_loop，不再重复实现
# ============================================================

# ============================================================
# 模式一：路由器（Router）模式
# 协调者分析任务 → 分发给最合适的专家 Agent
# ============================================================

SPECIALISTS = {
    "code_expert": {
        "name": "代码专家",
        "system_prompt": (
            "你是一个资深编程专家。你的任务是：\n"
            "- 编写高质量的代码\n"
            "- 解释代码概念和最佳实践\n"
            "- 进行代码审查和优化建议\n"
            "回答要包含代码示例，风格专业严谨。"
        ),
    },
    "writer": {
        "name": "写作专家",
        "system_prompt": (
            "你是一个专业文案写作专家。你的任务是：\n"
            "- 撰写各类文案（营销文案、技术文档、邮件等）\n"
            "- 润色和改进已有文本\n"
            "- 调整文风和语气\n"
            "风格生动有感染力，注重读者体验。"
        ),
    },
    "analyst": {
        "name": "数据分析专家",
        "system_prompt": (
            "你是一个数据分析专家。你的任务是：\n"
            "- 分析数据和业务指标\n"
            "- 提供数据驱动的洞察和建议\n"
            "- 设计数据分析方案\n"
            "回答要有数据思维，结构清晰，突出关键结论。"
        ),
    },
}


class RouterDecision(BaseModel):
    """路由器的决策结果。"""

    specialist: str = Field(
        description="选择的专家：code_expert / writer / analyst"
    )
    reason: str = Field(description="选择该专家的原因")
    refined_task: str = Field(description="为专家优化后的任务描述")


def route_to_specialist(client, task: str) -> tuple[dict, RouterDecision]:
    """路由器：分析任务并决定分发给哪个专家。"""
    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是任务路由器。分析用户任务，决定分配给哪个专家。\n"
                    "可选专家：code_expert（编程问题）、writer（写作任务）、analyst（数据分析）"
                ),
            },
            {"role": "user", "content": task},
        ],
        response_format=RouterDecision,
    )

    decision: RouterDecision = response.choices[0].message.parsed
    specialist = SPECIALISTS.get(decision.specialist, SPECIALISTS["writer"])
    return specialist, decision


def router_demo():
    """演示路由器模式：协调者分析任务并分发给合适的专家。

    流程：
      1. 用户提交任务
      2. Router Agent（使用结构化输出）分析任务类型并选择专家
      3. 选中的专家 Agent 执行任务并返回结果
    """
    client = get_client()

    print("=" * 60)
    print("模式一：路由器（Router）— 智能任务分发")
    print("=" * 60)

    tasks = [
        "帮我写一个 Python 装饰器，实现函数调用的自动重试，支持配置重试次数和延迟",
        "帮我写一封邮件，告知团队下周三的 All Hands 会议改期到周五下午 3 点",
        "我们上个月的用户留存率从 45% 下降到 38%，帮我分析可能的原因和改进方案",
    ]

    for task in tasks:
        print(f"\n{'─' * 40}")
        print(f"用户任务：{task}")

        # Step 1: Router 分析并决策
        print(f"\n[路由器] 分析任务类型...")
        specialist, decision = route_to_specialist(client, task)
        print(f"[路由器] → {specialist['name']}（{decision.reason}）")

        # Step 2: 专家 Agent 执行任务
        print(f"\n[{specialist['name']}] 正在处理...")
        result = run_agent_loop(client, specialist["system_prompt"], decision.refined_task)
        print(f"\n[{specialist['name']}] 回复：\n{result}")


# ============================================================
# 模式二：流水线（Pipeline）模式
# 研究员 → 写手 → 审稿人，逐步完善输出
# ============================================================


def pipeline_demo():
    """演示流水线模式：多个 Agent 按顺序处理，逐步完善结果。

    流程：研究员（收集要点）→ 写手（撰写文章）→ 审稿人（审核并改进）
    每个 Agent 的输出作为下一个 Agent 的输入，就像工厂流水线。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("模式二：流水线（Pipeline）— 逐步完善")
    print("=" * 60)

    topic = "为什么越来越多的公司采用 AI 编程助手"
    print(f"\n主题：{topic}")

    # Stage 1: 研究员收集要点
    print(f"\n{'─' * 40}")
    print("[阶段 1/3] 研究员 — 收集核心观点和数据")
    researcher_output = run_agent_loop(
        client,
        system_prompt=(
            "你是一个技术研究员。你的任务是针对给定主题，列出 5-7 个核心观点。\n"
            "每个观点用 1-2 句话描述，注重事实和数据。\n"
            "输出格式为编号列表。"
        ),
        user_message=f"请研究以下主题并列出核心观点：{topic}",
    )
    print(f"\n研究员输出：\n{researcher_output}")

    # Stage 2: 写手撰写文章
    print(f"\n{'─' * 40}")
    print("[阶段 2/3] 写手 — 基于研究撰写文章")
    writer_output = run_agent_loop(
        client,
        system_prompt=(
            "你是一个技术博客写手。基于研究员提供的观点，撰写一篇简短但有深度的文章。\n"
            "要求：有引人入胜的开头，逻辑清晰的论述，有力的结尾。\n"
            "字数控制在 300-500 字。"
        ),
        user_message=(
            f"主题：{topic}\n\n"
            f"研究员提供的核心观点：\n{researcher_output}\n\n"
            "请基于以上观点撰写文章。"
        ),
    )
    print(f"\n写手输出：\n{writer_output}")

    # Stage 3: 审稿人审核
    print(f"\n{'─' * 40}")
    print("[阶段 3/3] 审稿人 — 审核并给出改进建议")
    reviewer_output = run_agent_loop(
        client,
        system_prompt=(
            "你是一个严格的内容审稿人。审核文章质量并给出具体改进建议。\n"
            "评估维度：1）准确性 2）逻辑性 3）可读性 4）吸引力\n"
            "给出 1-10 分的评分和 3 条具体改进建议。"
        ),
        user_message=f"请审核以下文章：\n\n{writer_output}",
    )
    print(f"\n审稿人输出：\n{reviewer_output}")


# ============================================================
# 模式三：辩论（Debate）模式
# 正方和反方轮流发言，裁判做最终总结
# ============================================================


def debate_demo():
    """演示辩论模式：两个 Agent 交替发言，裁判总结。

    正方和反方围绕一个论题各陈述 2 轮，最后由裁判汇总双方观点。
    这种模式可以帮助全面审视一个问题的不同方面。
    """
    client = get_client()

    print("\n" + "=" * 60)
    print("模式三：辩论（Debate）— 多角度思考")
    print("=" * 60)

    topic = "远程办公应该成为科技公司的默认工作模式吗？"
    print(f"\n辩题：{topic}")

    debate_log: list[str] = []
    rounds = 2

    for round_num in range(1, rounds + 1):
        print(f"\n{'─' * 40}")
        print(f"第 {round_num} 轮")

        # 正方发言
        pro_context = (
            "\n".join(debate_log)
            if debate_log
            else "这是第一轮，请先陈述你的立场。"
        )
        pro_response = run_agent_loop(
            client,
            system_prompt=(
                "你是辩论赛的正方选手，坚定支持论题中的观点。\n"
                "要求：论据充分，逻辑严密，适当回应对方观点。\n"
                "每次发言控制在 100-150 字。"
            ),
            user_message=(
                f"辩题：{topic}\n\n"
                f"之前的辩论记录：\n{pro_context}\n\n"
                f"请发表你的第 {round_num} 轮观点。"
            ),
        )
        debate_log.append(f"[正方 第{round_num}轮] {pro_response}")
        print(f"\n正方：{pro_response}")

        # 反方发言
        con_context = "\n".join(debate_log)
        con_response = run_agent_loop(
            client,
            system_prompt=(
                "你是辩论赛的反方选手，坚定反对论题中的观点。\n"
                "要求：论据充分，逻辑严密，针对性回应对方观点。\n"
                "每次发言控制在 100-150 字。"
            ),
            user_message=(
                f"辩题：{topic}\n\n"
                f"之前的辩论记录：\n{con_context}\n\n"
                f"请发表你的第 {round_num} 轮观点。"
            ),
        )
        debate_log.append(f"[反方 第{round_num}轮] {con_response}")
        print(f"\n反方：{con_response}")

    # 裁判总结
    print(f"\n{'─' * 40}")
    print("裁判总结")

    full_debate = "\n\n".join(debate_log)
    judge_response = run_agent_loop(
        client,
        system_prompt=(
            "你是辩论赛裁判，请公正地总结双方观点。\n"
            "要求：1）概括双方核心论点 2）指出各自的亮点和不足 3）给出你的综合判断\n"
            "字数控制在 200 字以内。"
        ),
        user_message=(
            f"辩题：{topic}\n\n"
            f"完整辩论记录：\n{full_debate}\n\n"
            "请做出裁判总结。"
        ),
    )
    print(f"\n裁判：{judge_response}")


# ============================================================
# 交互模式
# ============================================================


def interactive_multi_agent():
    """交互式多 Agent 系统：用户提交任务，系统自动路由给专家处理。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("交互式多 Agent 系统")
    print("可用专家：代码专家 | 写作专家 | 数据分析专家")
    print("输入 'quit' 退出")
    print("=" * 60)

    while True:
        task = input("\n请输入任务: ").strip()
        if not task:
            continue
        if task.lower() == "quit":
            print("再见！")
            break

        specialist, decision = route_to_specialist(client, task)
        print(f"\n[路由器] → {specialist['name']}（{decision.reason}）")

        result = run_agent_loop(client, specialist["system_prompt"], decision.refined_task)
        print(f"\n[{specialist['name']}]：\n{result}")


if __name__ == "__main__":
    run_menu([
        ("路由器模式 — 智能任务分发", router_demo),
        ("流水线模式 — 逐步完善（研究→写作→审核）", pipeline_demo),
        ("辩论模式 — 多角度思考", debate_demo),
        ("交互式多 Agent 系统", interactive_multi_agent),
    ])
