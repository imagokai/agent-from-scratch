"""
第八课：Deep Agent — 规划、反思与自主修正

学习目标：
  - 理解 Deep Agent 与 ReAct Agent 的核心区别
  - 实现显式规划（Planning）：执行前先将任务分解为子步骤
  - 实现反思机制（Reflection）：每步执行后自我评估结果质量
  - 实现动态重规划（Replanning）：根据执行情况调整后续计划

对比 lesson04（ReAct Agent）：
  ReAct Agent 像"边走边问路"——每一步都让 LLM 即兴决定下一步做什么。
  Deep Agent 像"有计划的探险家"：
    1. 先看地图制定路线（Planning）
    2. 每到一个节点检查进展（Reflection）
    3. 发现路不通就换条路（Replanning）

  这让 Agent 在处理复杂、多步骤任务时更有条理、更可靠。

运行方式：
  uv run python -m agents.lesson08.main
"""

import json

from pydantic import BaseModel, Field

from agents.config import DEFAULT_MODEL, get_client
from agents.display import run_menu
from agents.runner import execute_tool_call
from agents.tools import select_tools

# ============================================================
# 结构化数据模型：让规划和反思的输出可靠、可解析
# （复用 lesson05 学到的 Pydantic + Structured Outputs）
# ============================================================


class Step(BaseModel):
    """计划中的一个步骤。"""

    id: int = Field(description="步骤编号，从 1 开始")
    description: str = Field(description="该步骤的具体任务描述")
    expected_output: str = Field(description="期望该步骤产出什么结果")


class Plan(BaseModel):
    """任务执行计划。"""

    goal: str = Field(description="任务的最终目标")
    steps: list[Step] = Field(description="分解后的执行步骤，3-6 步")
    reasoning: str = Field(description="为什么这样分解任务")


class StepReflection(BaseModel):
    """对步骤执行结果的反思评估。"""

    quality_score: int = Field(description="结果质量评分 1-10", ge=1, le=10)
    is_successful: bool = Field(description="该步骤是否成功完成了目标")
    issues: list[str] = Field(description="发现的问题，没有则为空列表")
    suggestions: list[str] = Field(description="改进建议，没有则为空列表")


class ReplanDecision(BaseModel):
    """重规划决策。"""

    should_replan: bool = Field(description="是否需要调整后续计划")
    reason: str = Field(description="决策理由")
    updated_steps: list[Step] = Field(
        description="调整后的剩余步骤（不调整则保持原样）"
    )


# ============================================================
# 工具配置：从共享模块选取
# ============================================================

TOOLS, TOOL_FUNCTIONS = select_tools(
    "web_search", "calculate", "read_file", "write_file",
)


# ============================================================
# 核心 1：规划（Planning）
# ============================================================


def generate_plan(client, task: str, verbose: bool = True) -> Plan:
    """Phase 1：让 LLM 将任务分解为可执行的步骤。

    与 ReAct 的关键区别：ReAct 每一步都"即兴发挥"，
    而 Deep Agent 先制定完整路线图再开始执行。
    """
    if verbose:
        print(f"\n[规划] 正在分析任务并制定计划...")

    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个任务规划专家。将用户的任务分解为 3-6 个清晰、可执行的步骤。\n"
                    "每个步骤应该具体、可验证，并说明期望的输出。\n"
                    "步骤之间要有逻辑顺序，前面步骤的输出可以作为后面步骤的输入。"
                ),
            },
            {"role": "user", "content": task},
        ],
        response_format=Plan,
    )

    plan = response.choices[0].message.parsed

    if verbose:
        print(f"[规划] 目标：{plan.goal}")
        print(f"[规划] 推理：{plan.reasoning}")
        print(f"[规划] 分解为 {len(plan.steps)} 个步骤：")
        for step in plan.steps:
            print(f"  {step.id}. {step.description}")
            print(f"     期望产出：{step.expected_output}")

    return plan


# ============================================================
# 核心 2：执行单步（带工具调用的 mini agent loop）
# ============================================================


def execute_step(
    client,
    step: Step,
    context: str,
    verbose: bool = True,
) -> str:
    """执行计划中的单个步骤，支持工具调用。

    与 lesson04 的 run_agent 类似，但作用范围更小——
    只负责完成一个子任务，而非整个大任务。
    """
    if verbose:
        print(f"\n[执行] 步骤 {step.id}: {step.description}")

    messages = [
        {
            "role": "system",
            "content": (
                "你是一个任务执行助手，可以使用工具完成给定的子任务。\n"
                "请一步步完成，确保结果准确。完成后给出清晰的总结。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"请完成以下子任务：\n{step.description}\n\n"
                f"期望输出：{step.expected_output}\n\n"
                f"前序步骤的结果（可作为参考）：\n{context if context else '（暂无）'}"
            ),
        },
    ]

    max_tool_calls = 5
    tool_count = 0

    while tool_count < max_tool_calls:
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            result = choice.message.content
            if verbose:
                preview = result[:300] + "..." if len(result) > 300 else result
                print(f"[执行] 完成：{preview}")
            return result

        if choice.finish_reason == "tool_calls":
            messages.append(choice.message.model_dump(exclude_none=True))
            for tc in choice.message.tool_calls:
                tool_count += 1
                tool_result = execute_tool_call(tc, TOOL_FUNCTIONS)

                if verbose:
                    fn_args = json.loads(tc.function.arguments)
                    args_preview = json.dumps(fn_args, ensure_ascii=False)[:80]
                    print(f"  [工具] {tc.function.name}({args_preview})")

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_result,
                })
        else:
            return choice.message.content or "步骤执行异常终止"

    return "步骤达到工具调用次数上限。"


# ============================================================
# 核心 3：反思（Reflection）
# ============================================================


def reflect_on_step(
    client,
    step: Step,
    result: str,
    verbose: bool = True,
) -> StepReflection:
    """对步骤执行结果进行自我评估。

    这是 Deep Agent 的关键能力——执行完不是直接进入下一步，
    而是先"回头看"，评估做得怎么样、有没有遗漏。
    """
    if verbose:
        print(f"\n[反思] 评估步骤 {step.id} 的结果...")

    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个严格的质量评估专家。评估任务执行结果是否达到了预期目标。\n"
                    "要客观、具体，如实指出问题和改进方向。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"任务描述：{step.description}\n"
                    f"期望输出：{step.expected_output}\n\n"
                    f"实际结果：\n{result}"
                ),
            },
        ],
        response_format=StepReflection,
    )

    reflection = response.choices[0].message.parsed

    if verbose:
        icon = "OK" if reflection.is_successful else "!!"
        print(f"[反思] [{icon}] 评分 {reflection.quality_score}/10")
        for issue in reflection.issues:
            print(f"  问题：{issue}")
        for suggestion in reflection.suggestions:
            print(f"  建议：{suggestion}")

    return reflection


# ============================================================
# 核心 4：重规划（Replanning）
# ============================================================


def maybe_replan(
    client,
    goal: str,
    completed_step: Step,
    step_result: str,
    reflection: StepReflection,
    remaining_steps: list[Step],
    verbose: bool = True,
) -> list[Step]:
    """根据执行结果和反思，决定是否调整后续计划。

    例如：如果搜索没找到预期信息，可以增加一个"换关键词重新搜索"的步骤；
    如果某步产出了额外的有价值信息，可以在后续步骤中利用它。
    """
    if verbose:
        print(f"\n[重规划] 根据反思结果检查是否需要调整计划...")

    remaining_desc = "\n".join(
        f"  {s.id}. {s.description}" for s in remaining_steps
    )

    response = client.beta.chat.completions.parse(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个计划调整专家。根据当前步骤的执行情况和反思，\n"
                    "判断是否需要调整后续计划。\n"
                    "如果结果不理想，可以插入补救步骤；如果发现更好的路径，可以优化后续步骤。\n"
                    "如果一切顺利，保持原计划不变。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"总体目标：{goal}\n\n"
                    f"刚完成的步骤：{completed_step.description}\n"
                    f"执行结果摘要：{step_result[:500]}\n\n"
                    f"反思评分：{reflection.quality_score}/10\n"
                    f"发现的问题：{reflection.issues}\n"
                    f"改进建议：{reflection.suggestions}\n\n"
                    f"原定剩余步骤：\n{remaining_desc}\n\n"
                    "请决定是否需要调整后续步骤。"
                ),
            },
        ],
        response_format=ReplanDecision,
    )

    decision = response.choices[0].message.parsed

    if verbose:
        if decision.should_replan:
            print(f"[重规划] 调整计划！原因：{decision.reason}")
            print(f"[重规划] 新的后续步骤：")
            for s in decision.updated_steps:
                print(f"  {s.id}. {s.description}")
        else:
            print(f"[重规划] 保持原计划（{decision.reason}）")

    return decision.updated_steps


# ============================================================
# 核心 5：综合（Synthesis）
# ============================================================


def synthesize_results(client, goal: str, all_results: list[str], verbose: bool = True) -> str:
    """整合所有步骤结果，生成最终回答。

    这是 Deep Agent 的最后一个环节——将各步骤的零散产出
    整合为一份完整、连贯的最终回答。
    """
    if verbose:
        print(f"\n{'─' * 40}")
        print("[综合] 整合所有步骤结果，生成最终回答...")

    full_context = "\n\n".join(all_results)
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "你是一个总结专家。基于各步骤的执行结果，生成一份完整、连贯的最终回答。\n"
                    "结构清晰、重点突出、语言流畅。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"任务目标：{goal}\n\n"
                    f"各步骤执行结果：\n{full_context}\n\n"
                    "请整合以上内容，生成最终回答。"
                ),
            },
        ],
    )

    return response.choices[0].message.content


# ============================================================
# 完整的 Deep Agent 主循环
# ============================================================


def run_deep_agent(task: str, verbose: bool = True) -> str:
    """运行 Deep Agent：规划 → [执行 → 反思 → 重规划] → 综合。

    对比 lesson04 的 run_agent（ReAct）：
      ReAct:  while not done: think → act → observe
      Deep:   plan → for each step: act → reflect → replan → synthesize

    Deep Agent 的优势在于：
      1. 执行前有全局视野（规划）
      2. 每步都有质量把关（反思）
      3. 遇到问题能灵活调整（重规划）
    """
    client = get_client()

    if verbose:
        print(f"\n{'=' * 60}")
        print("Deep Agent 启动")
        print(f"任务：{task}")
        print(f"{'=' * 60}")

    # Phase 1: 规划
    plan = generate_plan(client, task, verbose)
    remaining_steps = list(plan.steps)
    all_results: list[str] = []

    # Phase 2: 逐步执行（带反思 & 重规划）
    while remaining_steps:
        current_step = remaining_steps.pop(0)
        context = "\n---\n".join(all_results) if all_results else ""

        result = execute_step(client, current_step, context, verbose)
        reflection = reflect_on_step(client, current_step, result, verbose)

        all_results.append(
            f"[步骤 {current_step.id}: {current_step.description}]\n{result}"
        )

        if remaining_steps and (
            not reflection.is_successful or reflection.quality_score < 7
        ):
            remaining_steps = maybe_replan(
                client, plan.goal, current_step, result,
                reflection, remaining_steps, verbose,
            )

    # Phase 3: 综合
    final_answer = synthesize_results(client, plan.goal, all_results, verbose)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"[最终回答]\n{final_answer}")
        print(f"{'=' * 60}")

    return final_answer


# ============================================================
# 演示
# ============================================================


def demo_research_task():
    """演示 Deep Agent 处理一个研究型任务。

    这类任务需要多步信息收集和整合，非常适合 Deep Agent：
    它会先规划要查什么、怎么组织，然后逐步执行并把控质量。
    """
    print("=" * 60)
    print("演示：Deep Agent 完成研究任务")
    print("=" * 60)

    run_deep_agent(
        "帮我研究 Python 异步编程（asyncio），写一份简要技术报告，"
        "内容包括：核心概念解释、与多线程的对比、最佳实践建议。"
        "最后将报告保存到 /tmp/async_report.md 文件。"
    )


def demo_comparison():
    """对比 ReAct Agent 和 Deep Agent 处理同一个任务的行为差异。

    可以观察到：
      - ReAct 直接开始调用工具，没有全局规划
      - Deep Agent 先分析任务、制定步骤、逐步执行并反思
    """
    client = get_client()
    task = "研究 Python 异步编程，列出 3 个核心概念和 3 个最佳实践"

    print("=" * 60)
    print("对比：ReAct Agent vs Deep Agent")
    print(f"任务：{task}")
    print("=" * 60)

    # ---- ReAct ----
    print(f"\n{'─' * 40}")
    print("方式 A: ReAct Agent（无规划，走一步看一步）")
    print(f"{'─' * 40}")

    messages = [
        {"role": "system", "content": "你是一个助手，使用工具完成用户任务。"},
        {"role": "user", "content": task},
    ]

    for _ in range(5):
        response = client.chat.completions.create(
            model=DEFAULT_MODEL,
            messages=messages,
            tools=TOOLS,
        )
        choice = response.choices[0]

        if choice.finish_reason == "stop":
            print(f"\n[ReAct 最终回复]\n{choice.message.content}")
            break

        if choice.finish_reason == "tool_calls":
            messages.append(choice.message.model_dump(exclude_none=True))
            for tc in choice.message.tool_calls:
                result = execute_tool_call(tc, TOOL_FUNCTIONS)
                fn_args = json.loads(tc.function.arguments)
                print(f"  [ReAct] 调用 {tc.function.name}({json.dumps(fn_args, ensure_ascii=False)[:60]})")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                })

    # ---- Deep Agent ----
    print(f"\n{'─' * 40}")
    print("方式 B: Deep Agent（先规划，逐步执行，带反思）")
    print(f"{'─' * 40}")

    run_deep_agent(task)


def interactive_deep_agent():
    """交互式 Deep Agent：输入任何任务，观察完整的规划-执行-反思流程。"""
    print("\n" + "=" * 60)
    print("交互式 Deep Agent")
    print("输入任务，观察 Agent 如何规划、执行、反思、修正")
    print("输入 'quit' 退出")
    print("=" * 60)

    while True:
        task = input("\n请输入任务: ").strip()
        if not task:
            continue
        if task.lower() == "quit":
            print("再见！")
            break
        run_deep_agent(task)


if __name__ == "__main__":
    run_menu([
        ("Deep Agent 研究任务演示", demo_research_task),
        ("ReAct vs Deep Agent 对比", demo_comparison),
        ("交互式 Deep Agent", interactive_deep_agent),
    ])
