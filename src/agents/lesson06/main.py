"""
第六课：RAG（检索增强生成）

学习目标：
  - 理解 LLM 的局限：训练数据有截止日期，不了解私有/实时数据
  - 掌握文本向量化（Embedding）：将文本转换为高维向量，语义相近的文本向量距离更近
  - 实现向量相似度搜索：用余弦相似度从知识库中检索最相关的文档
  - 构建完整的 RAG 管道：检索相关文档 → 注入 prompt → LLM 生成回答

核心思路：
  LLM 不知道你的私有数据（公司文档、产品手册、个人笔记等）。
  最直接的做法是把所有文档塞进 prompt，但文档量大时会超出上下文窗口。
  RAG 的方案：先把文档向量化存储，用户提问时检索最相关的几段文档，
  只把这些片段塞进 prompt，让 LLM 基于"证据"回答——既节省 token，又提高准确性。

运行方式：
  uv run python -m agents.lesson06.main
"""

import math

from agents.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_MODEL, get_client
from agents.display import run_menu

# ============================================================
# 知识库：模拟一家虚构公司 "StarTech" 的内部文档
# 这些信息 LLM 训练时不可能见过，只有通过 RAG 才能回答
# ============================================================

KNOWLEDGE_BASE = [
    {
        "id": "doc1",
        "title": "StarTech 公司简介",
        "content": (
            "StarTech 成立于 2020 年，总部位于杭州，是一家专注于企业级 AI 解决方案的科技公司。"
            "核心产品包括 StarFlow（智能工作流引擎）和 StarMind（知识管理平台）。"
            "公司目前有 200 名员工，2024 年营收达到 5 亿人民币。"
        ),
    },
    {
        "id": "doc2",
        "title": "StarFlow 产品文档",
        "content": (
            "StarFlow 是一款低代码智能工作流引擎，支持通过拖拽方式构建复杂的业务流程。"
            "核心特性：1）AI 驱动的流程优化建议；2）支持 200+ 第三方系统集成；"
            "3）内置审批、通知、数据转换等 50+ 节点类型。"
            "技术栈：后端使用 Python + FastAPI，前端使用 React + TypeScript。"
            "定价：标准版 5 万/年，企业版 20 万/年，旗舰版需联系销售。"
        ),
    },
    {
        "id": "doc3",
        "title": "StarMind 产品文档",
        "content": (
            "StarMind 是企业知识管理平台，帮助团队沉淀和检索内部知识。"
            "核心功能：1）自动从文档、聊天记录、会议纪要中提取知识点；"
            "2）基于 RAG 技术的智能问答，员工可以用自然语言查询公司知识库；"
            "3）知识图谱可视化，展示概念间的关联关系。"
            "适用于 500 人以上的中大型企业，已有 50+ 家客户。"
        ),
    },
    {
        "id": "doc4",
        "title": "技术架构概述",
        "content": (
            "StarTech 采用微服务架构，所有服务部署在 Kubernetes 集群上。"
            "核心技术栈：Python（AI 服务）、Go（高性能网关）、TypeScript（前端）。"
            "数据层：PostgreSQL（业务数据）、Redis（缓存）、Milvus（向量数据库）。"
            "CI/CD：GitHub Actions + ArgoCD，支持蓝绿部署和金丝雀发布。"
            "监控：Prometheus + Grafana，日志使用 ELK Stack。"
        ),
    },
    {
        "id": "doc5",
        "title": "员工手册 - 休假政策",
        "content": (
            "StarTech 年假政策：入职满 1 年享有 10 天年假，满 3 年 15 天，满 5 年 20 天。"
            "病假每年 12 天，需提供医院证明。带薪事假每年 5 天。"
            "春节额外放假 3 天（除法定假期外）。年假可跨年累积，最多累积至 30 天。"
            "请假审批流程：1-3 天直接主管审批，3 天以上需部门总监审批。"
        ),
    },
    {
        "id": "doc6",
        "title": "Q1 季度 OKR",
        "content": (
            "2025 Q1 公司级 OKR："
            "O1: StarFlow 3.0 发布上线 — KR1: 完成 AI 流程推荐功能开发；"
            "KR2: 性能提升 50%，P99 延迟 < 200ms；KR3: 新增 30 个集成连接器。"
            "O2: 营收增长 — KR1: Q1 新签合同额达到 1.5 亿；"
            "KR2: StarMind 新增 10 家付费客户；KR3: 客户续约率 > 95%。"
            "O3: 团队建设 — KR1: 核心岗位到岗率 > 90%；KR2: 员工满意度 > 4.5/5。"
        ),
    },
]


# ============================================================
# 向量化与相似度计算
# ============================================================


def get_embeddings(texts: list[str], client) -> list[list[float]]:
    """调用 OpenAI Embedding API 将文本列表转换为向量列表。

    Embedding 将文本映射到高维空间中的一个点（向量），
    使得语义相近的文本在空间中距离更近。
    """
    response = client.embeddings.create(
        model=DEFAULT_EMBEDDING_MODEL,
        input=texts,
    )
    return [item.embedding for item in response.data]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """计算两个向量的余弦相似度。

    余弦相似度衡量两个向量方向的一致性（不关心长度）：
      - 1.0 表示完全同向（最相似）
      - 0.0 表示正交（无关）
      - -1.0 表示完全反向（最不相似）

    公式：cos(θ) = (A·B) / (|A| × |B|)
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a * a for a in vec_a))
    magnitude_b = math.sqrt(sum(b * b for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


# ============================================================
# 简易向量存储
# ============================================================


class SimpleVectorStore:
    """最简单的向量存储实现：内存中的列表 + 暴力搜索。

    生产环境中通常使用专门的向量数据库（如 Milvus、Pinecone、Chroma），
    但核心原理相同：存储向量 → 计算相似度 → 返回最近邻。
    """

    def __init__(self):
        self.documents: list[dict] = []
        self.embeddings: list[list[float]] = []

    def add_documents(self, documents: list[dict], client) -> None:
        """将文档向量化后存入。"""
        texts = [doc["content"] for doc in documents]
        embeddings = get_embeddings(texts, client)

        self.documents.extend(documents)
        self.embeddings.extend(embeddings)

    def search(self, query: str, client, top_k: int = 3) -> list[tuple[dict, float]]:
        """搜索与 query 最相关的 top_k 个文档。

        流程：
          1. 将 query 向量化
          2. 与每个文档向量计算余弦相似度
          3. 按相似度降序排列，返回 top_k 个
        """
        query_embedding = get_embeddings([query], client)[0]

        similarities = [
            (doc, cosine_similarity(query_embedding, emb))
            for doc, emb in zip(self.documents, self.embeddings)
        ]
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]


# ============================================================
# RAG 管道
# ============================================================


def rag_query(
    question: str,
    vector_store: SimpleVectorStore,
    client,
    top_k: int = 3,
    verbose: bool = True,
) -> str:
    """执行完整的 RAG 流程：检索 → 增强 → 生成。

    Args:
        question: 用户问题
        vector_store: 向量存储（已索引的知识库）
        client: OpenAI client
        top_k: 检索的文档数
        verbose: 是否打印中间过程
    """
    # 1. 检索（Retrieval）
    results = vector_store.search(question, client, top_k=top_k)

    if verbose:
        print(f"\n[检索] 找到 {len(results)} 个相关文档：")
        for doc, score in results:
            print(f"  - [{score:.4f}] {doc['title']}")

    # 2. 增强（Augmentation）：将检索结果组装进 prompt
    context_parts = []
    for doc, _score in results:
        context_parts.append(f"【{doc['title']}】\n{doc['content']}")
    context = "\n\n".join(context_parts)

    messages = [
        {
            "role": "system",
            "content": (
                "你是 StarTech 公司的 AI 助手。基于以下参考资料回答用户问题。\n"
                "如果参考资料中没有相关信息，请明确说明'根据现有资料无法回答'，不要编造。\n\n"
                f"参考资料：\n{context}"
            ),
        },
        {"role": "user", "content": question},
    ]

    # 3. 生成（Generation）
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
    )

    answer = response.choices[0].message.content

    if verbose:
        print(f"\n[生成] 回答：\n{answer}")

    return answer


# ============================================================
# 演示
# ============================================================


def embedding_basics_demo():
    """演示 Embedding 的基本概念：语义相近的文本，向量相似度更高。"""
    client = get_client()

    print("=" * 60)
    print("示例 1：理解 Embedding 与向量相似度")
    print("=" * 60)

    texts = [
        "Python 是一种编程语言",
        "Java 也是一种流行的编程语言",
        "今天天气真不错，适合出去散步",
        "Python 的语法简洁优雅，适合初学者",
    ]

    print("\n正在计算文本向量...")
    embeddings = get_embeddings(texts, client)

    print(f"向量维度：{len(embeddings[0])}")
    print(f"\n文本间的余弦相似度：")

    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            sim = cosine_similarity(embeddings[i], embeddings[j])
            print(f"  [{sim:.4f}] \"{texts[i]}\" ↔ \"{texts[j]}\"")

    print("\n可以观察到：语义相关的文本（如都是关于编程语言）相似度明显更高")


def rag_pipeline_demo():
    """演示完整的 RAG 管道：索引知识库 → 检索 → 增强 → 生成。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 2：完整的 RAG 管道")
    print("=" * 60)

    # 1. 构建向量存储
    print("\n[索引] 正在将知识库文档向量化...")
    store = SimpleVectorStore()
    store.add_documents(KNOWLEDGE_BASE, client)
    print(f"[索引] 完成，共索引 {len(store.documents)} 篇文档")

    # 2. 测试几个问题
    questions = [
        "StarFlow 使用了什么技术栈？定价是多少？",
        "公司的年假政策是什么？请假需要谁审批？",
        "公司 Q1 的营收目标是多少？",
    ]

    for q in questions:
        print(f"\n{'─' * 40}")
        print(f"问题：{q}")
        rag_query(q, store, client, top_k=2)


def rag_vs_no_rag_demo():
    """对比演示：有 RAG vs 无 RAG，展示 RAG 的价值。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("示例 3：对比 — 有 RAG vs 无 RAG")
    print("=" * 60)

    store = SimpleVectorStore()
    store.add_documents(KNOWLEDGE_BASE, client)

    question = "StarTech 公司的 StarMind 产品有哪些核心功能？有多少客户？"

    print(f"\n问题：{question}")

    # 无 RAG：直接问 LLM
    print(f"\n--- 无 RAG（直接问 LLM）---")
    response = client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=[
            {
                "role": "system",
                "content": "你是一个助手，如实回答问题。如果不确定，请说明。",
            },
            {"role": "user", "content": question},
        ],
    )
    print(response.choices[0].message.content)

    # 有 RAG：先检索再回答
    print(f"\n--- 有 RAG（检索增强）---")
    rag_query(question, store, client, top_k=2)


def interactive_rag():
    """交互式 RAG 问答：用户可以对知识库提问。"""
    client = get_client()

    print("\n" + "=" * 60)
    print("交互式 RAG 问答")
    print("=" * 60)

    print("\n[索引] 正在构建知识库...")
    store = SimpleVectorStore()
    store.add_documents(KNOWLEDGE_BASE, client)
    print(f"[索引] 完成，共 {len(store.documents)} 篇文档")

    print("\n知识库包含以下文档：")
    for doc in KNOWLEDGE_BASE:
        print(f"  - {doc['title']}")

    print("\n输入问题进行提问，输入 'quit' 退出")

    while True:
        question = input("\n你的问题: ").strip()
        if not question:
            continue
        if question.lower() == "quit":
            print("再见！")
            break
        rag_query(question, store, client, top_k=3)


if __name__ == "__main__":
    run_menu([
        ("Embedding 基础演示", embedding_basics_demo),
        ("完整 RAG 管道演示", rag_pipeline_demo),
        ("对比演示：有 RAG vs 无 RAG", rag_vs_no_rag_demo),
        ("交互式 RAG 问答", interactive_rag),
    ])
