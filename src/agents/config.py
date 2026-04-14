"""
共享配置模块：初始化 LLM 客户端。

所有 lesson 都通过此模块获取 OpenAI client，避免重复配置。
使用方式：
    from agents.config import get_client, DEFAULT_MODEL
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "gpt-4.1-free")
DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL", "text-embedding-3-small")


def get_client() -> OpenAI:
    """创建并返回 OpenAI client，从环境变量读取配置。"""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")

    if not api_key:
        raise ValueError(
            "未找到 OPENAI_API_KEY 环境变量。\n"
            "请复制 .env.example 为 .env 并填入你的 API 密钥：\n"
            "  cp .env.example .env"
        )

    return OpenAI(api_key=api_key, base_url=base_url)
