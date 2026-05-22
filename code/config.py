import os
from pathlib import Path

from pydantic_settings import BaseSettings


BASE_DIR = Path(__file__).resolve().parent


def _resolve_project_path(path_value: str) -> str:
    """
    将配置里的路径统一解析为绝对路径。

    教学重点：FastAPI 可能从不同工作目录启动，如果直接写 ./chroma_db，
    实际会跟着启动目录变化，导致“明明上传了文档却检索不到”。
    """
    path = Path(path_value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return str(path)


class Settings(BaseSettings):
    # LLM 配置（默认使用 DeepSeek API）
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"

    # Embedding 配置（中文推荐 text2vec）
    embedding_model_name: str = "shibing624/text2vec-base-chinese"
    hf_endpoint: str = "https://hf-mirror.com"  # 国内下载源

    # 文本切分配置
    chunk_size: int = 500
    chunk_overlap: int = 50

    # 检索配置（返回最相似的 K 个文本块）
    top_k: int = 3
    bm25_top_k: int = 8
    hybrid_vector_weight: float = 0.6
    hybrid_bm25_weight: float = 0.4
    global_max_chunks: int = 80

    # 会话记忆配置
    # memory_window_messages：每次交给模型看的最近消息数，6 表示最近 3 轮问答
    # memory_max_messages：内存里最多保留多少条消息，防止演示时无限增长
    memory_window_messages: int = 6
    memory_max_messages: int = 20

    # Redis 会话存储配置
    # 本项目按你的要求“强制使用 Redis”：Redis 不可用时直接报错，不回退到内存。
    redis_url: str = "redis://localhost:6379/0"
    redis_key_prefix: str = "rag"
    redis_socket_timeout: float = 3.0

    # Chroma 持久化目录
    chroma_persist_dir: str = "./chroma_db"

    # 上传文件存储目录
    upload_dir: str = "./uploads"

    # FastAPI 服务端口：8000 已被占用时，可在 .env 中改成其他端口
    app_port: int = 8001

    class Config:
        env_file = str(BASE_DIR / ".env")
        env_file_encoding = "utf-8"

    @property
    def chroma_dir(self) -> str:
        """Chroma 的绝对路径，供 ingest 和 rag_chain 统一使用。"""
        return _resolve_project_path(self.chroma_persist_dir)

    @property
    def upload_path(self) -> str:
        """上传目录的绝对路径，避免从其他目录启动时写错位置。"""
        return _resolve_project_path(self.upload_dir)


settings = Settings()

# 设置 HuggingFace 镜像环境变量
os.environ["HF_ENDPOINT"] = settings.hf_endpoint
