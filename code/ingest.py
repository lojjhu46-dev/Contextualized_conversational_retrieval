"""
文档加载、文本切分、向量入库
"""
# 务必最优先导入 config，确保 HF_ENDPOINT 环境变量在加载 HuggingFace 库之前已设置
from config import settings
import os
from functools import lru_cache

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma


@lru_cache(maxsize=1)
def get_embeddings():
    """
    缓存 Embedding 模型。

    教学重点：Embedding 模型加载较慢，但同一个服务进程里模型配置不变，
    缓存后上传和检索都能复用，体验会明显更稳定。
    """
    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)


def load_document(file_path: str):
    """
    根据文件扩展名选择合适的加载器
    - .pdf → PyPDFLoader
    - .txt → TextLoader
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"不支持的文件格式: {ext}，仅支持 PDF 和 TXT")
    return loader.load()


def split_documents(documents):
    """
    将文档递归切分为固定大小的文本块
    中文场景下，按段落→句子→标点逐级 fallback
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "，", " ", ""],
    )
    return splitter.split_documents(documents)


def create_vector_store(documents):
    """创建并持久化 Chroma 向量库"""
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=get_embeddings(),
        persist_directory=settings.chroma_dir,
    )
    return vector_store


def ingest_file(file_path: str):
    """
    完整流程：加载 → 切分 → 入库
    返回切分后的文本块数量
    """
    docs = load_document(file_path)
    chunks = split_documents(docs)
    create_vector_store(chunks)
    print(f"文件 {file_path} 处理完成，共 {len(chunks)} 个文本块")
    return len(chunks)
