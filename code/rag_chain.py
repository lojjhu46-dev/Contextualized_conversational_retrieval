"""
检索增强生成（RAG）链
"""
# 务必先导入 config，确保 HF_ENDPOINT 环境变量已设置
from config import settings
from functools import lru_cache
import re
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI  # ChatOpenAI 兼容 DeepSeek API
from memory_store import append_turn, get_history
from rank_bm25 import BM25Okapi


_GLOBAL_QUERY_KEYWORDS = (
    "汇总",
    "总结",
    "列出所有",
    "列举所有",
    "有哪些",
    "全部",
    "所有",
)

_BM25_PHRASES = (
    "人工智能",
    "机器学习",
    "深度学习",
    "自然语言处理",
    "计算机视觉",
    "轿车",
    "电动轿车",
    "纯电轿车",
    "品牌",
    "售价",
    "价格",
    "续航",
    "里程",
    "芯片",
    "工艺",
    "特斯拉",
    "比亚迪",
    "蔚来",
    "iPhone",
    "Model",
)


@lru_cache(maxsize=1)
def _build_embeddings() -> HuggingFaceEmbeddings:
    """
    缓存 Embedding 模型，避免每次 /ask 都重新加载。

    注意：这里不缓存 Chroma 实例，因为上传新文档后需要让检索看到最新数据。
    """
    return HuggingFaceEmbeddings(model_name=settings.embedding_model_name)


def _build_llm() -> ChatOpenAI:
    """统一创建 LLM，默认使用 DeepSeek API。"""
    return ChatOpenAI(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        temperature=0,                  # 0 让答案更确定，方便教学复现
    )


def _history_to_text(history: list[dict]) -> str:
    """把窗口历史转成普通文本，避免在模板里写复杂 JSON 花括号。"""
    if not history:
        return "无历史对话。"

    lines = []
    for item in history:
        role = "用户" if item["role"] == "user" else "助手"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def _llm_text(llm: ChatOpenAI, system_prompt: str, user_prompt: str) -> str:
    """
    调用聊天模型并返回纯文本。

    这里不用 f-string 模板库，也不在模板中嵌套 {字段}，
    可以规避 “Invalid format specifier / Nested replacement fields” 报错。
    """
    response = llm.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    return response.content.strip()


def _is_global_query(question: str) -> bool:
    """判断是否属于“汇总/列出所有”这类需要全局扫描文档的问题。"""
    return any(keyword in question for keyword in _GLOBAL_QUERY_KEYWORDS)


def _rewrite_question(llm: ChatOpenAI, question: str, history: list[dict]) -> str:
    """
    将追问改写成独立问题。

    例：上一轮问“iPhone 15 有什么特点？”，本轮问“那它的价格呢？”
    改写后更适合检索：“iPhone 15 的价格是多少？”
    """
    if not history:
        return question

    history_text = _history_to_text(history)
    system_prompt = (
        "你是对话式检索系统中的问题改写器。"
        "请根据历史对话理解代词、省略和指代关系，把用户本轮问题改写成一个可独立检索的问题。"
        "只输出改写后的问题，不要解释。"
    )
    user_prompt = "\n".join(
        [
            "历史对话：",
            history_text,
            "",
            "用户本轮问题：",
            question,
            "",
            "独立检索问题：",
        ]
    )
    return _llm_text(llm, system_prompt, user_prompt) or question


def _format_documents(docs: list[Document]) -> str:
    """把检索结果拼成给模型阅读的上下文。"""
    if not docs:
        return "未检索到相关文档。"

    blocks = []
    for index, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "未知")
        blocks.append(f"[片段{index} | 页码: {page}]\n{doc.page_content}")
    return "\n\n".join(blocks)


def _doc_key(doc: Document) -> tuple[str, object]:
    """生成文档片段去重 key；页码为空时也能稳定去重。"""
    return (doc.page_content, doc.metadata.get("page", None))


def _get_all_documents(vector_store: Chroma) -> list[Document]:
    """
    从 Chroma 中读取当前全部 chunk。

    教学重点：BM25 和全局汇总都需要看到“候选全集”，所以这里直接从
    Chroma collection 读取 documents/metadatas，再转回 LangChain Document。
    """
    data = vector_store._collection.get(include=["documents", "metadatas"])
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    docs = []
    for index, content in enumerate(documents):
        metadata = metadatas[index] if index < len(metadatas) and metadatas[index] else {}
        docs.append(Document(page_content=content, metadata=metadata))
    return docs


def _tokenize_for_bm25(text: str) -> list[str]:
    """
    轻量中文 BM25 分词。

    不引入 jieba，避免教学项目多一个分词依赖：
    - 英文和数字连续串作为 token，例如 iPhone、Model、A17。
    - 中文按单字切分，保证“轿车品牌”能和“纯电动轿车”匹配。
    - 常见领域短语额外加入 token，提高“售价/续航/品牌”等关键词召回。
    """
    lowered = text.lower()
    tokens = re.findall(r"[a-zA-Z0-9]+", lowered)
    tokens.extend(ch for ch in text if "\u4e00" <= ch <= "\u9fff")

    for phrase in _BM25_PHRASES:
        if phrase.lower() in lowered:
            tokens.append(phrase.lower())
    return tokens


def _normalize_scores(scores: list[float]) -> list[float]:
    """把不同检索器的分数压到 0~1，便于做简单加权融合。"""
    if not scores:
        return []
    max_score = max(scores)
    min_score = min(scores)
    if max_score == min_score:
        return [1.0 if score > 0 else 0.0 for score in scores]
    return [(score - min_score) / (max_score - min_score) for score in scores]


def _bm25_search(query: str, all_docs: list[Document], top_k: int) -> list[tuple[Document, float]]:
    """基于当前全部 chunk 临时构建 BM25 索引并返回命中的片段。"""
    if not all_docs:
        return []

    tokenized_corpus = [_tokenize_for_bm25(doc.page_content) for doc in all_docs]
    tokenized_query = _tokenize_for_bm25(query)
    if not tokenized_query:
        return []

    bm25 = BM25Okapi(tokenized_corpus)
    raw_scores = list(bm25.get_scores(tokenized_query))
    normalized_scores = _normalize_scores(raw_scores)
    ranked = sorted(
        zip(all_docs, normalized_scores),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(doc, score) for doc, score in ranked[:top_k] if score > 0]


def _hybrid_search(
    vector_store: Chroma,
    query: str,
    top_k: int,
) -> list[Document]:
    """
    混合检索：向量召回负责语义相似，BM25 负责关键词命中。

    这里使用 Reciprocal Rank 风格的名次分，避免依赖不同向量库版本的距离分数含义。
    """
    all_docs = _get_all_documents(vector_store)
    vector_docs = vector_store.similarity_search(query, k=top_k)
    bm25_hits = _bm25_search(query, all_docs, settings.bm25_top_k)

    scored_docs: dict[tuple[str, object], tuple[Document, float]] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        key = _doc_key(doc)
        score = settings.hybrid_vector_weight / rank
        scored_docs[key] = (doc, scored_docs.get(key, (doc, 0.0))[1] + score)

    for rank, (doc, bm25_score) in enumerate(bm25_hits, start=1):
        key = _doc_key(doc)
        # 同时考虑 BM25 归一化分和名次，避免低分关键词片段排得过高。
        score = settings.hybrid_bm25_weight * bm25_score / rank
        scored_docs[key] = (doc, scored_docs.get(key, (doc, 0.0))[1] + score)

    ranked_docs = sorted(scored_docs.values(), key=lambda item: item[1], reverse=True)
    return [doc for doc, _score in ranked_docs[:top_k]]


def _global_search(vector_store: Chroma) -> list[Document]:
    """全局聚合模式：读取更多文档片段，让模型从全集中抽取答案。"""
    return _get_all_documents(vector_store)[: settings.global_max_chunks]


def _dedupe_sources(docs: list[Document]) -> list[dict]:
    """按内容和页码去重，避免来源列表重复展示。"""
    sources = []
    seen = set()
    for doc in docs:
        page = doc.metadata.get("page", None)
        content = doc.page_content[:200]
        key = (content, page)
        if key in seen:
            continue
        seen.add(key)
        sources.append({"content": content, "page": page})
    return sources


def ask_question(question: str, session_id: str, top_k: int = 3):
    """
    执行带上下文的对话式 RAG。

    核心流程：
    1. 根据 session_id 读取最近几轮历史。
    2. 把“它/这个/那价格呢”等追问改写成独立检索问题。
    3. 只用改写后的本轮问题检索一次，避免重复检索历史问题。
    4. 回答时同时参考检索片段和窗口式历史。
    5. 将本轮问答写回会话历史。
    """
    # 1. 连接 Chroma 向量库；Embedding 模型通过 _build_embeddings() 复用缓存实例。
    vector_store = Chroma(
        persist_directory=settings.chroma_dir,
        embedding_function=_build_embeddings(),
    )

    # 2. 创建 LLM，并读取窗口式历史
    llm = _build_llm()
    history = get_history(session_id)

    # 3. 先做问题改写，再根据问题类型选择检索策略
    standalone_question = _rewrite_question(llm, question, history)
    is_global_query = _is_global_query(question) or _is_global_query(standalone_question)
    if is_global_query:
        docs = _global_search(vector_store)
    else:
        docs = _hybrid_search(vector_store, standalone_question, top_k)

    # 4. 生成最终答案：用检索片段回答，同时保留对话语气和上下文
    history_text = _history_to_text(history)
    context_text = _format_documents(docs)
    system_prompt = (
        "你是一个严谨的中文 RAG 问答助手。"
        "请优先依据给定文档片段回答问题；如果文档中没有答案，请明确说明没有在文档中找到依据。"
        "回答要简洁、准确，并能承接多轮对话中的指代关系。"
    )
    if is_global_query:
        system_prompt += (
            "本轮是全局汇总任务，请从所有给定片段中抽取完整列表；"
            "只要部分片段包含答案，就不要因为其他片段无关而回答没有找到。"
        )
    user_prompt = "\n".join(
        [
            "最近对话历史：",
            history_text,
            "",
            "本轮原始问题：",
            question,
            "",
            "用于检索的独立问题：",
            standalone_question,
            "",
            "检索到的文档片段：",
            context_text,
            "",
            "请回答本轮问题：",
        ]
    )
    answer = _llm_text(llm, system_prompt, user_prompt)

    # 5. 写入历史，让同一个 session_id 的下一轮可以理解“它/那/这个”
    append_turn(session_id, question, answer)

    return {
        "answer": answer,
        "sources": _dedupe_sources(docs),
        "session_id": session_id,
        "standalone_question": standalone_question,
    }
