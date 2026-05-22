"""
Redis 会话记忆存储。

教学说明：
- Redis 是独立进程，FastAPI 重启后历史仍然可以保留，适合演示“有状态会话”。
- 每个 session 的消息存入 Redis List，便于按时间顺序追加和截断。
- session_id 集合、首轮问题预览分别存入 Redis Set/Hash，便于 Swagger 面板列出会话。
- 本项目按要求强制依赖 Redis：Redis 没启动时直接报错，不做内存回退。
"""
import json
from typing import List
import uuid

import redis
from redis.exceptions import RedisError

from config import settings


def _key(name: str) -> str:
    """统一生成 Redis key，避免不同项目共用 Redis 时互相污染。"""
    return f"{settings.redis_key_prefix}:{name}"


def _session_messages_key(session_id: str) -> str:
    """某个 session 的消息列表 key。"""
    return _key(f"session:{session_id}:messages")


_SESSIONS_KEY = _key("sessions")
_FIRST_QUESTIONS_KEY = _key("session:first_questions")


def _build_redis_client() -> redis.Redis:
    """
    创建 Redis 客户端并立即 ping。

    强制 Redis 的好处是错误暴露得早：如果 Redis 未启动，服务启动阶段就能发现，
    不会在课堂演示到一半才发现历史没有真正落到 Redis。
    """
    client = redis.Redis.from_url(
        settings.redis_url,
        decode_responses=True,  # 直接返回 str，省去 bytes 解码，中文也更直观。
        socket_timeout=settings.redis_socket_timeout,
        socket_connect_timeout=settings.redis_socket_timeout,
    )
    try:
        client.ping()
    except RedisError as exc:
        raise RuntimeError(
            "Redis 连接失败：请先启动 Redis，或在 .env 中检查 REDIS_URL。"
        ) from exc
    return client


_REDIS = _build_redis_client()


def _encode_message(role: str, content: str) -> str:
    """把消息序列化为 JSON 字符串，便于存入 Redis List。"""
    return json.dumps({"role": role, "content": content}, ensure_ascii=False)


def _decode_message(raw_message: str) -> dict:
    """把 Redis 中的 JSON 字符串还原为消息字典。"""
    return json.loads(raw_message)


def _read_messages(session_id: str, start: int, end: int) -> List[dict]:
    """从 Redis List 读取消息，并统一反序列化。"""
    raw_messages = _REDIS.lrange(_session_messages_key(session_id), start, end)
    return [_decode_message(item) for item in raw_messages]


def create_session() -> str:
    """
    新建一个空会话，并返回真实 session_id。

    这样 Swagger 或前端可以先拿到 session_id，再把它填进 /ask 请求体。
    """
    session_id = str(uuid.uuid4())
    # 空 session 也要写入集合，否则 /sessions 看不到刚创建但尚未提问的会话。
    _REDIS.sadd(_SESSIONS_KEY, session_id)
    return session_id


def _get_first_question(session_id: str, history: List[dict]) -> str:
    """读取首轮用户问题；兼容旧会话中尚未写入映射的情况。"""
    first_question = _REDIS.hget(_FIRST_QUESTIONS_KEY, session_id)
    if first_question:
        return first_question

    for item in history:
        if item["role"] == "user":
            return item["content"]
    return ""


def list_sessions() -> List[dict]:
    """列出 Redis 中保存的所有 session，便于教学观察和调试。"""
    sessions = []
    for session_id in sorted(_REDIS.smembers(_SESSIONS_KEY)):
        history = get_full_history(session_id)
        first_question = _get_first_question(session_id, history)
        sessions.append(
            {
                "session_id": session_id,
                "first_question_preview": first_question[:15],
                "message_count": len(history),
                "turn_count": len(history) // 2,
            }
        )
    return sessions


def session_exists(session_id: str) -> bool:
    """判断 session 是否存在；空会话也算存在。"""
    return bool(_REDIS.sismember(_SESSIONS_KEY, session_id))


def get_history(session_id: str, max_messages: int | None = None) -> List[dict]:
    """
    读取某个会话的最近消息。

    max_messages=6 表示最近 3 轮 user+assistant 对话，属于“窗口式记忆”。
    """
    if max_messages is None:
        max_messages = settings.memory_window_messages
    if max_messages <= 0:
        return []
    # Redis LRANGE 的 end 是闭区间；-1 表示列表末尾。
    return _read_messages(session_id, -max_messages, -1)


def get_full_history(session_id: str) -> List[dict]:
    """读取当前保留的完整历史，主要用于教学调试接口。"""
    return _read_messages(session_id, 0, -1)


def append_turn(
    session_id: str,
    question: str,
    answer: str,
    max_messages: int | None = None,
) -> None:
    """
    写入一轮问答，并限制总历史长度。

    max_messages 用来防止内存无限增长；真实业务可设置过期时间或落 Redis。
    """
    if max_messages is None:
        max_messages = settings.memory_max_messages
    messages_key = _session_messages_key(session_id)
    pipe = _REDIS.pipeline()
    pipe.sadd(_SESSIONS_KEY, session_id)
    # HSETNX 只在首轮写入，后续追问不会覆盖会话列表中的首问预览。
    pipe.hsetnx(_FIRST_QUESTIONS_KEY, session_id, question)
    pipe.rpush(
        messages_key,
        _encode_message("user", question),
        _encode_message("assistant", answer),
    )
    pipe.ltrim(messages_key, -max_messages, -1)
    pipe.execute()


def clear_history(session_id: str) -> None:
    """清空某个会话，便于调试或重新开始对话。"""
    pipe = _REDIS.pipeline()
    pipe.delete(_session_messages_key(session_id))
    pipe.srem(_SESSIONS_KEY, session_id)
    pipe.hdel(_FIRST_QUESTIONS_KEY, session_id)
    pipe.execute()
