"""
请求和响应的 Pydantic 模型定义
"""
from pydantic import BaseModel
from typing import List, Optional


class UploadResponse(BaseModel):
    """上传文件的响应模型"""
    filename: str       # 原始文件名
    chunks: int         # 切分后的文本块数量
    status: str         # 处理状态


class AskRequest(BaseModel):
    """提问请求模型"""
    question: str                       # 用户问题
    session_id: Optional[str] = None     # 会话 ID；同一个 ID 可连续追问
    top_k: Optional[int] = 3            # 检索返回的文本块数量


class SourceItem(BaseModel):
    """答案来源片段"""
    content: str                        # 来源文本内容（前200字）
    page: Optional[int] = None          # 来源页码（PDF 特有）


class AskResponse(BaseModel):
    """提问响应模型"""
    answer: str                         # LLM 生成的答案
    sources: List[SourceItem]           # 检索到的原文片段
    session_id: str                      # 本次会话 ID，下一轮追问继续传它
    standalone_question: str             # 改写后的独立检索问题，便于教学观察


class SessionItem(BaseModel):
    """会话列表中的单个会话信息"""
    session_id: str                      # 会话 ID
    first_question_preview: str          # 首轮问题前 15 个字符
    message_count: int                   # 已保存的消息数
    turn_count: int                      # 已完成的问答轮数


class SessionListResponse(BaseModel):
    """所有会话 ID 的响应模型"""
    sessions: List[SessionItem]


class SessionCreateResponse(BaseModel):
    """新建会话的响应模型"""
    session_id: str


class HistoryMessage(BaseModel):
    """会话历史中的单条消息"""
    role: str                            # user 或 assistant
    content: str                         # 消息正文


class SessionHistoryResponse(BaseModel):
    """查看某个 session 的历史，便于验收多轮追问"""
    session_id: str
    messages: List[HistoryMessage]
