"""
FastAPI 应用入口：提供 /upload 和 /ask 两个核心接口
"""
import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_oauth2_redirect_html
from fastapi.responses import HTMLResponse
from models import (
    UploadResponse,
    AskRequest,
    AskResponse,
    SourceItem,
    SessionCreateResponse,
    SessionHistoryResponse,
    HistoryMessage,
    SessionItem,
    SessionListResponse,
)
from ingest import ingest_file
from rag_chain import ask_question
from config import settings
from memory_store import (
    clear_history,
    create_session,
    get_full_history,
    list_sessions,
    session_exists,
)

app = FastAPI(
    title="基础 RAG 问答 API",
    description="上传文档后基于文档内容进行问答",
    docs_url=None,  # 使用下方自定义 Swagger，增加 session 折叠面板
)

# 允许所有来源访问（教学环境简化配置）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 确保上传和向量库目录存在
os.makedirs(settings.upload_path, exist_ok=True)
os.makedirs(settings.chroma_dir, exist_ok=True)


@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    上传 PDF 或 TXT 文档
    流程：接收文件 → 保存到本地 → 加载切分 → 向量化存入 Chroma
    """
    # 验证文件类型
    if not (file.filename.endswith(".pdf") or file.filename.endswith(".txt")):
        raise HTTPException(status_code=400, detail="仅支持 PDF 和 TXT 文件")

    # 保存上传文件（加 uuid 防止重名覆盖）
    file_path = os.path.join(settings.upload_path, f"{uuid.uuid4()}_{file.filename}")
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    # 执行文档处理流水线
    try:
        chunks = ingest_file(file_path)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")

    return UploadResponse(
        filename=file.filename,
        chunks=chunks,
        status="success",
    )


@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    基于已上传的文档内容进行多轮问答
    流程：session_id 读取历史 → 追问改写 → 向量检索 Top-K → LLM 生成答案 → 写回历史
    """
    # 如果调用方没有传 session_id，就自动创建一个，方便第一次对话直接开始。
    session_id = request.session_id or create_session()
    try:
        result = ask_question(request.question, session_id, request.top_k or settings.top_k)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"多轮对话处理失败: {str(e)}")

    return AskResponse(
        answer=result["answer"],
        sources=[SourceItem(**s) for s in result["sources"]],
        session_id=result["session_id"],
        standalone_question=result["standalone_question"],
    )


@app.post("/sessions", response_model=SessionCreateResponse)
async def new_session():
    """
    新建一个空 session。

    教学意义：先创建 session，再把 session_id 填入 /ask，就能稳定进行多轮追问。
    """
    return SessionCreateResponse(session_id=create_session())


@app.get("/sessions", response_model=SessionListResponse)
async def get_sessions():
    """查看当前内存中所有 session_id。"""
    return SessionListResponse(
        sessions=[SessionItem(**item) for item in list_sessions()]
    )


@app.get("/sessions/{session_id}/history", response_model=SessionHistoryResponse)
async def get_session_history(session_id: str):
    """
    查看某个 session 的历史消息。

    教学意义：验收“3 轮以上带指代关系的连续问答”时，
    可以用这个接口观察同一个 session_id 下是否真的写入了多轮历史。
    """
    if not session_exists(session_id):
        raise HTTPException(status_code=404, detail="session_id 不存在")

    return SessionHistoryResponse(
        session_id=session_id,
        messages=[HistoryMessage(**item) for item in get_full_history(session_id)],
    )


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    """清空某个 session，便于重新演示多轮对话。"""
    clear_history(session_id)
    return {"status": "deleted", "session_id": session_id}


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html():
    """
    自定义 Swagger 页面。

    重点：新增 session 折叠面板，并尽量把当前 session_id 自动写入 /ask 的 Edit value。
    """
    return HTMLResponse(
        """
<!DOCTYPE html>
<html>
<head>
  <link type="text/css" rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
  <title>基础 RAG 问答 API - Swagger UI</title>
  <style>
    body { margin: 0; background: #fafafa; }
    #session-helper {
      position: sticky;
      top: 0;
      z-index: 10;
      border-bottom: 1px solid #d8dde6;
      background: #ffffff;
      font-family: sans-serif;
    }
    #session-helper details { max-width: 1460px; margin: 0 auto; padding: 10px 20px; }
    #session-helper summary { cursor: pointer; font-weight: 700; }
    #session-toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin: 10px 0; }
    #active-session-id { font-family: monospace; padding: 4px 8px; background: #f1f5f9; border-radius: 4px; }
    #session-list { display: flex; flex-wrap: wrap; gap: 8px; }
    .session-button {
      border: 1px solid #a7b0c0;
      border-radius: 4px;
      background: #fff;
      cursor: pointer;
      font-family: monospace;
      padding: 5px 8px;
    }
    .session-button.active { border-color: #2563eb; background: #eff6ff; color: #1d4ed8; }
    .session-action {
      border: 1px solid #2563eb;
      border-radius: 4px;
      background: #2563eb;
      color: white;
      cursor: pointer;
      padding: 6px 10px;
    }
    #session-tip { color: #475569; font-size: 13px; }
  </style>
</head>
<body>
  <div id="session-helper">
    <details open>
      <summary>Session ID 面板</summary>
      <div id="session-toolbar">
        <button class="session-action" id="new-session-button" type="button">新建 session 并填入 /ask</button>
        <button class="session-action" id="refresh-session-button" type="button">刷新列表</button>
        <span>当前 session_id：</span>
        <span id="active-session-id">未选择</span>
      </div>
      <div id="session-list"></div>
      <div id="session-tip">提示：点击某个 session_id 会把它写入 /ask 的 Edit value；发送 /ask 时也会自动兜底写入当前 session_id。</div>
    </details>
  </div>
  <div id="swagger-ui"></div>
  <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    let activeSessionId = localStorage.getItem("rag_active_session_id") || "";
    let fillTimer = null;

    function setActiveSession(sessionId) {
      activeSessionId = sessionId;
      localStorage.setItem("rag_active_session_id", sessionId);
      document.getElementById("active-session-id").textContent = sessionId || "未选择";
      markActiveSessionButton();
      scheduleFillAskSession();
    }

    function markActiveSessionButton() {
      document.querySelectorAll(".session-button").forEach((button) => {
        button.classList.toggle("active", button.dataset.sessionId === activeSessionId);
      });
    }

    async function refreshSessions() {
      const response = await fetch("/sessions");
      const data = await response.json();
      const list = document.getElementById("session-list");
      list.innerHTML = "";
      data.sessions.forEach((session) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "session-button";
        button.dataset.sessionId = session.session_id;
        const preview = session.first_question_preview || "未提问";
        const shortId = session.session_id.slice(0, 8);
        button.textContent = `${preview} | ${shortId} (${session.turn_count}轮)`;
        button.title = `session_id：${session.session_id}\n首轮问题：${preview}\n消息数：${session.message_count}`;
        button.onclick = () => setActiveSession(session.session_id);
        list.appendChild(button);
      });
      markActiveSessionButton();
    }

    async function createAndUseSession() {
      const response = await fetch("/sessions", { method: "POST" });
      const data = await response.json();
      setActiveSession(data.session_id);
      await refreshSessions();
    }

    function setNativeValue(element, value) {
      const prototype = Object.getPrototypeOf(element);
      const descriptor = Object.getOwnPropertyDescriptor(prototype, "value");
      if (descriptor && descriptor.set) {
        descriptor.set.call(element, value);
      } else {
        element.value = value;
      }
      element.dispatchEvent(new Event("input", { bubbles: true }));
      element.dispatchEvent(new Event("change", { bubbles: true }));
    }

    function looksLikeAskBody(body) {
      return body && Object.prototype.hasOwnProperty.call(body, "question");
    }

    function fillAskSessionId() {
      if (!activeSessionId) return;

      document.querySelectorAll("textarea").forEach((textarea) => {
        const rawValue = textarea.value.trim();
        if (!rawValue.startsWith("{")) return;

        try {
          const body = JSON.parse(rawValue);
          if (!looksLikeAskBody(body)) return;
          body.session_id = activeSessionId;
          setNativeValue(textarea, JSON.stringify(body, null, 2));
        } catch (error) {
          // 用户正在编辑非完整 JSON 时不打扰。
        }
      });
    }

    function scheduleFillAskSession() {
      window.clearTimeout(fillTimer);
      fillTimer = window.setTimeout(fillAskSessionId, 250);
    }

    function injectSessionBeforeAskRequest(request) {
      const url = request.url || "";
      const isAskRequest = request.method === "POST" && url.endsWith("/ask");
      if (!isAskRequest || !activeSessionId || !request.body) return request;

      try {
        const body = JSON.parse(request.body);
        if (looksLikeAskBody(body)) {
          body.session_id = activeSessionId;
          request.body = JSON.stringify(body);
          scheduleFillAskSession();
        }
      } catch (error) {
        // 保留 Swagger 原请求，避免因为调试脚本影响接口调用。
      }
      return request;
    }

    function rememberSessionFromAskResponse(response) {
      const url = response.url || "";
      const isAskResponse = url.endsWith("/ask") && response.status === 200;
      if (!isAskResponse || !response.data) return response;

      try {
        const data = typeof response.data === "string" ? JSON.parse(response.data) : response.data;
        if (data.session_id) {
          setActiveSession(data.session_id);
          refreshSessions();
        }
      } catch (error) {
        // 如果响应不是 JSON，就保持 Swagger 默认行为。
      }
      return response;
    }

    window.onload = () => {
      document.getElementById("new-session-button").onclick = createAndUseSession;
      document.getElementById("refresh-session-button").onclick = refreshSessions;
      setActiveSession(activeSessionId);

      window.ui = SwaggerUIBundle({
        url: "/openapi.json",
        dom_id: "#swagger-ui",
        deepLinking: true,
        presets: [
          SwaggerUIBundle.presets.apis,
          SwaggerUIBundle.SwaggerUIStandalonePreset
        ],
        requestInterceptor: injectSessionBeforeAskRequest,
        responseInterceptor: rememberSessionFromAskResponse,
        onComplete: () => {
          refreshSessions();
          scheduleFillAskSession();
        },
        oauth2RedirectUrl: window.location.origin + "/docs/oauth2-redirect"
      });

      const observer = new MutationObserver(scheduleFillAskSession);
      observer.observe(document.getElementById("swagger-ui"), { childList: true, subtree: true });
    };
  </script>
</body>
</html>
        """
    )


@app.get("/docs/oauth2-redirect", include_in_schema=False)
async def swagger_ui_redirect():
    """兼容 Swagger OAuth2 redirect 页面。"""
    return get_swagger_ui_oauth2_redirect_html()


@app.get("/")
async def root():
    """服务状态检查"""
    return {"message": "RAG API 已启动，请访问 /docs 查看 Swagger 文档"}


if __name__ == "__main__":
    import uvicorn
    # 端口从配置读取，避免 8000 被占用时反复报 WinError 10048。
    uvicorn.run(app, host="0.0.0.0", port=settings.app_port)
