# 带上下文的对话式检索 RAG

这是一个进阶版 RAG 问答示例：上传文档后，用户可以基于同一个 `session_id` 连续追问，系统会读取历史对话，把“它、这个、那价格呢？”这类问题改写成独立检索问题，再进行文档检索和回答。

## 核心能力

- 文档上传：支持 `.txt` 和 `.pdf`，上传后切分文本并写入 Chroma 向量库。
- 多轮对话：`/ask` 接口支持 `session_id`，同一个会话可以连续追问。
- 指代消解：先根据历史对话改写本轮问题，例如把“那它的价格呢？”改写成“iPhone 15 Pro Max 的价格是多少？”。
- 窗口式记忆：只读取最近若干条历史消息，避免把过长对话全部塞进模型上下文。
- Redis 会话存储：会话历史保存到 Redis，服务重启后仍可保留会话数据。
- 混合检索：普通问题同时使用向量检索和 BM25 关键词检索，提高关键词召回。
- 全局聚合检索：遇到“汇总、列出所有、有哪些、全部”等问题时读取更多文档片段，适合做完整列表抽取。
- 避免重复检索：每轮只用“本轮改写后的独立问题”检索，而不是反复检索全部历史问题。

## 技术栈

- FastAPI：提供接口服务和 Swagger 调试页面。
- DeepSeek API：作为默认大模型接口。
- LangChain：组织 LLM、Embedding、向量检索流程。
- Chroma：保存文档向量。
- BM25：补充关键词检索，解决“轿车品牌”这类关键词召回问题。
- Redis：保存多轮会话历史。
- HuggingFace Embedding：默认使用 `shibing624/text2vec-base-chinese`。

## 环境配置

默认在 WSL 中运行项目和 Redis。

项目代码目录：

```bash
/mnt/d/LLM/Contextualized_conversational_retrieval/code
```

默认 WSL 虚拟环境：

```bash
source /mnt/d/C/python/new_python/.venv/Scripts/activate
```

Windows 虚拟环境只作为备用：

```powershell
D:\C\python\new_python\.venv
```

`.env` 关键配置：

```env
LLM_API_KEY=你的 DeepSeek API Key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat

REDIS_URL=redis://localhost:6379/0
REDIS_KEY_PREFIX=rag
REDIS_SOCKET_TIMEOUT=3

TOP_K=3
BM25_TOP_K=8
HYBRID_VECTOR_WEIGHT=0.6
HYBRID_BM25_WEIGHT=0.4
GLOBAL_MAX_CHUNKS=80

MEMORY_WINDOW_MESSAGES=6
MEMORY_MAX_MESSAGES=20
```

说明：当前项目强制使用 Redis。如果 Redis 没有启动，服务会直接报错，不会回退到内存存储。

## 启动步骤

1. 在 WSL 中启动 Redis 服务，确认能连接：

```bash
sudo service redis-server start
redis-cli ping
```

输出 `PONG` 表示 Redis 服务端可用。

2. 激活 WSL 虚拟环境并安装依赖：

```bash
source /mnt/d/C/python/new_python/.venv/Scripts/activate
cd /mnt/d/LLM/Contextualized_conversational_retrieval/code
python -m pip install -r requirements.txt
```

3. 在 WSL 中验证 Python 能连接 Redis：

```bash
python -c "import redis; print(redis.Redis.from_url('redis://localhost:6379/0').ping())"
```

输出 `True` 表示 Python Redis 客户端连接正常。

4. 启动 API 服务：

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8001
```

5. 打开 Swagger：

```text
http://127.0.0.1:8001/docs
```

Windows 备用启动方式：

```powershell
cd D:\LLM\Contextualized_conversational_retrieval\code
D:\C\python\new_python\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8001
```

## 接口说明

- `POST /upload`：上传 `.txt` 或 `.pdf` 文档，并写入向量库。
- `POST /sessions`：创建一个新的 `session_id`。
- `GET /sessions`：查看当前 Redis 中保存的会话列表。
- `GET /sessions/{session_id}/history`：查看某个会话的历史消息。
- `DELETE /sessions/{session_id}`：删除某个会话历史。
- `POST /ask`：基于文档和会话历史进行问答。

`/ask` 请求示例：

```json
{
  "question": "那它的价格呢？",
  "session_id": "上一步创建或返回的 session_id",
  "top_k": 3
}
```

## 验收示例

### 多轮追问验收

上传包含以下内容的测试文档后，使用同一个 `session_id` 连续提问：

```text
iPhone 15 Pro Max搭载A17 Pro芯片，采用3nm工艺，售价9999元起。
iPhone 15 Pro搭载A17 Pro芯片，采用3nm工艺，售价7999元起。
```

推荐三轮问题：

1. `iPhone 15 Pro Max 有什么特点？`
2. `那它的价格呢？`
3. `这个芯片采用什么工艺？`

验收重点：

- 第 2 轮里的“它”应指向 `iPhone 15 Pro Max`。
- 第 3 轮里的“这个芯片”应指向 `A17 Pro`。
- `/ask` 响应中的 `standalone_question` 应展示改写后的独立检索问题。
- `/sessions/{session_id}/history` 应能看到同一个会话下保存了 3 轮问答，共 6 条消息。

### 全局汇总验收

上传包含以下内容的测试文档：

```text
人工智能（Artificial Intelligence）是计算机科学的一个分支，致力于创造能够执行通常需要人类智能的任务的机器。
人工智能的核心技术包括机器学习、深度学习、自然语言处理和计算机视觉。
Python是目前人工智能领域最流行的编程语言，拥有TensorFlow、PyTorch等丰富生态。

特斯拉Model 3是一款纯电动轿车，续航里程约556公里，售价23.19万元起。
比亚迪汉EV是比亚迪旗下的旗舰纯电轿车，续航里程715公里，售价20.98万元起。
蔚来ET5是蔚来汽车的中型智能电动轿车，续航里程560公里，采用换电模式。

iPhone 15 Pro Max搭载A17 Pro芯片，采用3nm工艺，售价9999元起。
iPhone 15 Pro搭载A17 Pro芯片，采用3nm工艺，售价7999元起。
```

提问：

```text
汇总文本中提到的所有轿车品牌
```

期望答案应包含：

```text
特斯拉、比亚迪、蔚来
```

教学重点：这类问题不是找一个最相似片段，而是从多个片段里抽取完整列表，所以会自动进入“全局聚合检索”模式。

## Redis 存储设计

Redis key 默认带 `rag` 前缀：

- `rag:sessions`：保存所有 `session_id`。
- `rag:session:{session_id}:messages`：保存某个会话的消息列表。
- `rag:session:first_questions`：保存每个会话的首轮问题预览。

每条消息保存为 JSON：

```json
{"role": "user", "content": "那它的价格呢？"}
```

教学理解：Redis 负责“记住上一轮聊了什么”，Chroma 负责“从文档里找依据”，DeepSeek 负责“根据历史和文档生成答案”。
