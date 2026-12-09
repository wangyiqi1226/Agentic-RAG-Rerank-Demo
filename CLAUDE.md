# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概览

LangChain Agentic RAG 的单脚本演示项目：DeepSeek 负责查询改写和回答生成，BGE-M3 负责向量化，BGE-reranker-v2-m3 负责重排，Chroma 作为本地向量库，知识库是 `data/` 下的中文语料（`.txt` 和 `.csv`）。代码注释、提示词和提交信息均使用中文。

## 运行

仓库没有测试、lint 或构建配置，也没有依赖清单（`requirements.txt`、`pyproject.toml`），依赖只安装在仓库内的 `.venv`（Python 3.14）。脚本使用相对路径（`./data`、`./chroma_db_agentic`），必须在仓库根目录执行：

```bash
.venv/Scripts/python.exe agentic_rag_rerank.py   # 主问答程序（交互式命令行）
.venv/Scripts/python.exe rag.py                  # 网页正文抽取试验
```

运行 `agentic_rag_rerank.py` 的前提：

- `DEEPSEEK_API_KEY` 需通过 `.env` 或环境变量提供（仓库中没有 `.env`）。LLM 通过 OpenAI 兼容接口调用 DeepSeek（`https://api.deepseek.com`）。
- 嵌入模型和重排模型从本机 ModelScope 缓存的绝对路径加载（`C:/Users/24005/.cache/modelscope/...`），换机器需要修改脚本中两处 `model_name`。
- 截至 2026-12-09，`.venv` 中未安装 `jieba`，而脚本里有 `import jieba`（导入后并未使用），启动时会报 `ModuleNotFoundError`。

交互指令：直接输入问题即开始问答；`clear` 清空当前会话的记忆；`#filter <键>=<值>` 设置元数据过滤；`#filter clear_filter` 取消过滤；`exit` 退出。

## 架构

### `agentic_rag_rerank.py`

除交互循环（在 `if __name__ == "__main__"` 中）外，全部逻辑都写在模块顶层，`import` 这个模块就会加载本地模型并向向量库写入数据。

**索引构建（每次启动时执行）**：`DirectoryLoader` 读取 `data/**/*.txt` 和 `data/**/*.csv`，经 `RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=300)` 分块后，由 `Chroma.from_documents` 写入 `./chroma_db_agentic`（运行时生成，未纳入版本控制）。每个片段的元数据包含 `source`（文件路径），CSV 片段还包含 `row`。

**问答链路**是一条 LCEL 链（`agentic_rag_chain`），每个问题依次经过：

1. **查询改写**（第 1 次 LLM 调用）：`rewrite_chain` 把问题改写成更适合检索的问句，结果存入 `prompt_template` 字段。
2. **检索与重排**：`filtered_retriever` 做向量检索取前 10 条（设置了 `filter` 时附带元数据过滤条件），再由 `CrossEncoderReranker` 重排并保留前 5 条。
3. **拼接上下文**：`format_with_source` 为每个片段标注来源文件后写入 `context`；没有检索结果时填入“无检索到相关文档”。
4. **生成回答**（第 2 次 LLM 调用）：`answer_prompt` 组合系统提示、会话历史、上下文和原始问题，交给 LLM 后流式输出。只有完全不存在相关线索时，模型才会回答【知识库无相关内容】。

**会话记忆**：`RunnableWithMessageHistory` 包在整个链路外层，用户的 `question` 和模型的回答会写入历史，历史再通过 `history` 字段传入提示词。会话保存在进程内的字典 `store` 中，按 `session_id` 区分（主循环固定使用 `chat001`），程序退出后即丢失。

### 需要留意的行为

- **查询改写的结果目前没有被使用。** `filtered_retriever` 读取的是原始问题 `x["question"]`，而不是改写结果 `x["prompt_template"]`；改写结果写入 `context` 后立即被 `format_with_source` 的输出覆盖。因此检索和重排实际使用的都是原始问题。
- **每次启动都会向向量库重复写入数据。** 脚本没有“加载已有向量库”的分支，而是把全部分块重新向量化，追加到 `chroma_db_agentic` 的同一个 collection 中；分块 ID 是随机生成的，所以重复运行会不断累积重复片段（截至 2026-12-09，库中 290 条记录只对应 56 个不同的片段）。
- **元数据过滤的值必须与 `source` 完全一致。** Windows 下 `source` 的实际形式是 `data\faq_rag.csv`（没有 `./` 前缀，使用反斜杠）。启动时打印的示例 `#filter source=./data/test.txt` 匹配不到任何片段，可用的写法如 `#filter source=data\faq_rag.csv`。
- **取消过滤的指令是 `#filter clear_filter`。** 启动时打印的 `#filter clear` 并不生效，输入后程序会因缺少 `=` 而报错退出。
- `base_retriever` 和 `compress`（`ContextualCompressionRetriever`）在启动时创建，但链路没有使用它们，检索只经过 `filtered_retriever`。

### LangChain 1.x 的包布局

项目基于 LangChain 1.x。`langchain` 主包只包含 agents、chat_models、tools 等新接口；旧版 `langchain` 0.x 中的组件位于 `langchain_classic`（如 `ContextualCompressionRetriever`、`CrossEncoderReranker`）和 `langchain_community`（如 `DirectoryLoader`、`CSVLoader`、`ChatMessageHistory`、`HuggingFaceCrossEncoder`）。

### `rag.py`

独立的网页正文抽取试验，尚未接入主链路。`load_web_url(url)` 用 requests 抓取网页，用 readability-lxml 提取标题和正文，经 `clean_text` 清洗并分块后，返回带有 `source`（网址）和 `title` 元数据的 `Document` 列表。
