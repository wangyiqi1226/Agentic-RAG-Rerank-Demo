# CLAUDE.md（项目说明）

本文件为在该项目中使用 Claude Code 提供指导。

## 项目概况
Agentic-RAG-Rerank-Demo 是一个具备高级功能的 RAG（检索增强生成）系统，包括查询重写、元数据过滤、文档重排序和会话记忆管理等功能。

## 常用命令
- 运行：`python rag.py` —— 使用 BeautifulSoup 和 Readability 从 URL 提取文章的网络内容抓取器
- 运行：`python agentic_rag_rerank.py` —— 主 RAG 聊天机器人，支持 BGE 嵌入、重排序器和元数据过滤
- 安装依赖：`pip install -r requirements.txt`（或 `uv sync` 如果使用 uv）

## 架构概述

### rag.py（内容提取模块）
- 从 URL（如 quotes.toscrape.com）获取并解析网络内容
- 使用 Readability 从 HTML 中提取文章内容
- 通过去除噪声模式（广告、导航菜单等）清理文本
- 将文本分块（每块 500 字符，重叠 80 字符），使用自定义分隔符（优先中文标点）
- 创建带有元数据（源 URL、标题）的 Document 对象

关键函数：`load_web_url(url:str)` —— 返回 Document 对象列表

### agentic_rag_rerank.py（RAG 系统）
**检索层：**
- 嵌入模型：通过 HuggingFace embeddings 的 BGE-M3 模型
- 向量数据库：持久化目录中的 ChromaDB
- BM25 + CrossEncoder 重排序器实现混合搜索

**记忆层：**
- 会话式聊天记录存储在内存中（无持久化存储）
- 使用 `#filter clear` 或 `clear` 命令可重置对话状态
- 会话通过可配置的 session_id 参数标识

**元数据过滤：**
- 使用语法 `#filter source=./data/test.txt` 进行过滤查询
- 过滤器在重排序前应用于 `db.similarity_search()`
- 使用 `#filter clear` 禁用过滤功能

**查询优化：**
- DeepSeek 查询重写 LLM 将用户问题转换为易于搜索的查询
- 示例重写模板提示模型仅输出重写后的问题

## 关键目录/文件
- `./data/` —— 输入文档（txt 和 csv 文件）
- `./chroma_db_agentic/` —— ChromaDB 向量数据库持久化目录
- `models/` —— 嵌入和重排序模型缓存位置：C:\Users\24005\.cache\modelscope

## 模型配置
- 嵌入模型：BGE-M3 模型（normalize_embeddings=True）
- 重排序器：来自 BAAI 的 bge-reranker-v2-m3
- LLM：通过 api.deepseek.com 访问的 DeepSeek flash（从 DEEPSEEK_API_KEY 环境变量映射）
- HF_ENDPOINT 镜像 HuggingFace 配置以确保网络稳定性

## 常见开发任务
- 修改 `Chroma.from_documents()` 调用中的向量数据库持久化路径
- 调整 `RecursiveCharacterTextSplitter` 中的分块大小/重叠（默认：500/300）
- 通过 `HuggingFaceEmbeddings` 参数更改嵌入模型
- 在 `filtered_retriever()` 函数中添加自定义过滤器（接受 filter dict 参数）

---

Co-Authored-By: Claude Code <noreply@anthropic.com>
