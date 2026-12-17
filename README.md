# LeaseQA v0.3

上传一份 PDF 后，用中文或英文提问。回答附带 PDF 物理页码和原文。请使用合成或脱敏文档，问题、最近四轮对话和选中的合同片段会发送给 Gemini。历史仅用于理解指代，不能代替合同证据。

- **共享问题规划** 由 Gemini 将当前问题和历史转为独立问题、检索词、条款范围及意图。两种模式共用条款计数、指定范围逐条摘要和澄清流程。对话每题总时限 60 秒，规划限时 15 秒。多步调用会消耗额外模型额度。
- **RAG** 使用本地多语言 MiniLM、BM25Plus 和倒数排名融合，对 ASCII 查询用英文 CrossEncoder 重排。每个查询默认取 4 段，缺少证据时补查关键词。首次使用需下载模型。服务端核对引用的文档、片段、原文和页码，无法保证所有推理正确。
- **Agent** 可多轮搜索、执行日历天加法和美元求和。工具上限默认 8 次，可在 4–12 内配置。模型循环上限为工具上限加一，规划与计算审核另计。计算检查输入出现次数，并由模型审核金额和日期的用途。
- **文档结构** 按页切分为最多 800 字符的片段，目标重叠 120 字符。识别行首数字、Section、Article、Clause 和中文第几条，跨页追踪并按编号索引。重复编号会合并，子列表、附件重新编号、复杂排版和 OCR 错误可能影响结果。计数只统计识别出的连续编号。逐条摘要每批最多 8 条，长文可能超时。
- **扫描件** 可选本地 Tesseract OCR，需安装 Tesseract 并将其加入 PATH，配置 eng 和 chi_sim 语言包。勾选后逐页识别，空结果回退到文本层。默认上限 10 MB、50 页、10 份合同，索引只保存在内存中。

## Windows PowerShell 安装与运行

需要 Python 3.11 或 3.12。`requirements.lock` 记录 Windows Python 3.11 实测环境的依赖，Python 3.12 可省略安装命令中的 `-c requirements.lock`。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -c requirements.lock -e '.[dev]'
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m pytest -q
```

在工程根目录的 `.env` 填写 `GOOGLE_API_KEY` 和可访问且支持工具调用和结构化输出的 `GEMINI_MODEL`。检查健康、加载界面和运行常规测试均无需 API Key。建议用合成合同演示，检索到的片段会发送给 Gemini。免费额度及数据处理条件见 [Gemini API 价格说明](https://ai.google.dev/gemini-api/docs/pricing)。

分别在两个位于工程根目录的 PowerShell 终端运行以下命令。后端保持单 worker，以便所有请求访问同一个内存索引。

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

```powershell
.\.venv\Scripts\python.exe -m streamlit run ui/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

在 [Streamlit](http://127.0.0.1:8501) 里选择 [合成租约 PDF](samples/synthetic_lease.pdf)，点击 **Process document** 后尝试：

| 模式 | 问题 | 预期 |
| --- | --- | --- |
| RAG | What is the monthly rent? | $900，第 1 页 |
| RAG | How many pets can I keep? | `not_found` |
| RAG | How many nights per month can overnight guests stay? | `ambiguous`，第 6 页有两条冲突规定 |
| Agent | According to the lease, what is one month's rent plus one security deposit? | $1,800.00，第 1、2 页 |
| Agent | If I give notice on 2026-12-20, what date is one lease notice period later using ordinary calendar days? | 2027-01-19，第 4 页 |

重启后端会清空索引，需重新上传。切换合同会清空历史。也可在安装 Docker 后配置 .env 并运行 `docker compose up --build`，端口和本地运行相同，二者选一。

## FastAPI

在 [Swagger](http://127.0.0.1:8000/docs) 上传合成 PDF，使用返回的 `document_id` 提问。

| 方法 | 路径 | 用途 |
| --- | --- | --- |
| GET | `/health` | 服务存活检查 |
| POST | `/documents` | multipart 上传，字段为 `file`，可加 `?ocr=true` |
| POST | `/documents/{document_id}/ask` | RAG，示例 `{"question":"再解释一下","history":[{"question":"第四条？","answer":"租户支付电费"}]}`，history 可省略 |
| POST | `/documents/{document_id}/agent` | 工具问答，共用上方请求格式 |
| DELETE | `/documents/{document_id}` | 删除内存索引 |

业务错误统一返回 `detail.code` 和 `detail.message`。常见状态码包括 404（文档已不存在）、413（文件过大）、422（输入无效或工具执行上限）、502（模型输出无法验证）、503（容量、索引或模型不可用）以及 504（模型超时）。

## 测试与评测

后端启动后运行 `python -m evals.conversation` 会用合成合同发起 7 次真实请求并删除临时索引。需配置 Gemini，会消耗额度。请人工检查答案内容，[两轮记录](evals/conversation_results.txt)包含调整前的失败结果。

运行 `python -m evals.retrieval` 可复测[检索记录](evals/retrieval_results.json)。54 个中英文问法在三份改变页序及数值的合成合同上测试，前四段命中目标页 157/162（96.9%）。每页一个片段，直接测试检索器，不含 PDF 解析、问题规划或生成。该指标不能代表真实合同的回答准确率。

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m evals.run_eval
.\.venv\Scripts\python.exe -m evals.run_eval --live --smoke
.\.venv\Scripts\python.exe -m evals.run_eval --live
```

- Pytest 使用本地合成 PDF、确定性向量、预设模型和模拟 HTTP，运行期间无需联网。
- 默认评测使用真实 MiniLM 向量与预设模型响应，覆盖 12 个 RAG 案例及 4 个 Agent 案例。输出逐题结果、页级 Recall@4、事实及冲突正确率、拒答正确率、已返回引用通过率和耗时。预设模型的结果用于验证流程。
- `--live` 显式启用 Gemini，仅发送合成合同片段。`--smoke` 在每种模式各跑一题。引用核验检查出处，事实是否完整由评测用例检查。

[Windows 本机评测记录](evals/fixture_results.json)使用真实 MiniLM 和预设模型。RAG 的页级 Recall@4 为 8/8，事实及冲突场景为 9/9，缺失依据为 3/3。Agent 的事实及计算场景为 3/3，缺失依据为 1/1。实际返回的 14 条引用均通过校验。真实 Gemini 评测可在配置模型后单独运行。

实现参考 [LangChain 结构化输出](https://docs.langchain.com/oss/python/langchain/structured-output)、[Agent 中间件](https://docs.langchain.com/oss/python/langchain/middleware/custom)和 [Gemini 集成](https://docs.langchain.com/oss/python/integrations/chat/google_generative_ai)。

