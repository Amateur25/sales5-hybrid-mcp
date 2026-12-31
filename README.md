# sales5-hybrid MCP

销售五部产品检索 MCP 支持按型号、关键词和应用需求查找产品，结合本地向量检索与关键词匹配。

Sales5 Hybrid is an MCP server for product discovery by model, keyword or application. It combines local semantic search with keyword matching.

## 公开产品库 · Public catalog and quick start

The snapshot includes 2,404 sanitized cards covering 2,156 models and 248 series, with 1,438 specifications and 642 application records. Source lookup returns public summaries. Install dependencies, download the model once and start the offline stdio server below. Use get_hybrid_coverage to check the active snapshot.

随仓库提供 2,404 张脱敏卡片（2,156 个型号、248 个系列），含 1,438 条技术参数和 642 条应用记录。型号索引见 [models.csv](models.csv)，结构化卡片见 [products.json](config/products.json)。来源回读只提供公开摘要。引用校验针对摘要，选型请另核厂商规格和适用条件。下文原始部署规模及查询案例仅供参考。

已提供数据快照和 2,404 条 384 维向量。首次使用需下载指定模型，随后可离线查询。

~~~sh
python -m pip install -r requirements.lock.txt
python -m sales5_hybrid prepare-model --model-dir data/models/e5-small
python -m sales5_hybrid serve --index data/current --model-dir data/models/e5-small --transport stdio
~~~

## 向量检索的矩阵运算 · Matrix operations in vector search

查“测量激光波长”时，系统只需把问题编码一次。产品卡已提前编码，每张卡占矩阵 A 的一行。384 列是模型学习到的语义特征，波长范围、精度等参数仍需查阅产品规格。

For “测量激光波长” (“measure laser wavelength”), the service encodes the query once. Each row of A holds a precomputed product card embedding. Its 384 columns represent learned features. Check the product specifications for physical quantities such as wavelength range and accuracy.

[完整矩阵 · Matrix](data/current/vectors.npy) · [行号与产品 ID · Row IDs](data/current/vector_ids.json) · [元数据 · Metadata](data/current/vectors.json)

### 从文本到分数 · From text to scores

本地量化 ONNX 模型 `Xenova/multilingual-e5-small` 使用 `passage: ` 编码产品卡，使用 `query: ` 编码问题。编码器对有效词元取平均，再将向量除以自身的 L2 范数，使长度为 1。[编码实现 · Encoder](sales5_hybrid/embeddings.py)

The local quantized ONNX model uses the E5 prefixes `passage: ` for cards and `query: ` for questions. The encoder averages token vectors using the attention mask, then divides each embedding by its L2 norm to give it unit length.

$$
A_{2404\times384}\,q_{384\times1}=s_{2404\times1}
$$

$$
s_i=\sum_{j=0}^{383} A_{ij}q_j=\cos(	heta_i)
$$

将第 i 行和查询向量 q 的对应分量相乘，再把 384 个乘积相加，就得到该卡的分数。两个向量都已归一化，所以点积等于夹角的余弦。分数越高，语义越接近。NumPy 用一维数组表示 q 和 s，形状分别为 `(384,)` 和 `(2404,)`。

Multiply matching components of row i and query q, then sum all 384 products. For unit vectors, this dot product equals the cosine of the angle between them. Higher scores indicate closer semantic matches. NumPy stores q and s as one-dimensional arrays of shapes `(384,)` and `(2404,)`.

### 实测示例 · Worked example

查询向量的前四维如下。表中行号从 0 开始，按全库向量分数降序列出前三名。每个分数都使用全部 384 维。

The query starts with the four values below. The table shows the top three rows by cosine similarity across the full snapshot. Row indices start at zero. Each score uses all 384 dimensions.

~~~text
q[:4] = [0.03807648, -0.00015515, -0.02301528, -0.04775451]
~~~

| 行 Row | 产品 Product | A[i, :4] | 余弦 Cosine |
|---:|---|---|---:|
| 183 | Bristol 771B | `[0.03613309, -0.00303629, -0.02063250, -0.05007179]` | 0.902628 |
| 180 | Bristol 671A | `[0.02449033, 0.01447173, -0.03130721, -0.03364151]` | 0.897870 |
| 182 | Bristol 771A | `[0.03679656, -0.01077115, -0.02824391, -0.04430112]` | 0.897582 |

例如，行 183 的第一项为 `0.03613309 × 0.03807648 ≈ 0.001376`。加上其余 383 项得到 0.902628。这个分数衡量文本相似度，选型还要核对测量范围与精度。

For row 183, the first product contributes about 0.001376. Adding the other 383 terms gives 0.902628. This score measures text similarity. Verify the measurement range and accuracy before selecting an instrument.

### 复现计算 · Reproduce the calculation

完成上方依赖安装和模型下载后，在仓库根目录运行。不同推理环境下末位数字可能略有差异。

After installing dependencies and preparing the model above, run this from the repository root. The last digits may vary by runtime.

~~~python
from pathlib import Path
import json
import numpy as np
from sales5_hybrid.embeddings import LocalEmbedder

base = Path("data/current")
A = np.load(base / "vectors.npy", allow_pickle=False)
ids = json.loads((base / "vector_ids.json").read_text(encoding="utf-8"))
q = LocalEmbedder(Path("data/models/e5-small")).embed_query("测量激光波长")
q = q / np.linalg.norm(q)
scores = A @ q
print(A.shape, q.shape, scores.shape)
print(q[:4])
for i in np.argsort(-scores, kind="stable")[:3]:
    print(i, ids[i], A[i, :4], float(scores[i]))
~~~

### 混合排名 · Hybrid ranking

MCP 先筛选符合条件的行，再用 `self.vectors[positions] @ vector` 计算向量分数。倒数排名融合（RRF）按产品在各路结果中的名次计分，名次从 1 开始。若某产品的向量排名为 1、关键词排名为 3，两路合计贡献 `1/61 + 1/63 ≈ 0.03227`。因此最终顺序可能与上表不同。[检索实现 · Retrieval](sales5_hybrid/retrieval.py)

The MCP server scores eligible rows with the matrix product above. Reciprocal Rank Fusion (RRF) adds `1 / (60 + rank)` for each list containing the product, with ranks starting at 1. A first-place vector match and a third-place keyword match contribute about 0.03227 together. The final order can therefore differ from the vector-only table.

## 自建数据与检索说明

本地客户端使用 stdio。自建快照时请按下文准备自己的 SQLite 数据库、产品卡、向量快照和模型。将构建完成的快照目录设为 --index 的值。部署示例仅用于可选的远程接入。

~~~sh
python -m sales5_hybrid serve --index data/current --model-dir data/models/e5-small --transport stdio
~~~

在 MCP 客户端中将工作目录设为仓库根目录，命令设为虚拟环境的 Python 解释器，参数使用上面 python 后面的各项。调用 get_hybrid_coverage 核对快照。


本服务独立运行，现有 MCP 的配置、进程和客户端注册保持独立。示例运行快照位于 `data/current`，完整离线模型位于 `data/models/e5-small`。HTTP 默认仅监听 `127.0.0.1:8001`，接口为 `/mcp`。本地完成验证不代表已部署或测量任何远程服务器。

产品检索将 SQLite FTS5 排名与本地多语言 ONNX 语义向量排名进行 RRF 融合。**向量覆盖已发布产品卡，不覆盖全部原文证据片段**。原文证据保留在独立 SQLite 快照中，使用全文检索、来源 ID 与页码／工作表／幻灯片／行号读取。相似度不能证明适用性；引用、型号变体、单位、条件、未知值和 OCR 状态必须保留。

## 安装与离线构建

使用 Python 3.11+。运行数据、模型和报告全部置于已忽略的 `data/`。下列源数据库与卡片路径须替换为实际已有发布文件；构建过程只读这些输入，不需要原始文档目录。

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.venv\Scripts\python.exe -m sales5_hybrid snapshot --source-db "<已有 evidence.sqlite>" --cards "<已发布 products.json>" --output data/new-snapshot
.venv\Scripts\python.exe -m sales5_hybrid prepare-model --model-dir data/models/e5-small
.venv\Scripts\python.exe -m sales5_hybrid embed --index data/new-snapshot --model-dir data/models/e5-small
.venv\Scripts\python.exe -m sales5_hybrid verify --index data/new-snapshot --model-dir data/models/e5-small
```

`prepare-model` 是显式联网下载步骤。服务和工具请求只加载完整本地模型，不下载模型、不解析原始文档、不更新索引。快照输出目录必须不存在；重建使用新目录，先完成快照再构建向量，验证后再切换启动路径。源哈希、快照 ID、模型身份或向量文件哈希不匹配会拒绝启动。不会静默退回伪向量或纯全文检索。

## 单独启动

```powershell
# stdio：标准输出仅用于 MCP 协议，启动过程及诊断走标准错误。
.venv\Scripts\python.exe -m sales5_hybrid serve --index data/current --model-dir data/models/e5-small --transport stdio

# HTTP：先通过当前会话或密钥管理器设置随机 SALES5_HYBRID_TOKEN。
# 至少 32 个可见 ASCII 字符；不要把真实令牌写进代码、仓库或日志。
.venv\Scripts\python.exe -m sales5_hybrid serve --index data/current --model-dir data/models/e5-small --transport streamable-http --host 127.0.0.1 --port 8001
```

HTTP 客户端向 `http://127.0.0.1:8001/mcp` 发送 `Authorization: Bearer <令牌>`，使用无状态 JSON Streamable HTTP。服务用常量时间比较校验令牌，同时启用 MCP Host/Origin 防护。反向代理需显式设置 `SALES5_HYBRID_ALLOWED_HOSTS` 和 `SALES5_HYBRID_ALLOWED_ORIGINS`，值为逗号分隔的实际允许主机／来源；默认仅本机。没有 Origin 的非浏览器客户端允许访问，但仍须有效 Host 和令牌。

也可运行 `scripts/serve-stdio.ps1` 或 `scripts/serve-http.ps1`；脚本默认使用本项目 `.venv` 和 `data/`。请从项目根目录启动，或使用绝对路径。环境变量仅采用独立前缀：`SALES5_HYBRID_INDEX`、`SALES5_HYBRID_MODEL_DIR`、`SALES5_HYBRID_HOST`、`SALES5_HYBRID_PORT`、`SALES5_HYBRID_TOKEN`。

## 工具与证据边界

| 工具 | 用途 |
| --- | --- |
| `get_hybrid_coverage` | 首先检查快照、覆盖范围与提取状态 |
| `search_hybrid_products` | 产品卡混合检索，可选 `hybrid`、`lexical`、`vector` 模式 |
| `search_hybrid_applications` | 同一混合索引检索应用证据 |
| `get_hybrid_product` | 按产品 ID 读取单张已发布卡片 |
| `search_hybrid_sources` | 全量证据 SQLite 全文检索 |
| `read_hybrid_source` | 按注册来源 ID、定位符和分页读取证据 |

所有工具只读，返回 JSON。搜索 query 最长 2048 字符，结果 limit 为 1–10；原文每次读取 limit 为 1–5，响应保留继续读取信息。读取不接受任意文件路径。目录名称只是候选分组，不能据此断定品牌、产品、价格、库存或适用性。应先检查覆盖，再搜索，再读取引用上下文。

每个原文块最多返回 3000 字符。若块内 `next_char_offset` 为整数，保持同一个 `source_id`、`locator` 和块 `offset`，设置 `limit=1`，把该值作为 `char_offset` 再读，直到 `next_char_offset=null`；之后用响应 `next_offset` 读取后续块。来源提取错误、OCR 状态及原文字数随响应保留。

## 验证与部署模板

```powershell
.venv\Scripts\python.exe -m pytest -q
$env:SALES5_HYBRID_TEST_INDEX = (Resolve-Path data/current).Path
$env:SALES5_HYBRID_MODEL_DIR = (Resolve-Path data/models/e5-small).Path
.venv\Scripts\python.exe -m pytest tests/test_mcp.py tests/test_http.py -q
.venv\Scripts\python.exe -m sales5_hybrid benchmark --index data/current --model-dir data/models/e5-small --query "连续激光波长测量"
```

真实 stdio 集成测试要求上述环境变量和实际本地模型；缺少索引路径时会明确跳过。HTTP 单元集成测试使用可控嵌入边界，不能替代真实语义模型检验。benchmark 记录本地进程启动及单次检索时间，不能外推到远程并发性能。

`deploy/Dockerfile` 和 `deploy/compose.yaml` 使用独立镜像／服务／Compose 项目名 `sales5-hybrid`。专用 `Dockerfile.dockerignore` 将构建上下文限制为代码和依赖锁；原始文档、模型、证据、令牌与日志不发送给 Docker 构建。运行时通过只读 `data/` 挂载提供 `current/` 和完整 `models/e5-small/`，容器无写权限，宿主端口仍绑定本机。

```powershell
# 在项目根目录，设置令牌后：
docker compose -f deploy/compose.yaml -p sales5-hybrid up --build -d
```

使用下列命令生成新迁移目录；脚本先验证输入，再按白名单复制代码、依赖锁、说明、快照与模型，重新验证副本并写入 `bundle-manifest.json` 全文件 SHA256。输出目录必须不存在，原始文档、`.venv`、日志和真实令牌不入包。若存在已核验的模型来源记录和固定版本 README，会附入 `docs/model-license-provenance.json` 与 `docs/model-license-upstream-readme.md`；这些记录保留上游许可信息及缺失状态，不生成未经核验的模型 LICENSE。

```powershell
.venv\Scripts\python.exe scripts/package_runtime.py --output data/portable-runtime
```

目标机器重建独立环境并运行 verify/stdio/HTTP 验证后，再配置客户端。部署模板本身不代表已在远端运行。

