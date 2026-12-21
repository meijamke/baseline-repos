# semantic-router（aurelio-labs/semantic-router）基线实现

本目录是对 [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router)
（MIT · 4092★ @ 2026-12-21 GitHub API；上游最后提交 2026-12-08）核心路由算法的
**自包含、离线可复现的 Python 基线**。上游语义路由事实标准库之一，核心范式为
「embedding 相似度 + 阈值 / 动态阈值」。

> 本实现只写 `implementations/semantic-router/` 自己的目录，不改动
> `README.md` / `REPOS.md` / `survey.md` / `mapping.md` 等共享文件。

## 算法要点（复刻的核心决策路径）

1. **编码**：把「观测 utterance/query」与每个 route 的若干条示例 utterance 映射到同一向量空间。
2. **评分**：query 向量与某个 route 的全部示例 utterance 计算 **cosine 相似度**，取
   `top_k` 个最高分，按 `aggregation`（`mean` / `max` / `sum`）聚合为该 route 的得分。
3. **阈值**：route 得分达到阈值即「命中」，未命中则为 `None`（不路由）。阈值优先级从高到低：
   1. 本次调用传入的 `threshold`；
   2. route 显式的 `Route.threshold`；
   3. 动态阈值（仅当 `dynamic_threshold=True`）或全局 `score_threshold`。
4. **输出**：命中 route 按得分降序排，取前 `limit` 个（`limit=1` 返回单个选中 endpoint，`limit=None` 返回完整排序）。

两条阈值路径（验收要求的「固定阈值 / 动态阈值」）：

- **固定阈值**（默认 `dynamic_threshold=False`）：无显式阈值的 route 统一用 `score_threshold`。
- **动态阈值**（`dynamic_threshold=True`）：无显式阈值的 route 用自身示例 utterance 的
  **自相似度** 自动定阈：`threshold = mean(两两 cosine) - dynamic_margin * std(两两 cosine)`，
  截断到 `[0, 0.999]`。示例紧凑（mean 高、方差小）的 route 阈值更高、更「难进」；示例分散的
  route 阈值更低、更「易进」。只有一条示例的 route 无法估自相似度，回退到 `score_threshold`。

## Fidelity 依据（上游源码引用）

本实现复刻上游核心路由算法的行为，非官方库本体。上游锁定提交（与本 README
「上游最后提交 2026-12-08」一致）：

- commit：`ec0bc63c5e295babf3bed6b627098b25fb6ef0d5`
  （`chore: release 1.4.0 (#886)`，2026-12-08）
- 仓库：https://github.com/aurelio-labs/semantic-router

各决策路径的上游出处（行号相对上述提交）：

| 本基线决策路径 | 上游源码文件 | 行号 |
| --- | --- | --- |
| 编码：query / 示例 utterance → 同一向量空间 | `semantic_router/routers/indexed.py` | `206-228`（utterance）、`428-452`（query） |
| 评分：cosine 相似度 | `semantic_router/linear.py`（`similarity_matrix`） | `7-19` |
| 评分：取 `top_k` 个最高分 | `semantic_router/linear.py`（`top_scores`） | `22-39` |
| 评分：`aggregation`（`mean`/`max`/`sum`） | `semantic_router/routers/indexed.py`（`_AGG`） | `33-38`，应用 `394-397` |
| 阈值优先级：调用级 → route 级 → 全局级 | `semantic_router/routers/base.py`（`_bar`/`_choose`） | `147-152`、`162-184` |
| route 显式阈值字段 | `semantic_router/route.py`（`Route`） | `24-28` |
| 输出：`RouteChoice` / `MatchedUtterance` | `semantic_router/schema.py` | `43-86` |

命名对齐：上游在 v1-routers 重构（PR #717，2026-10-15 合入，合并提交 `dad02dea5e9d`）后，
把 `SemanticRouter` / `score_threshold` / `Route.threshold` 分别更名 `IndexedRouter` /
`confidence_threshold` / `Route.confidence_threshold`；本基线沿用重构前的命名与接口含义。

动态阈值（`threshold = mean(两两 cosine) − dynamic_margin · std(两两 cosine)`，截断 `[0, 0.999]`，
单条示例回退 `score_threshold`）对应重构前 0.x 版 `SemanticRouter._get_dynamic_threshold`；
`dynamic_threshold` / `dynamic_margin` 在 v1-routers 重构中随旧 API 移除，锁定提交 `ec0bc63…`（1.4.0）
已不含该路径（0.x 线止于 0.3.0，`_get_dynamic_threshold` 的 0.x 精确文件行号待核实）。

## 输入 / 输出契约

- **输入**：`观测（query/utterance）` + `候选 endpoint（route：name + 若干示例 utterance + endpoint）`。
- **输出**：`选中的 endpoint`（`RouteChoice.endpoint`）或 `排序`（`route(limit=None)` / `rank()`）。

```python
from semantic_router_baseline import HashingEmbedder, Route, SemanticRouter

routes = [
    Route(name="refund",  endpoint="refund-service",
          utterances=["I want a refund", "give me my money back"]),
    Route(name="shipping", endpoint="shipping-service",
          utterances=["where is my package", "track my order"]),
]
router = SemanticRouter(routes, HashingEmbedder(), score_threshold=0.2)

choice = router.route("Can I get a refund?")     # -> refund-service
ranking = router.rank("track my order")           # -> [("shipping", s1), ("refund", s2)]
```

## 离线可复现与依赖

- **默认编码器 `HashingEmbedder`** 为纯 `numpy` 的确定性特征哈希（词元 + 字符 n-gram，
  `blake2b` 固定种子 + L2 归一），**不联网、不下模型、无付费 API、无真机**，跨进程/跨机器逐位一致。
- 运行时依赖仅 `numpy`（见 `requirements.txt`）。
- 可选「本地 embedding 模型缓存」路径：`SentenceTransformerEmbedder`（对应上游 `[local]` extra），
  首次下载后本地缓存、之后离线；安装见 `requirements-local.txt`。测试套件不依赖它。
- 阈值是**编码器尺度相关**的超参：sentence-transformer 的 cosine 通常在 0.3–0.9，而 token 重叠型
  hashing 编码器的 cosine 尺度更压缩，故需按所用编码器调 `score_threshold`（上游同理）。

## 运行

```bash
# 交互式 demo：打印得分排序 + 选中 endpoint
python -m semantic_router_baseline "Can I get a refund for my broken order?"
python -m semantic_router_baseline --dynamic "track my order"   # 动态阈值路径

# 单测（24 项，覆盖固定阈值路由与动态阈值决策）
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

## 成本 / 延迟口径（AGENTS 红线 3 / 4）

- **成本**：本基线无显式货币成本轴（与上游一致）；候选 endpoint 的成本需由调用方在
  `Route.metadata` / 路由后处理中自行记账。
- **延迟**：`latency = embedding 推理 + 阈值比较`；本基线尚未在 DeviceRouterBench 上测延迟，
  cost/latency 轴口径与端边云适配需在 DeviceRouterBench 补测（红线 4）。
- 能做端边云（质量-成本-延迟）时去掉成本轴自动适配端端（质量-延迟）。

## 目录结构

```
implementations/semantic-router/
├── semantic_router_baseline/   # 纯 Python 包
│   ├── route.py                # Route（示例 utterance -> endpoint）
│   ├── encoder.py              # HashingEmbedder（离线默认）+ 可选 sentence-transformer
│   ├── router.py               # SemanticRouter（评分 + 固定/动态阈值 + 排序）
│   ├── choices.py              # RouteChoice / MatchedUtterance
│   └── __main__.py             # demo CLI
├── tests/                      # pytest 单测（阈值路由 + 动态阈值决策）
├── requirements.txt            # 运行时依赖（numpy）
├── requirements-local.txt      # 可选：sentence-transformers（本地模型缓存）
├── requirements-dev.txt        # 可选：pytest
└── pyproject.toml              # pytest 配置
```