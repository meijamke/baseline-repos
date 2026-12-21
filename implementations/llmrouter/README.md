# llmrouter 基线实现（ulab-uiuc/LLMRouter）

这是对 [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter)（MIT · 3135★ @ 2026-12-21 GitHub API；上游最后提交 2026-12-02）核心路由决策逻辑的
**纯 Python、离线可复现** 基线。上游是一个统一 LLM 路由库（16+ 路由器、RouterBench 评测、SHADOWPREFILL 等系统拿它做路由引擎）；本仓只复刻工单指定的
**两条范式**，输入「观测（query embedding）+ 候选 endpoint」→ 输出「选中的 endpoint（或排序）」，并含 **cascade 升级策略**。

> 本实现只写 `implementations/llmrouter/` 自己的目录，不改动 `README.md` / `REPOS.md` / `survey.md` / `mapping.md` 等共享文件。

## 算法要点（复刻的核心决策路径）

LLMRouter 把路由统一成「观测 → 选模型」的顺序决策。本仓复刻其中两条范式：

1. **router（学习式单跳路由）— KNN**：训练时对每条 query 取「表现最好的候选模型」作为标签
   （上游 `groupby("query")["performance"].idxmax()`），用 query embedding 拟合 KNN 分类器；推理时新 query 嵌入后取最近邻投票 → 选中模型。
   `limit` 可选输出单点或完整排序（本仓 `rank()` 返回按得分的候选排序，满足「选中的 endpoint（或排序）」）。

2. **cascade（分档升级）— Hybrid LLM**：候选 endpoint 按 size 升序排成能力链（最便宜/最弱 → 最强，对应端端 / 端边云质量-成本-延迟分档）。
   对除最强 fallback 外的每一档，学一个回归器预测「该档是否够用」，推理时**从最便宜档起沿链升级**：首个 `score >= router_threshold` 的档即选中，否则升级，最终兜底到最强档。
   三档 label 构造与上游 `HybridLLMRouter` 完全一致：`deterministic`（`1[q_i >= q_best]`）/ `probabilistic`（`sigmoid(gap/τ)`）/ `transformed`（`1[q_i >= q_best - t*]`，`t*` 最大化标签均衡）。
   链长为 2（small vs large）时，`1[q(small) >= q(large)]` 与「`score >= threshold` → small，否则 large」**精确退化为上游 `HybridLLMRouter`**。

## 输入 / 输出契约

- **输入**：`观测`（query 的 embedding 向量，上游用 Longformer 预计算，见 `query_embedding_data`）+ `候选 endpoint`（上游 `llm_data` 字典，含 `size` / `input_price` / `output_price` / `model` 等）。
- **输出**：`router` → 选中 endpoint 或排序；`cascade` → 选中档 + 逐档升级路径 + 各档「够用」置信度。

```python
from llmrouter_baseline import (
    EndpointChain, KNNRouter, CascadeRouter,
    load_llm_candidates, load_queries, load_routing_rows, build_dataset,
)

candidates = load_llm_candidates("data/llm_candidates.json")
chain = EndpointChain.from_candidates(candidates)          # 按 size 升序的升级链
queries = load_queries("data/queries.json")
rows = load_routing_rows("data/routing_train.jsonl")
train = build_dataset(queries, rows, chain)                # X / quality / best_model

# 范式一：router（KNN）—— 单跳选中或排序
knn = KNNRouter(chain, n_neighbors=5, weights="uniform", metric="cosine")
knn.fit(train.X, train.best_model)
knn.route_single(train.X[0])      # -> 选中的 endpoint
knn.rank(train.X[0])              # -> [(endpoint, score), ...] 降序

# 范式二：cascade（Hybrid LLM）—— 分档升级
cascade = CascadeRouter(chain, mode="deterministic", threshold=0.5)
cascade.fit(train.X, train.quality)
d = cascade.route(train.X[0])     # -> CascadeDecision(selected, escalation_path, scores)
print(d.selected, " -> ".join(d.escalation_path))
```

## 快速开始

```bash
cd implementations/llmrouter

python reproduce.py                     # 训练 + 存/载权重 + 路由，输出确定性 digest（离线可复跑）
python -m llmrouter_baseline            # 演示 CLI：路由测试集并打印决策
python data/generate_example_data.py    # 重新生成同一份合成数据（固定种子，字节级一致）

python -m pytest -q                     # 单测（纯 numpy + pytest，无网络）
```

## 复刻了哪些策略（1:1 对照上游）

| 概念 | 本仓模块 | 上游源码 |
|---|---|---|
| 模型 size 解析（K/M/B/T → 十亿参数） | `llmrouter_baseline/size.py::parse_size` | `llmrouter/models/largest_llm/router.py::parse_size`（`smallest_llm` 同款） |
| 候选 endpoint 数据模型 + size 升序能力链 | `llmrouter_baseline/endpoints.py` | `data/example_data/llm_candidates/default_llm.json` + `hybrid_llm/router.py::_resolve_small_large` |
| KNN 标签（每 query 取表现最好的模型） | `llmrouter_baseline/knn.py::KNNRouter.fit` | `knnrouter/router.py::__init__`（`groupby("query")["performance"].idxmax()`） |
| KNN 决策（k 近邻、uniform/distance 加权、cosine/minkowski） | `llmrouter_baseline/knn.py` | `knnrouter/router.py` + `configs/model_config_train/knnrouter.yaml`（`n_neighbors=5, weights=uniform`） |
| cascade 三档 label（deterministic/probabilistic/transformed） | `llmrouter_baseline/cascade.py::_labels` | `hybrid_llm/router.py::_create_training_dataset` / `_compute_transformed_labels` |
| cascade 阈值升级（`score >= threshold` → 该档，否则升级） | `llmrouter_baseline/cascade.py::route` | `hybrid_llm/router.py::route_single` |
| `router_tau` / `router_threshold` 默认 0.1 / 0.5 | `llmrouter_baseline/cascade.py` | `configs/model_config_train/hybrid_llm.yaml` |

## 成本 / 延迟口径（AGENTS 红线 3 / 4）

- **成本**：上游 `llm_data` 的 `input_price` / `output_price` 是「每百万 token 美元价」；模型调用成本
  `= (input_price * prompt_tokens + output_price * completion_tokens) / 1e6`，见 `llmrouter_baseline/cost.py::estimate_cost`。
  本基线路由决策本身不显式记货币成本（与上游默认 `metric.weights` 的 `performance:1, cost:0` 一致），成本在选中后按 token 记入。
- **延迟**：**上游 `llm_data` 没有 latency 字段，路由决策不显式建模延迟**（实现时已核实）。cascade 升级的延迟权衡（端端 / 端边云分档）
  需在 DeviceRouterBench 上补测延迟，本基线不臆造延迟值（红线 3）。
- **端边云适配**：本基线做「质量-成本」的模型选择；去掉成本轴即退化为「质量-延迟」端端路由（红线 4），但延迟需补测。

## Fidelity 边界（务必阅读）

本仓是「公开代码的策略复刻」，**忠实于源码，不凭空发明策略**。以下三点是复刻边界，已在代码 docstring 与本节声明：

1. **决策规则 = 忠实复刻**。上表「复刻了哪些策略」中的 size 解析、KNN 投票、cascade 三档 label 与阈值升级，是逐条对照上游源码的移植，公式与常量未改。
2. **嵌入与估计器 = 离线替身（不是上游策略的一部分）**。上游 KNN 用 sklearn `KNeighborsClassifier`、cascade 用 sklearn `MLPRegressor`，query 用 Longformer 嵌入（需下载模型）。
   本仓以纯 numpy 的 `NumpyMLPRegressor` / 内置 KNN 与 `HashingEmbedder` 作**离线替身**，仅保证同输入同输出可复现，不逐字节复刻 sklearn 的求解器 / Longformer 权重。
   生产环境应把自家 embedding（如 Longformer）喂给同一 `route`/`fit` 接口，核心决策逻辑不因嵌入来源而变。
3. **随附数据是合成示例**。`data/` 里 query 的 embedding 与 performance 是**为离线可学而造的合成数据**（三个可分的 easy/medium/hard 难度簇），
   endpoint 元数据（名称 / size / 价格）抄自上游 `default_llm.json`（MIT）。真实部署应替换为 Longformer embedding 与真实评测的 routing data。
4. **未复刻（有意为之）**：上游的 API 调用 / 数据生成流水线 / Gradio UI / ComfyUI / 多轮 / 多模态 / 个性化路由器 / RouterBench 全量评测，均不在本工单「router + cascade 双范式」范围内。

## 目录结构

```
implementations/llmrouter/
├── README.md
├── pyproject.toml                  # 打包 + pytest 配置（运行依赖仅 numpy）
├── reproduce.py                    # 复现脚本（存/载权重 + 确定性 digest）
├── requirements.txt                # 运行依赖（numpy）
├── requirements-dev.txt            # 测试依赖（pytest）
├── llmrouter_baseline/             # 纯 Python 包
│   ├── size.py                     # parse_size（忠实移植）
│   ├── endpoints.py                # CandidateEndpoint + EndpointChain（升级链）
│   ├── embedder.py                 # HashingEmbedder（离线替身）
│   ├── mlp.py                      # NumpyMLPRegressor（离线替身）
│   ├── knn.py                      # KNNRouter（router 范式）
│   ├── cascade.py                  # CascadeRouter（cascade 范式，三档 label）
│   ├── decisions.py                # RouteChoice / CascadeDecision / Embedder 协议
│   ├── cost.py                     # token 成本口径
│   ├── dataset.py                  # routing data → 稠密矩阵
│   └── __main__.py                 # 演示 CLI
├── data/                           # 合成离线示例数据 + 生成脚本
│   ├── generate_example_data.py    # 固定种子重新生成（字节级一致）
│   ├── llm_candidates.json         # 候选 endpoint（元数据抄自上游）
│   ├── queries.json                # query 文本 + 合成 embedding
│   └── routing_train.jsonl / routing_test.jsonl
└── tests/                          # pytest 单测（cascade 与 router 两条决策路径）
```
