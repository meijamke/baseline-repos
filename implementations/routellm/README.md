# RouteLLM（lm-sys/RouteLLM）基线实现

本目录是对 [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM)
（Apache-2.0 · 5796★ @ 2026-12-21 GitHub API；上游最后提交 2024-08-10，已停更）
核心路由算法的 **自包含、离线可复现的 Python 基线**。上游是「学习式路由」奠基方向，
范式为「偏好标注 + 数据增强 → 训练 strong/weak 二选一路由器 → 用 cost threshold 在
强/弱模型间权衡，得到成本-质量帕累托前沿」。

> 本实现只写 `implementations/routellm/` 自己的目录，不改动
> `README.md` / `REPOS.md` / `survey.md` / `mapping.md` 等共享文件。

## 算法要点（复刻的核心决策路径）

所有路由器把一次「观测（prompt/query）」归约成**一个标量 `strong_win_rate ∈ [0, 1]`**
（强模型在该观测上胜过弱模型的概率），随后由 **cost threshold** 决定是否值得付强模型的价：

```
p = router.strong_win_rate(observation)
selected = strong if p >= threshold else weak
```

三种学习式路由器（对应上游 `routellm/routers/`）：

1. **矩阵分解（MF）** `MatrixFactorizationRouter`：`score(model) = classifier(normalize(P[model]) ⊙ proj(embedding))`，
   `strong_win_rate = sigmoid(score(strong) − score(weak))`。训练时用 pairwise BCE
   偏好标注拟合 `P / proj / classifier` 三个参数。
2. **BERT 分类器** `BertRouter`：3 路 softmax 头（strong wins / tie / weak wins），
   `strong_win_rate = P(strong) + 0.5·P(tie)`（把 tie 概率对半折进胜负，即上游的
   `1 − sum(softmax(logits)[-2:])`）。
3. **相似度加权（similarity-weighted）** `SimilarityWeightedRouter`：把 query embedding
   与 Arena 每条 battle 的 prompt embedding 做 cosine 相似度，按
   `weight = 10 · 10^(sim / max_sim)` 加权重跑 Elo（logistic Bradley-Terry，含 tie），
   再用 `(1 + 10^(ΔElo/400))⁻¹` 读出 strong/weak 胜率；Arena 先按 Elo 做方差最小化
   DP 分 tier。

**cost threshold / 帕累托前沿**：`calibrate_threshold` 用 `1 − strong_model_pct` 分位数
把「多少比例调用走强模型」标定成阈值；`cost_quality_curve` 扫阈值 0→1，逐点算
期望货币成本与质量（有标注时按「选中模型是否正确」算准确率，否则按强模型胜率），
保留非支配点作为成本-质量前沿。

## Fidelity 依据（上游源码引用）

本实现复刻上游核心决策，非官方库本体。上游锁定提交：

- commit：`0b64fdafe049e596a3f5657c219329f24af24198`
  （`create /health endpoint for health checks`，2024-08-09）
- 仓库：https://github.com/lm-sys/RouteLLM

| 本基线决策路径 | 上游源码文件（相对上述提交） | 行号 |
| --- | --- | --- |
| 路由契约：`calculate_strong_win_rate >= threshold` → strong else weak | `routellm/routers/routers.py` | `37-45` |
| MF：`sigmoid(score(a) − score(b))`，`classifier(normalize(P) ⊙ proj(e))` | `routellm/routers/matrix_factorization/model.py` | `106-126` |
| MF 训练：pairwise BCE，tie 被过滤、prompt 加噪 | `routellm/routers/matrix_factorization/train_matrix_factorization.py` | `84-101`、`220-224` |
| BERT：3 路 softmax，`1 − sum(softmax(logits)[-2:])` | `routellm/routers/routers.py` | `117-130` |
| SW：cosine 相似度 + `10 * 10**(sim/max_sim)` 权重 | `routellm/routers/routers.py` | `173-195` |
| SW：Elo MLE（Bradley-Terry + tie 对半、`400/10/1000` 口径） | `routellm/routers/similarity_weighted/utils.py` | `54-90` |
| SW：Elo → tier 的方差最小化 DP | `routellm/routers/similarity_weighted/utils.py` | `14-51` |
| 阈值标定：`quantile(win_rates, 1 − strong_model_pct)` | `routellm/calibrate_threshold.py` | `50-58` |
| 阈值合法性：`0 <= threshold <= 1` 校验 | `routellm/controller.py` | `79-91` |

## 输入 / 输出契约

- **输入**：`观测（prompt/query，可选 BERT embedding 向量）` + `候选 endpoint（强/弱模型，各带 cost）`。
- **输出**：`选中的 endpoint`（或 `ranking`：`[(strong, p), (weak, 1−p)]`）。

```python
from routellm_baseline import (
    Candidate, ModelPair, HashingEmbedder,
    fit_default_mf, fit_default_bert, fit_default_sw, route,
)

candidates = [
    Candidate(name="gpt-4-1106-preview", endpoint="strong-api", cost=1.0),
    Candidate(name="mixtral-8x7b-instruct-v0.1", endpoint="weak-api", cost=0.05),
]
embedder = HashingEmbedder()
for router in (fit_default_mf(embedder), fit_default_bert(embedder), fit_default_sw(embedder)):
    decision = route(
        router,
        "prove the fundamental theorem of calculus",
        candidates,
        strong="gpt-4-1106-preview",
        weak="mixtral-8x7b-instruct-v0.1",
        threshold=0.5,
    )
    print(decision.selected, decision.endpoint, decision.strong_win_rate)  # -> strong-api …
```

## 离线可复现与依赖

- **默认编码器 `HashingEmbedder`** 为纯 `numpy` 的确定性特征哈希（词元 + 字符 n-gram，
  `blake2b` 固定种子 + L2 归一），**不联网、不下模型、无付费 API、无真机**，跨进程逐位一致。
- 运行时依赖仅 `numpy`（见 `requirements.txt`）。
- 三个路由器的离线「权重」来自**内置确定性种子语料**：MF/BERT 在它上面纯 NumPy 拟合
  （无 torch/sklearn），SW 的 Arena 也是内置合成 battle（Elo/tier 由 `_solver.py` 纯 NumPy
  计算）。上游那些「付费/联网只跑一次」的步骤（OpenAI `text-embedding-3-small` 嵌入、
  HuggingFace 权重/数据下载）被替换为离线等价物，接口位置保持一致。
- **复现脚本**：`train_mf` / `train_bert` 可对任意 `ModelBattle` 列表重跑并得到逐位一致的
  参数；`MatrixFactorizationRouter.save/load` 提供 JSON 权重/阈值加载路径。
- 可选「本地 embedding 模型缓存」路径：`LocalModelEmbedder`（对应 `requirements-local.txt`），
  首次下载后本地缓存、之后离线。测试套件不依赖它。

> 说明：内置种子语料很小（便于离线演示与单测），默认 MF 路由器本质是对该语料的
> purpose-trained 模型，**不构成对任意自然语言输入的泛化承诺**。真实部署应像上游那样用
> 大规模偏好标注训练，或加载 `routellm/mf_gpt4_augmented` 等公开权重；本基线演示的是
> 「加载权重/阈值 → 决策」的完整可复现链路。

## 运行

```bash
# 交互式 demo：打印三种路由器的 strong_win_rate + 选中 endpoint + 成本-质量前沿
python -m routellm_baseline
python -m routellm_baseline --threshold 0.7 "solve a nonlinear integral"

# 单测（16 项，覆盖 MF/BERT/相似度三种路由决策 + cost threshold 切分/帕累托）
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

## 成本 / 延迟口径（AGENTS 红线 3 / 4）

- **成本**：货币口径，即强/弱模型每次调用的价格（`Candidate.cost`），**不含 latency**
  （与上游一致）。
- **延迟**：本基线尚未在 DeviceRouterBench 上测 latency；只做「质量-成本」时，端端
  （质量-延迟）与端边云（质量-成本-延迟）两条前沿都不直接适配，需在 DeviceRouterBench
  补测 latency 轴（红线 4）。去掉成本轴即可自动适配端端（质量-延迟）。
- 作「成本-质量」帕累托 baseline 时，观测（prompt embedding）+ 候选 endpoint（成本标注）
  喂入，strong/weak 选择映射到两个候选 endpoint，按 cost 轴入图。

## 目录结构

```
implementations/routellm/
├── routellm_baseline/          # 纯 Python 包（仅 numpy 运行时依赖）
│   ├── encoding.py             # HashingEmbedder（离线默认）+ 可选本地模型
│   ├── types.py                # Candidate / ModelPair / RoutingDecision
│   ├── router.py               # Router 契约 + cost-threshold 路由入口
│   ├── matrix_factorization.py # MF 路由器 + 纯 NumPy 训练/权重存取
│   ├── bert.py                 # BERT 3 路 softmax 头 + 纯 NumPy 训练
│   ├── similarity_weighted.py  # 相似度加权 Elo + tier DP
│   ├── threshold.py            # 阈值标定 + 成本-质量帕累托曲线
│   ├── data.py                 # 内置确定性种子语料 / 合成 Arena
│   ├── _solver.py              # 纯 NumPy logistic 求解器
│   └── __main__.py             # demo CLI
├── tests/                      # pytest 单测（三种路由决策 + cost threshold）
├── requirements.txt            # numpy
├── requirements-local.txt      # 可选：sentence-transformers（本地模型缓存）
├── requirements-dev.txt        # 可选：pytest
└── pyproject.toml              # pytest 配置
```
