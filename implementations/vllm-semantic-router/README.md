# vllm-semantic-router（vllm-project/semantic-router）基线实现

本目录是对 [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router)
（Apache-2.0 · 6819★ @ 2026-12-21 GitHub API；上游最后提交 2026-12-21）核心路由算法的
**自包含、离线可复现的 Python 基线**。上游是 vLLM 团队「开源可编程的模型与算力决策层
（decision layer）」，对进入 vLLM 栈的请求按语义/策略路由到不同模型/专家，兼守卫与
推理分发；本基线忠实复刻其**可编程决策层 + 路由信号抽象**的接口设计与核心决策策略，
不照搬 Go 服务本体。

> 本实现只写 `implementations/vllm-semantic-router/` 自己的目录，不改动
> `README.md` / `REPOS.md` / `survey.md` / `mapping.md` 等共享文件。

**所依据的 commit SHA：`d4ff85168b96634507330dc241bc424283b89361`**（`main` 分支 HEAD，
2026-12-21）。下文所有「源码引用」均指该 commit。

## 算法要点（复刻的核心决策路径）

一次请求的路由决策由三层组成，输入「观测（query + 匹配信号）+ 候选 endpoint」，
输出「选中的 endpoint（或排序）」：

1. **路由信号（signal abstraction）**：把请求观测映射为一组匹配信号
   （`keyword` / `domain` / `safety` / `jailbreak` / `complexity` / `turn_relation`
   等，见 `signals.py`）。只有 `systemone` / `domain` / `safety` / `jailbreak` /
   `complexity` / `turn_relation` 上报「可比的概率分数」，其余信号是**策略门**（只做
   资格判定、不参与打分）——忠实于 `pkg/config/signal_score_kind.go` L20-36。
2. **可编程决策（decision layer）**：每个 `Decision` 是一条三值布尔规则树
   （`AND` / `OR` / `NOT`，叶子是「信号名 + 可选数值谓词」），在信号上求值；多个命中
   决策按 `tier`（硬优先）→ catch-all 靠后 → `strategy`（`priority` / `confidence`）
   选出最优。忠实于 `pkg/decision/engine.go` L314-811、`engine_unknown.go` L27-48、
   `selection.go` L25-125。
3. **endpoint 选择（selection）**：命中的决策给出候选 `ModelRef`（model@device），由
   选择器挑出一个 endpoint：
   - **static**：候选默认 1.0 分，被 `category → model → score` 命中时用配置分
     （`pkg/selection/static.go` L102-165）；
   - **random**：等概率均匀抽选，每个候选得 `1/n`（`random.go` L32-57）；
   - **multi_factor**：把 **quality / latency / cost / load** 四路信号按
     **weighted / lexicographic / utility** 三种目标比较，可选硬性 SLO 天花板与
     quality 证据策略（`multi_factor.go`、`multi_factor_objective.go`）。

multi_factor 的三种目标（忠实于 `multi_factor_objective.go` L63-227）：

- **weighted**：每路信号在候选池上归一化（quality 越大越好，latency/cost/load 越小
  越好），按归一化权重线性加权；权重在构造时 clamp 负值为 0 并归一化为和为 1
  （`multi_factor.go` L752-771）。
- **lexicographic**：按 `priorities`（factor + 相对 `tolerance`）逐级保留「距最优值在
  tolerance 内」的候选，直到只剩一个；被淘汰者按阶段打分，幸存者得 1 分。
- **utility**：`value_per_success × success_probability − estimated_cost`，读取每请求
  候选估计（Go 中来自 System One 模型运行时，本基线改为确定性输入）。

## 输入 / 输出契约

```python
from vllm_semantic_router_baseline import (
    Category, SemanticRouter, Decision, RuleNode, ModelRef, SignalMatches,
    SelectionMethod,
)

signals = SignalMatches(domain_rules=["math"])
signals.signal_confidences["domain:math"] = 0.88

router = SemanticRouter(
    decisions=[Decision(name="math", priority=20,
                        model_refs=[ModelRef("math-expert"), ModelRef("generalist")],
                        rules=RuleNode(type="domain", name="math"))],
    categories=[Category("math", {"math-expert": 0.95, "generalist": 0.55})],
    model_params={...},
    selection_method=SelectionMethod.STATIC,
)

decision = router.route("solve an integral", signals)
# decision.endpoint == "math-expert"
ranking = router.rank("solve an integral", signals)  # [("math-expert", 0.95), ...]
```

- **输入**：`观测（query + SignalMatches）` + `候选 endpoint（ModelRef + ModelParams
  质量/定价 + 实时 latency/load 信号）`。
- **输出**：`RouteDecision`（`selected` / `endpoint` / `score` / `confidence` /
  `ranking` / `category` / `decision`）。`route(limit=1)` 返回单个选中 endpoint，
  `route(limit=None)` / `rank()` 返回完整排序。

## 离线可复现与依赖

- **纯 Python 标准库**：无 numpy、无第三方运行依赖、不联网、不下模型、无付费 API、
  无真机；跨进程/跨机器逐位一致（`random` 选择器显式传 seed 才可复现，见 `random.py`）。
- 运行时依赖见 `requirements.txt`（为空，仅注释）；测试依赖 `pytest`（`requirements-dev.txt`）。
- 实时 latency/load 信号与质量/定价证据都是**调用方注入的确定性输入**，替代上游的
  runtime 抓取与模型 catalog 物化（见下）。

## 复刻 fidelity 边界（哪些忠实 / 哪些降级）

**忠实复刻（行为逐位对照 Go 原实现）**

| 行为 | 源码引用（@ `d4ff851…`） |
| --- | --- |
| `ModelRef` / 候选身份（忽略 rung/reasoning） | `pkg/config/decision_config.go` L252-261 · `pkg/selection/candidate.go` L16-34 |
| `CandidateScores.Best` 胜者归约（并列保序、跳过 NaN/Inf） | `pkg/selection/candidate.go` L66-88 |
| `SelectionContext` / `SelectionResult` 契约与校验 | `pkg/selection/selector.go` L97-219 · `selection_context.go` L31-44 · `selection_result.go` L37-76 |
| static / random 选择器 | `pkg/selection/static.go` L102-165 · `random.go` L32-57 |
| multi_factor 目标（weighted/lexicographic/utility）、SLO 天花板、quality 证据策略、无候选策略、置信度公式 | `pkg/selection/multi_factor.go` L192-771 · `multi_factor_objective.go` L28-227 |
| 决策三值规则树（AND/OR/NOT）、`on_unknown`（match/no_match/fail_request）、`on_error`、catch-all、tier 与 priority/confidence 排名 | `pkg/decision/engine.go` L199-811 · `engine_unknown.go` L27-48 · `selection.go` L25-125 |
| 信号 score-kind 与「只有单一可比分数种类才参与置信度排名」 | `pkg/config/signal_score_kind.go` L20-36 · `validator_confidence_pools.go` L91-113 |
| 分类 → 类别解析（decision 名 → domain 分类 → `other`） | `pkg/services/classification_category_result.go` L13-47 |

**降级 / 未复刻（因语言/运行时差异，已给出替代方案）**

1. **模型驱动分类器**：上游 `classification.go` 的 domain/PII/jailbreak 等信号由
   模型运行时（`model_runtime`）或 System One 模型产出；本基线把 `SignalMatches` 当
   **确定性输入**，demo 用一个透明关键词扫描近似 domain 分类（`__main__.py` 已注明
   「非复刻策略」）。降级方案：调用方自行提供信号，或在 DeviceRouterBench 上接真实分类器。
2. **`systemone` / `session_aware` 选择器**：二者依赖决策模型运行时与多轮会话状态
   （`decision_model.go` L42-110、session policy）；本基线不实现，`SelectionMethod`
   常量保留但未注册。降级方案：用 static/random/multi_factor 覆盖。
3. **每请求候选估计（estimates）**：上游 utility 目标读取 `candidate_success` /
   `output_length` 估计（`config/selection_config.go` L158-169）；本基线在 `select()`
   接受 `estimates=` 注入，公式忠实（`value×p−cost`、estimated-cost 天花板），但估计
   来源由调用方提供，不含模型调用。
4. **Go 运行时通道**：`context.Context`、Envoy 头改写（`routing/apply.go`）、metrics/
   trace、provider catalog 物化均不涉及；不影响决策结果。
5. **成本/延迟口径**：成本 = 令牌定价（`ModelPricing`，`USD`/1M tokens），latency =
   TPOT/TTFT 路由分发开销；质量来自静态 benchmark 索引（`IndexResult`）。上游在 K8s
   生产中的算力/资源分配口径，本基线以注入的 pricing/load 信号等价表达。

## 运行

```bash
cd implementations/vllm-semantic-router
python -m vllm_semantic_router_baseline "solve this integral"           # static 路径
python -m vllm_semantic_router_baseline --multi-factor "sort a list in python"

# 单测（42 项，覆盖语义决策 + 静态/随机/多因子策略路由）
pip install -r requirements-dev.txt
python -m pytest -q
```

## 目录结构

```
implementations/vllm-semantic-router/
├── vllm_semantic_router_baseline/   # 纯 Python 包
│   ├── signals.py                   # 路由信号 + score-kind
│   ├── decisions.py                 # 可编程决策（三值规则树 + 最优决策排名）
│   ├── candidates.py                # ModelRef / CandidateScores
│   ├── catalog.py                   # ModelPricing / ModelParams / 成本估计
│   ├── context.py                   # SelectionContext / SelectionResult 契约
│   ├── selector.py                  # Selector 接口 + Registry + select()
│   ├── static.py                    # StaticSelector
│   ├── random.py                    # RandomSelector
│   ├── multi_factor.py              # MultiFactorSelector（三种目标）
│   ├── router.py                    # SemanticRouter（信号→决策→选择）
│   └── __main__.py                  # 离线 demo CLI
├── tests/                           # pytest 单测（语义 + 策略路由决策）
├── requirements.txt                 # 运行时依赖（纯标准库，无第三方）
├── requirements-dev.txt             # pytest
└── pyproject.toml                   # pytest 配置
```
