# weave-router · 策略复刻（weave-os/router）

这是一个**纯 Python、离线可跑、零第三方运行时依赖**的 `weave-os/router`
核心「成本-质量路由」策略复刻。它把 Go 源码里由路由器自身拥有的**确定性选择层**
（deterministic selection layer）按源码逐行复刻为 Python，输入「观测（prompt）
+ 候选 endpoint 列表」，输出「选中的 endpoint（及排序）」。

> 上游：<https://github.com/weave-os/router> · Apache-2.0
> 复刻所依据的 commit：**`5d34380ac814a3ae076de12acd52ebce0c4298a5`**

## 快速开始

```bash
cd implementations/weave-router
python -m pytest -q          # 运行单测（纯标准库，无需联网）
```

```python
from weave_router import Router, HeuristicClassifier, Pin, load

roster = load("examples/roster_v7.json")            # v7 roster（合成示例）
router = Router(roster, classifier=HeuristicClassifier(roster.class_order))

candidates = [
    "vendor-a/model-a1", "vendor-b/model-b1", "vendor-a/model-a2",
    "vendor-b/model-b2", "vendor-a/model-a3", "vendor-b/model-b3",
    "vendor-a/model-a4", "vendor-b/model-b4",
]

# 观测(prompt) + 候选 endpoint -> 选中的 endpoint
decision, gate, tail = router.route("What is 2 + 2?", candidates, quality_bias=0.0)
print(decision.endpoint)    # -> vendor-a/model-a1（最省钱的 arm）
print(decision.endpoint_rank)  # 候选的全局偏好排序（第 0 项即选中）

# quality_bias 是 0..1 的质量/价格拨盘：0 = 全最便宜，1 = 全最好质量
decision, _, _ = router.route("What is 2 + 2?", candidates, quality_bias=1.0)
print(decision.endpoint)    # -> vendor-b/model-b1（同 band 内更高质量的 arm）
```

## 复刻了哪些策略（1:1 移植）

| 概念 | 本仓模块 | 上游源码（文件:行号，commit `5d34380ac814a3ae076de12acd52ebce0c4298a5`） |
|---|---|---|
| 四个复杂度 band（`low`/`medium`/`high`/`maximum`）与序 | `weave_router/escalation.py` | `internal/router/escalation/escalation.go:14-42` |
| roster 数据模型 + 校验（v6/v7/v7.5c/policy-v1） | `weave_router/roster.py` | `internal/router/rosterdata/rosterdata.go:19-114, 231-278, 358-407` |
| 成本-质量打分 `alpha*WII - (1-alpha)*WPI` | `weave_router/selection.py::arm_scores` | `internal/router/hmm/selection/selection.go:190-205`；公式见 `docs/HMM_GO_SELECTION.md:56` |
| 质量拨盘 `quality_bias` -> 每 band `alpha` 分段校准 | `weave_router/selection.py::effective_alpha` | `internal/router/hmm/selection/selection.go:207-215` |
| 簇内 arm 排序（手动 pin > 供应商优先 > 分数 > 原始序） | `weave_router/selection.py::preference_order` | `internal/router/hmm/selection/selection.go:217-259` |
| band 概率排序 + 秩回退（ranked cluster fallback） | `weave_router/selection.py::classifier_groups`、`select_groups` | `internal/router/hmm/selection/selector.go:164-203`、`selection.go:141-188` |
| 分派器编排（`Selector`） | `weave_router/selector.py` | `internal/router/hmm/selection/selector.go:30-128` |
| 会话成本门：升级置信度阈值 + 降级迟滞 | `weave_router/cost_gate.py` | `internal/router/hmm/authoritative_guards.go:22-49`；默认值 `internal/router/continuity/strategy_facts.go:55-71`（阈值 0.50、迟滞 2 轮） |
| 序数尾概率统计（`upper_tail_prob` / `candidate_lower_tail_prob`） | `weave_router/ordinal_tail.py` | `internal/routingpolicy/ordinal_tail_shadow.go:25-119` |
| effort 后缀 / roster arm id 拆分 | `weave_router/effort.py` | `internal/router/armid/mapping.go:50-64`、`internal/router/effort.go:13-68` |

## 与 Go 原实现的行为对照

复刻时以下上游行为与测试用例被逐条核对，并写成本仓 `tests/` 里的等值断言
（对照关系见下表）：

| 上游行为 | 上游出处 | 本仓测试 |
|---|---|---|
| 序数尾概率：`medium` pin、`low .05/medium .25/high .45/maximum .25` -> 上尾 `0.70` | `internal/routingpolicy/ordinal_tail_shadow_test.go:94-100` | `tests/test_ordinal_tail.py::test_medium_pin_upper_tail` |
| 序数尾概率：`high` pin、候选 `low`、`low .40/medium .35/high .20/maximum .05` -> 下尾 `0.75`、上尾 `0.05` | `ordinal_tail_shadow_test.go:137-148` | `tests/test_ordinal_tail.py::test_high_pin_lower_tail` |
| 升级置信度阈值 `0.50`、降级迟滞 `2`、降级门默认开启 | `continuity/strategy_facts.go:55-71` | `tests/test_cost_gate.py::test_defaults` |
| 升级低置信被扣、降级需累积 `hysteresis_turns` 票 | `authoritative_guards.go:22-49` | `tests/test_cost_gate.py::test_*` |
| 中性拨盘用「生成固定序 + 静态分」逐字节复现，不应用 pin | `selection.go:217-219`；`docs/HMM_GO_SELECTION.md:56-60` | `tests/test_selection.py::test_neutral_dial_uses_fixed_order_not_pins` |
| 非中性拨盘排序优先级 pin > 供应商 > 分数 > 原始序 | `selection.go:217-259` | `tests/test_selection.py::test_manual_pin_beats_vendor_priority`、`test_preferred_vendor_beats_score` |
| 分类器概率排序（降序、同分按 class_order 秩） | `selector.go:164-193` | `tests/test_selection.py::test_classifier_groups_*` |

## Fidelity 边界（务必阅读）

本仓是「公开代码的策略复刻」，**忠实于源码，不凭空发明策略**。以下三点是
复刻的边界，已在代码 docstring 与本节声明：

1. **确定性选择层 = 忠实复刻**。上表「复刻了哪些策略」中的打分、排序、回退、
   成本门、尾概率逻辑，是逐行对照 Go 源码的移植；公式与常量未改。

2. **复杂度分类（prompt → band 概率）不在 Go 仓库内**。上游把分类放在 ML
   sidecar（`policy_router_v5`，`/v5/classify`），其权重与特征管线**不在**本仓库
   （见 `docs/HMM_GO_SELECTION.md`「Complexity classification (ML)」一行，
   与 `internal/router/hmm/selection/selector.go:168-192` 只消费 `class_order` +
   `class_probabilities` 的事实）。因此本仓提供
   `weave_router.classifier.HeuristicClassifier` 作为**离线替身**（基于
   token 数/工具/图像确定性启发式），**它不是上游策略的一部分**，仅让端到端
   演示与单测离线可跑。真实部署应实现同样的 `Classifier` 协议，把自家分类器的
   `class_order`+`class_probabilities` 喂给 `weave_router.selection`（该核心逻辑
   不因分类器来源而改变）。

3. **roster 数据（WII/WPI/alpha/arm_scores）是部署配置，不公开**。
   `examples/roster_v7.json` 是**合成示例**，所有厂商/模型名与数值均为本仓杜撰，
   仅用于演示打分与权衡的语义；生产 roster 需替换为真实 catalog/roster 数据。
   复刻完整保留了 roster 的解析与校验语义，但数值本身不代表上游定价或质量。

4. **未复刻（有意为之）**：serving 层硬约束（凭证、provider 绑定、用量计费、
   dispatch、failover）与 EV planner 的完整实现，上游归属
   `internal/proxy`/`internal/router/planner` 等非路由策略包，不在本仓目标内；
   本包按 `router.Request` 的口径，只消费**已过滤的候选 roster id**。

## 目录结构

```
implementations/weave-router/
├── README.md                # 本文件
├── pyproject.toml           # 打包 + pytest 配置（无第三方运行时依赖）
├── requirements.txt         # 空（纯标准库）；测试依赖 pytest
├── weave_router/            # 纯 Python 包（标准库）
│   ├── escalation.py        # band 序
│   ├── effort.py            # effort 后缀 / roster id 拆分
│   ├── roster.py            # roster 数据模型 + 校验
│   ├── selection.py         # 打分 + 排序 + 秩回退（核心）
│   ├── selector.py          # 分派器编排
│   ├── cost_gate.py         # 会话成本门（置信度阈值 + 迟滞）
│   ├── ordinal_tail.py      # 序数尾概率统计
│   ├── classifier.py        # Classifier 协议 + 离线替身
│   └── router.py            # 顶层 Router：观测 + 候选 -> endpoint
├── examples/roster_v7.json  # 合成示例 roster
└── tests/                   # pytest 单测（含与 Go 的行为对照）
```