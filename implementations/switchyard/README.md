# switchyard — Switchyard 成本/性能路由策略的 Python 复刻

本目录是 [NVIDIA-NeMo/Switchyard](https://github.com/NVIDIA-NeMo/Switchyard)
（Rust / Apache-2.0）核心路由策略的**忠实再实现**（纯 Python、离线、无第三方运行时依赖），
**不是**官方库本体，也不打包官方 Rust 二进制。

- 所依据的上游 commit：**`91549522e52d991d1a3cf3bc89d41a10f8a89ff1`**
  （`fix(ssim): keep reflection diagnostics out of JSON stdout (#1545)`，2026-12-18）。
- 对应范式：**cost-quality router（成本 / 性能，预算·在线代理）**。
- 输入：「观测（工具执行信号）+ 候选 endpoint（efficient/capable 两档）」
  → 输出：「选中的 endpoint（tier）」。

## 复刻了哪两段策略

Switchyard 的「成本/性能权衡 + 预算约束」落在两处可独立、可确定性复刻的代码上：

1. **Stage Router（成本/性能权衡）** — `crates/libsy/src/algorithms/util/stage.rs`
   - 把每个 coding-agent 回合的「工具结果历史」打分到两个轴：
     **错误 severity**（→ capable）与**产出 production**（→ efficient），加权求和后
     `tanh(5·raw)` 压到 `(-1, +1)`，`confidence = |score|`。
   - `confidence_threshold` 形成闭合模糊带 `[-t, +t]`；带外按分数符号决策，
     带内交给（本复刻未包含的）LLM classifier，最终回落到 `picker` 默认档
     （`efficient_first` = 成本优先 / `capable_first` = 质量优先）。
   - 硬覆盖：**重复失败 / 严重错误(severity=1.0) / 上下文 compaction** → 强制 capable。
   - 有限 hold（`hold_turns`）与 sticky pin：切换后把 tier 钉住若干回合。
2. **Cache-Aware Cost Gate（预算/成本约束）** — `crates/libsy/src/algorithms/util/cache_aware.rs`
   - 在路由决策之后、发请求之前，用会话历史**标定**下一次调用的 token 预测
     （`crates/switchyard-costs/src/session/prediction/calibration.rs` 的中位数法），
     按各模型目录价估算「留在当前模型」与「切换到目标模型」两笔账单。
   - 同时满足「切换更贵」且「cache penalty（切换账单 ÷ 同样 token 按目标价计费）> `max_cache_penalty`」
     时，否决切换、留在当前模型。这是一个**硬性货币预算约束**。

## Fidelity 边界（忠实 / 不忠实 / 降级）

| 行为 | 状态 | 说明与降级 |
|---|---|---|
| `dimensions_from_signal` / `score_signal` / `pick_tier` / `override_reason` 的常量、公式、边界 | ✅ 逐位忠实 | 常量与 `tanh` 公式与上游一致；单测断言到上游文档「Reachable scores」的 4 个精确值（0.4621 / 0.7616 / -0.6911 / -0.8741）。 |
| hold / sticky 状态机 | ✅ 忠实 | 复刻 `is_hold_active`/`consume_hold`/`set_hold`（stage.rs:712-846）的回合语义。 |
| 错误 severity 表 `classify_text` + `ERROR_PATTERNS` | ✅ 忠实 | 逐条移植 tool_signals.rs:39-93 的 pattern 表与结构化 JSON 判据。 |
| 工具名/命令分类（write/edit/read/plan/bash） | ✅ 忠实 | 移植名称表 + `shell_command_is_{write,edit,read}` 主判定；shell 分片/词法到 `contains` pattern 级别。 |
| 定价模型 `Pricing`/`estimate`/`cache_write_cost`/`compare_estimates` | ✅ 忠实 | 美元/百万 token 四类费率 + 一小时 cache 写拆分；单测复现 comparison.rs 的精确账单（6.5 / 3.5 / 1.5 / 0.5）。 |
| token 标定 `predict_usage`/`predict_cache`/`median` 与 cache-aware 否决 | ✅ 忠实 | 单测复现 cache_aware.rs 全部 13 组决策用例（含「恰好达到上限放行」边界）。 |
| 完整 shell 词法器（shlex 检索检测、launcher 解包、`patch_command` 递归、code-mode JS patch） | ⚠️ 未复刻 | 只到 `contains` pattern + 首程序名级别；`command_invokes_patch` 简化为「首程序名为 patch/apply_patch」。降级：直接构造 `ToolSignals` 或提供命令文本。 |
| 逐 wire-format 消息归一化（Anthropic Messages / OpenAI Responses / Bedrock Converse） | ⚠️ 未复刻 | 属于 `switchyard-translation` 翻译层。`extract_tool_signals` 仅支持 OpenAI-chat 形状的消息列表；其余格式降级为直接提供 `ToolSignals`。 |
| LLM classifier / composite / advisor / sub-agent / prefill 等其它算法 | ⚠️ 未复刻 | 需要调用真实模型 judge，违背「离线/不依赖付费 API」约束。降级：模糊带一律回落 `picker` 默认档。 |
| Rust 异步流式执行、观测/遥测、provider 调用 | ❌ 不适用 | 纯策略复刻；无网络、无 I/O。 |

## 源码引用（文件 + 行号 + commit SHA）

commit `91549522e52d991d1a3cf3bc89d41a10f8a89ff1`：

| 复刻模块 | 上游文件:行 |
|---|---|
| 打分常量 / 维度 / 分数 / 覆盖 / pick / hold | `crates/libsy/src/algorithms/util/stage.rs:39,43,46,49,52,55,57,262,396,435,461,712,720,739` |
| 错误表 / 工具名表 / 命令分类 | `crates/libsy/src/algorithms/util/tool_signals.rs:39,102,116,190,203,215,489,535,593,880,917,936,943,953,1067,1084,1124,1411,1436,1442,1564,1609,1768,1780,1800` |
| cache-aware 否决 | `crates/libsy/src/algorithms/util/cache_aware.rs:43` |
| 费率 / estimate / 写缓存 / 对比 | `crates/switchyard-costs/src/lib.rs:53,226` · `anthropic.rs:9` · `comparison.rs:26` |
| token 标定 | `crates/switchyard-costs/src/session/prediction/calibration.rs:35,95,162` · `session/prediction.rs:144` · `session/cache.rs:19,38,54,64,81,93` |

## 用法

```python
from switchyard import StageRouter, PickerMode, StageSessionState, extract_tool_signals

router = StageRouter(PickerMode.EfficientFirst, confidence_threshold=0.5, hold_turns=2)
state = StageSessionState()

messages = [
    {"role": "user", "content": "让测试通过"},
    {"role": "assistant", "tool_calls": [
        {"id": "1", "type": "function",
         "function": {"name": "bash", "arguments": '{"command": "pytest"}'}}
    ]},
    {"role": "tool", "tool_call_id": "1",
     "content": "Traceback (most recent call last):\n  File \"test_x.py\""},
]
signals = extract_tool_signals(messages)
decision = router.decide(state, signals)
# decision.tier -> Tier.Capable（硬错误覆盖，从 efficient 升级）
```

预算约束（cache-aware）：

```python
from switchyard import CacheAware, Pricing, SessionState, SessionCall

pricing = Pricing.from_groups([
    {"models": ["weak"],   "input": 1.0, "output": 1.0, "cache_read": 0.0,
     "cache_write": 1.0, "cache_write_1h": 2.0},
    {"models": ["strong"], "input": 1.0, "output": 1.0, "cache_read": 0.0,
     "cache_write": 1.0},
])
gate = CacheAware(max_penalty=1.25, pricing=pricing)
# ... 填充会话历史（见 tests/test_cache_aware.py）
decision = gate.revise_pick(session, None, prompt_bytes, "strong",
                            route_targets=["weak", "strong"])
# decision.blocked == True 时留在当前模型（切换账单超出预算）。
```

## 成本 / 延迟口径（AGENTS 红线 3 / 4）

- **成本**：`switchyard-costs` 的 `Pricing` 为**货币**口径（USD / 百万 token），
  cache-aware gate 以此做**货币预算约束**。
- **性能**：Stage Router 的「efficient vs capable」是**质量-延迟**权衡
  （efficient = 便宜/快，capable = 强/慢）；上游不显式建模逐请求延迟数值，
  因此延迟轴需在 DeviceRouterBench 侧补测（Switchyard 在 SELECTION 中定位为
  「Rust 路由开销对标 score 前向 ~0.095–0.134ms」的性能参照，本复刻未做该测）。

## 测试

```bash
cd implementations/switchyard
python -m pytest -q
```

单测覆盖：成本/性能权衡（打分天花板、阈值边界、overrides、hold）与预算约束决策
（cache-aware 全部 13 组上游用例）。
