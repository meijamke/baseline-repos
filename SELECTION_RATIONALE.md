# SELECTION_RATIONALE.md — 入选理由与「纯云端多模型路由」质疑的正面回应（历史记录 · 2026-12-22 已撤销）

> ⚠️ **【已撤销 · 不保留】2026-12-22 用户决定：不保留 P0/P1，本仓不保留已实现的路由算法。** 本文档对 6 个开源库入选理由的说明仅作**历史记录**保留，对应实现（`implementations/`）已全部删除；其中的「保留 P0 / 降级 P1」建议已不再生效。

> 用户质疑（lead 转达）：入选的 6 个开源库实现中，一些属于**云侧模型路由**（纯云端成本-质量路由 / 网关决策层）。本文件正面回答「为什么选这些库来实现」，并逐条给出拓扑归类、入选理由、口径对照与修订建议。
> 本轮只补文档理由，不改实现代码。依据以本仓 `survey.md`（2026-12-18 复核）与 `REPOS.md` 的精读原文为准，未核实处标注「待核实」。

## 0. 结论先行（正面承认）

1. **质疑基本成立**：这 6 个开源库**无一是原生「端端」或「端边云」路由器**。它们的本质是「模型路由算法 / 决策层」的开源实现，拓扑上以**纯云端多模型路由**为主（3 个纯云 + 1 个 cascade 混合 + 2 个语义/决策层「其他」）。
2. **选它们的理由不是「拓扑基线」，而是「算法范式代表 + 质量-成本轴可比基线」**。此前 `SELECTION.md` 的入选标准第 4 条「与 edge-router/AgentRouter 评测口径可比」被解释得偏宽，本文件精确化这条边界。
3. **端边云 / 端端的拓扑基线不在此池**：由本仓自家 `edge-router`（端边云）、`AgentRouter`（端端）与 `baseline-papers` 的论文复现承担；开源高星池里没有「端边云 / 端端」的现成高星库（见 §4）。

## 1. 拓扑归类（逐库 + 依据）

| 仓库 | 拓扑归类 | 依据（`survey.md` 精读原文） | 对端边云/端端的可比性 |
|---|---|---|---|
| lm-sys/RouteLLM | **纯云端多模型路由** | 三.3：strong/weak 二选一路由器（MF/BERT/相似度加权），`cost threshold` 在强/弱模型间权衡，输出成本-质量曲线；后端 OpenAI 兼容 / 本地 HF | 质量-成本轴**直接可比**；拓扑不可比 |
| ulab-uiuc/LLMRouter | **cascade（端边云贴切）+ router（纯云）混合** | 三.6：统一路由器训练/评测，覆盖 cascade 与 router 两类范式，RouterBench | cascade 是**端边云/端端最贴切的开源基线**（直接可比）；router 部分质量-成本可比 |
| aurelio-labs/semantic-router | **其他（语义/意图路由）** | 三.4：embedding 相似度 + 阈值路由到 route/工具/模型，LangChain 生态，多模态 | **仅范式借鉴**（无成本-质量-延迟路由） |
| weave-os/router | **纯云端多模型路由** | 三.2：按 prompt 路由到合适模型，路由开销 <50ms、省 40-70% 成本 | 质量-成本轴直接可比 + **显式 latency（<50ms）**可对标；拓扑不可比 |
| NVIDIA-NeMo/Switchyard | **纯云端多模型路由（代理）** | 三.5：在模型与 provider 间路由流量，OpenAI/Anthropic 兼容，成本/性能优化 | 质量-成本轴直接可比 + 性能开销可对标；拓扑不可比 |
| vllm-project/semantic-router | **其他（网关决策层）** | 三.1：vLLM「开源可编程模型与算力决策层」，按语义/策略路由到模型/专家，面向生产 K8s | **仅范式借鉴**（抽象「实例选择层」通用接口） |

> 汇总：纯云 3（RouteLLM / weave-router / Switchyard）+ 混合 1（LLMRouter，cascade 贴切端边云）+ 其他 2（aurelio 语义路由、vLLM 决策层）。

## 2. 入选理由：范式代表 vs 可比基线（明确区分）

两类价值要分开，不能混为一谈：

**A. 算法范式代表（所有 6 个都成立）**
这些库是「模型路由」这个方向的标准参考实现，各自代表一种范式，决策逻辑（给定观测 → 选哪个模型/endpoint）与部署拓扑无关，可在端边云/端端候选 endpoint 上重新实例化：
- 学习式 router：RouteLLM（MF/BERT/相似度加权）、LLMRouter（router 训练/评测）。
- cascade（分级升级）：LLMRouter —— 与端边云/端端「本地→边缘→云」的升级链天然同构。
- semantic / 意图路由：aurelio、vLLM。
- cost-quality router：RouteLLM、weave-router、Switchyard。

**B. 端边云/端端「可比较基线」价值（只有一部分成立，需精确区分）**

| 仓库 | 对 edge-router（端边云）/ AgentRouter（端端）的评测价值 |
|---|---|
| RouteLLM | 质量-成本轴**直接可比**（成本-质量帕累托 baseline）；端边云需补测延迟轴（红线 4） |
| LLMRouter | cascade **直接可比**（分级升级 = 端边云/端端分档）；router 部分质量-成本可比 |
| weave-os/router | 质量-成本轴**直接可比** + <50ms 路由开销可对标延迟轴；拓扑不可比 |
| Switchyard | 质量-成本轴直接可比 + Rust 开销做性能参照；拓扑不可比 |
| aurelio semantic-router | **仅范式借鉴**（语义决策层接口设计），非可比基线 |
| vLLM semantic-router | **仅范式借鉴**（可编程决策层接口抽象），非可比基线 |

**一句话**：RouteLLM / LLMRouter / weave-router / Switchyard 是「质量-成本（+可补延迟）」轴上的可比基线；aurelio / vLLM 是「语义/决策层」范式借鉴，不是可比基线。

## 3. 口径对照（DeviceRouterBench 怎么用 + 要不要补测延迟）

这些库多为「质量-成本」、不含延迟（AGENTS 红线 4：只做质量-成本的，两条前沿都不直接适配，需补测延迟）。

- **用法**：把它们当「成本-质量决策器」接入 DeviceRouterBench —— 输入「观测（prompt/embedding）+ 候选 endpoint（成本标注）」，输出「选中的 endpoint」；DeviceRouterBench 记录所选 endpoint 的质量（AIQ）与成本，画进帕累托前沿。
- **补测延迟：需要**。把「路由决策延迟 + 所选模型推理延迟」补为 DeviceRouterBench 的 latency 轴，把「质量-成本」二维前沿扩展成「质量-成本-延迟」三维；端端口径去掉成本轴，只看「质量-延迟」。
- 分库差异：RouteLLM / aurelio 无延迟建模，**必须补测**；weave-router 有 <50ms 路由开销口径、Switchyard 有 Rust 开销参照，可对标延迟/性能轴（`mapping.md` P1 已列入 Switchyard 作 score 前向性能参照）。

## 4. 修订建议（保留 / 降级 / 补选）

1. **承认选型标准表述偏差**：`SELECTION.md` 标准第 4 条「评测口径可比」此前未区分「质量-成本轴可比」与「端边云/端端拓扑可比」，导致「可比基线」范围被放大。应精确为：**只有质量-成本（+补测延迟）轴可比；拓扑（端边云/端端）不可比**。
2. **保留 P0（质量-成本可比基线）**：RouteLLM、LLMRouter（cascade 最贴切端边云）、weave-os/router、Switchyard。
3. **建议降级 P1（仅范式借鉴）**：aurelio semantic-router、vLLM semantic-router —— 从「可比基线」降为「语义/决策层接口范式借鉴」。二者已实现（#14 / #17），降级不影响已落地代码，仅修正其在 `SELECTION.md` 中的定位说明。
4. **补选「更贴切端边云/端端」的库：当前开源池内无可行高星项**，这是结构性事实而非选型遗漏：
   - `REPOS.md` §C 的 2026 论文配套代码 `xinyuangui2/pro-router`（0★，端云自适应 serving）、`SimranKoul2026/HybridInfer`（GitHub 404，三层真机 RL 路由）、`ulab-uiuc/GraphPlanner`（25★，agentic routing MDP）——复现归 `baseline-papers`，本仓不重复。
   - `eth-sri/cascade-routing`（22★，纯 cascade）——lead 已确认本轮不纳入（不在高星池，cascade 已由 LLMRouter 覆盖）。
   - 结论：端边云/端端的「拓扑基线」由自家 `edge-router` / `AgentRouter` + `baseline-papers` 论文复现承担，开源高星池天然缺这一层。

## 5. 结论

- 质疑成立的部分已承认：6 个库以**纯云端多模型路由**为主，无原生端边云/端端路由器。
- 但选型逻辑仍成立：它们的价值是**算法范式代表 + 质量-成本轴可比基线**（RouteLLM / LLMRouter / weave-router / Switchyard），aurelio / vLLM 是**语义/决策层范式借鉴**，应从 P0 降级说明。
- 后续动作建议（待 lead 决策）：① 把 `SELECTION.md` 的「可比基线」口径精确化；② aurelio / vLLM 降级 P1 的定位说明；③ 端边云/端端拓扑基线交由 `edge-router` / `AgentRouter` / `baseline-papers`，不在本仓开源池内强行补选。
