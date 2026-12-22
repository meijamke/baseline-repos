# SELECTION.md — 模型路由基线选型结果（历史记录 · 2026-12-22 已撤销）

> ⚠️ **【已撤销 · 不保留】2026-12-22 用户决定：不保留 P0/P1，本仓不保留已实现的路由算法。** 以下选型、优先级与实现工单均为**历史记录**，对应实现（`implementations/`）已全部删除；请勿据此再排实现工单。

> 本轮只做「选型 + 排实现工单」，不写实现代码。入选仓库 = 可直接安装 / 调用 / 包装成基线的**路由算法库**（非网关 / 非纯 benchmark / 非论文复现）。
> 论文算法本身的复现由 `baseline-papers` 负责，本仓不重复。
>
> **2026-12-22 修订**（依据 `SELECTION_RATIONALE.md`）：精确化「评测口径可比」定义（质量-成本轴可比 ≠ 端边云/端端拓扑可比）；aurelio / vLLM semantic-router 降级 P1「仅范式借鉴」；P0 表补「拓扑归类」列。

## 一、选型口径

- **池**：`REPOS.md` / `survey.md`（2026-12-18 复核版）。
- **先排除网关**：LiteLLM / new-api / freellmapi / 9router / OmniRoute / claude-code-router / haystack / opencodex / Portkey / plano / ClawRouter / OrcaRouter-Lite / codex-router / Fuxi / agent-router / APIPark 等——仅作工程参考，**不做算法基线**。
- **star / 活跃来源**：P0 / P1 表内 star 为 2026-12-21 GitHub API `stargazers_count` 实时值；「最后活跃」取 `pushed_at`。未重核的项沿用 `survey.md` 2026-12-18 口径并标注。
- **入选标准（逐条）**：
  1. 是「模型路由算法 / 库」而非网关或纯 benchmark；
  2. 可运行可接入：有公开代码、能离线用（不依赖付费 API / 真机）；
  3. 范式覆盖：学习式 router / cascade / semantic router / cost-quality router / 预算·在线 等，不重复堆同质方法；
  4. 与 edge-router（端边云、质量-成本-延迟可配置）/ AgentRouter（端端、质量-延迟）评测口径可比——**仅指「质量-成本（+补测延迟）」轴可比，不等于端边云 / 端端拓扑可比**（开源高星池以纯云端多模型路由为主，拓扑基线由自家 edge-router / AgentRouter 承担）；
  5. 工作量分级（低/中/高），定 P0（本轮必须）/ P1（可选）/ P2（候补）。

## 二、入选清单（P0 本轮必须，4 个）—— 历史记录，已撤销、不保留

| 仓库（URL · 星数 · 最后活跃） | 对应算法 | 范式 | 拓扑归类 | 接入方式 | 需要什么输入信号 | 与 DeviceRouterBench 对接点 | 难度 | 优先级 |
|---|---|---|---|---|---|---|---|---|
| [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM) · 5796★ · 2024-08-10（停更） | strong/weak 二选一路由：矩阵分解 MF / BERT 分类器 / 相似度加权；`cost threshold` 输出成本-质量帕累托 | 学习式 router（成本-质量） | 纯云端多模型路由 | pip 依赖 / 直接调库（clone 后抽核心路由函数；HF 权重离线） | prompt/query（可选 embedding）+ 强弱模型对各带成本 | 成本-质量帕累托 baseline，strong/weak 映射到两个候选 endpoint，按 cost 轴入图 | 中 | P0 |
| [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) · 3135★ · 2026-12-02 | 统一路由器训练/评测，覆盖 cascade + router 两类范式，RouterBench | 学习式 router + cascade | cascade（端边云贴切）+ router（纯云）混合 | pip 依赖 / 直接调库（Python 库） | prompt/query（embedding）+ 候选模型列表 | cascade 在候选 endpoint 链上分档升级（端边云/端端贴切）；router baseline，RouterBench 口径对齐 AIQ | 中 | P0 |
| [weave-os/router](https://github.com/weave-os/router) · 6524★ · 2026-12-21 | 按 prompt 路由到合适模型，路由开销 <50ms、省 40-70% 成本 | cost-quality router（agentic，工程级） | 纯云端多模型路由 | 抽核心函数（Go → Python 复刻核心策略） | prompt + 候选模型列表 | 成本-质量路由 baseline，直接画进质量-成本-延迟帕累托前沿；<50ms 口径对标 latency | 高 | P0 |
| [NVIDIA-NeMo/Switchyard](https://github.com/NVIDIA-NeMo/Switchyard) · 3921★ · 2026-12-19 | 成本/性能路由代理，模型与 provider 间路由流量，保持 OpenAI/Anthropic 兼容 | cost-quality router（成本/性能，预算·在线） | 纯云端多模型路由 | 抽核心函数（Rust → Python 复刻成本/性能权衡策略） | 请求 + 模型/provider 成本/性能配置 | 成本/性能 + 预算约束 baseline；Rust 路由开销对标 score 前向（约 0.095–0.134ms）作性能参照 | 高 | P0 |

> **拓扑归类口径**：4 个 P0 均为「质量-成本（+补测延迟）」轴可比基线，**非端边云 / 端端拓扑可比**（详见 `SELECTION_RATIONALE.md`）；均需在 DeviceRouterBench 补测延迟轴（AGENTS 红线 4）。

## 三、P1（可选 / 仅范式借鉴）与 P2（候补）—— 历史记录，已撤销、不保留

| 仓库 | 说明 | 优先级 |
|---|---|---|
| [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) · 4092★ · 2026-12-08 | embedding 相似度语义路由；**仅范式借鉴（语义 / 意图路由），非成本-质量-延迟可比基线**（已实现，见 #8 / #14） | P1 |
| [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) · 6818★ · 2026-12-21 | vLLM「可编程模型与算力决策层」；**仅范式借鉴（决策层接口抽象），非可比基线**（已实现，见 #11 / #17） | P1 |
| [NadirRouter/NadirClaw](https://github.com/NadirRouter/NadirClaw) · 665★ · 2026-12-15 | 难度分流成本优化（简单→便宜/本地、复杂→高端）；**license = NOASSERTION，需核实条款**后再排工单 | P1 |
| [togethercomputer/MoA](https://github.com/togethercomputer/MoA) · 3004★ · 停更 | mixture-of-agents 多模型聚合，**非逐请求路由**；作 MoA 复合档对照，不入路由 baseline | P2（对照） |
| [withmartian/routerbench](https://github.com/withmartian/routerbench) · 194★ | 纯路由 benchmark（ROUTERBENCH 评测集）；作评测口径参考（对齐 CodeRouteBench/LLMRouterBench），不入实现 | P2（评测参考） |

## 四、看过但不入选（简短理由）

- **网关 / 代理（含路由但非研究型路由算法，仅工程参考）**：LiteLLM、new-api、freellmapi、9router、OmniRoute、claude-code-router、haystack、opencodex、Portkey、plano、ClawRouter、OrcaRouter-Lite、codex-router、Fuxi、agent-router、APIPark（star 沿用 `survey.md` 2026-12-18 口径）——免费 provider 聚合 / 自动 fallback / 代理，与「路由算法基线」目标不同。
- **论文配套代码（复现归 baseline-papers）**：`ulab-uiuc/GraphPlanner`（25★，license 无）、`xinyuangui2/pro-router`（0★）、`SimranKoul2026/HybridInfer`（GitHub 404）——2026 论文官方/配套实现，算法复现已另派，本仓不重复造轮子。
- **eth-sri/cascade-routing**（22★，2026-12-21 核实，Python/Apache-2.0）：lead 点名但**不在 `REPOS.md`/`survey.md` 高星池**；**本轮不纳入（lead 已确认）**：cascade 范式已由 LLMRouter 覆盖。

## 五、成本 / 延迟口径（AGENTS 红线 3 / 4）

- RouteLLM：cost = 货币（强弱模型价格），**不含 latency** → 需在 DeviceRouterBench 补测 latency。
- LLMRouter：cost = 模型调用成本 + cascade 升级延迟权衡（latency 是否显式建模，实现时核实）。
- aurelio-semantic-router：无显式货币成本轴；latency = embedding 推理 + 阈值比较。
- vllm-semantic-router：cost = 算力/资源分配；latency = 路由分发开销。
- weave-os/router：cost = 货币（省 40-70%），**显式 latency**（路由开销 <50ms）。
- Switchyard：cost = 货币 + 性能（延迟），含预算/权衡约束。
- 端边云（质量-成本-延迟）与端端（质量-延迟）适配：能做端边云的去掉成本轴自动做端端；只做质量-成本、无延迟建模的（RouteLLM / aurelio）需在 DeviceRouterBench 补测延迟轴。

## 六、关联实现工单（历史记录，已撤销、不保留）

> 以下工单曾据此排定，对应实现已全部删除（2026-12-22 用户决定），仅作历史记录：

| 工单 | 仓库 |
|---|---|
| #6 | lm-sys/RouteLLM |
| #7 | ulab-uiuc/LLMRouter |
| #8 | aurelio-labs/semantic-router |
| #9 | weave-os/router |
| #10 | NVIDIA-NeMo/Switchyard |
| #11 | vllm-project/semantic-router |