# 最近半年模型路由 · 高 star GitHub 代码仓总榜（2026-12-18 复核）

> star 数均为 2026-12-18 GitHub API `stargazers_count` 实时值（本轮已全量复核并修正）。分「成本-质量路由器」与「网关/代理」两类。

## 一、成本-质量 / 帕累托 路由器（重点，你们要对标的）

| # | owner/repo | ⭐ | 语言 | License | 创建 | 最近提交 | 一句话 |
|---|---|---|---|---|---|---|---|
| 1 | [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) | 6,751 | Go | Apache-2.0 | 2025-08-26 | 2026-12-17 🟩 | vLLM 团队"模型与算力决策层"，语义路由进推理网关 |
| 2 | [weave-os/router](https://github.com/weave-os/router) | 6,509 | Go | Apache-2.0 | 2026-04-27 | 2026-12-17 🟩 | 按 prompt 路由到合适模型，<50ms 路由开销、宣称成本降 40-70%（本轮新增） |
| 3 | [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM) | 5,784 | Python | Apache-2.0 | 2024-06-03 | 2024-08-10 🟥 | 成本-质量路由器奠基（原 lmsys 已迁 lm-sys） |
| 4 | [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) | 4,082 | Python | MIT | 2023-10-30 | 2026-12-08 🟩 | embedding 相似度语义路由事实标准 |
| 5 | [NVIDIA-NeMo/Switchyard](https://github.com/NVIDIA-NeMo/Switchyard) | 3,906 | Rust | Apache-2.0 | 2026-05-19 | 2026-12-17 🟩 | NVIDIA 成本/性能路由代理（近半年新起） |
| 6 | [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | 3,127 | Python | MIT | 2025-10-07 | 2026-12-02 🟩 | UIUC 开源 LLM 路由库（cascade+router 训练/评测） |
| 7 | [togethercomputer/MoA](https://github.com/togethercomputer/MoA) | 3,003 | Python | Apache-2.0 | 2024-06-04 | 2025-01-07 🟥 | mixture-of-agents 多模型聚合（非单模型路由，见下注），AlpacaEval 65.1% |
| 8 | [NadirRouter/NadirClaw](https://github.com/NadirRouter/NadirClaw) | 664 | Python | 源码可用(Other) | 2026-02-11 | 2026-12-15 🟩 | 按难度分流的成本优化路由代理 |
| 9 | [withmartian/routerbench](https://github.com/withmartian/routerbench) | 194 | Python | MIT | 2024-03-18 | 2024-06-13 | ROUTERBENCH 路由评测集 |

> 注：togethercomputer/MoA 是「多模型聚合/集束」（mixture-of-agents），不是按请求的单模型「路由」。因你们有 MoA 复合档，故保留作对照，不归入路由算法 baseline。

## 二、网关 / 代理类（star 更高，偏"免费 provider 聚合 + fallback"，非质量路由）

| # | owner/repo | ⭐ | 语言 | License | 创建 | 说明 |
|---|---|---|---|---|---|---|
| 1 | [cheaper-inference/OmniRoute](https://github.com/cheaper-inference/OmniRoute) | 94,701 | TypeScript | MIT | 2026-02-13 | 516 providers / 304 免费模型，smart routing + quota fallback |
| 2 | [tashfeenahmed/freellmapi](https://github.com/tashfeenahmed/freellmapi) | 66,545 | TypeScript | MIT | 2026-04-21 | 87 免费 provider，smart routing + 自动 failover |
| 3 | [BerriAI/litellm](https://github.com/BerriAI/litellm) | 65,236 | Python(Rust core) | Other | 2023-07-27 | 100+ LLM 统一 API，load balancing / cost tracking / guardrails |
| 4 | [QuantumNous/new-api](https://github.com/QuantumNous/new-api) | 53,684 | Go | AGPL-3.0 | 2023-11-10 | 自托管 AI 网关，model routing + 计费 + 访问控制 |
| 5 | [musistudio/claude-code-router](https://github.com/musistudio/claude-code-router) | 38,626 | TypeScript | MIT | 2025-02-25 | agent 本地控制面，跨模型路由 |
| 6 | [decolua/9router](https://github.com/decolua/9router) | 33,520 | JavaScript | MIT | 2026-01-05 | 40+ 免费 provider，auto-fallback + token 压缩 |
| 7 | [deepset-ai/haystack](https://github.com/deepset-ai/haystack) | 27,262 | Python | Apache-2.0 | 2019-11-14 | 编排框架，routing 为组件（非纯路由器） |
| 8 | [lidge-jun/opencodex](https://github.com/lidge-jun/opencodex) | 19,118 | TypeScript | MIT | 2026-06-18 | Codex/Claude Code 通用 provider 代理 |
| 9 | [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway) | 13,522 | TypeScript | MIT | 2023-08-23 | 路由 1,600+ LLM + guardrails |
| 10 | [katanemo/plano](https://github.com/katanemo/plano) | 7,150 | Rust | Apache-2.0 | 2024-07-09 | AI 原生代理，smart LLM routing + observability |
| 11 | [BlockRunAI/ClawRouter](https://github.com/BlockRunAI/ClawRouter) | 6,675 | TypeScript | MIT | 2026-02-03 | agent 原生路由器，<1ms 本地路由 + USDC/x402 支付（本轮新增） |
| 12 | [Continuum-AI-Corp/OrcaRouter-Lite](https://github.com/Continuum-AI-Corp/OrcaRouter-Lite) | 4,296 | Python | MIT | 2026-05-03 | 自托管 LLM 路由器 + 托管安全网，OpenAI 兼容（本轮新增） |
| 13 | [fuxicodex/Fuxi](https://github.com/fuxicodex/Fuxi) | 3,080 | Python | Other | 2026-08-04 | cost-aware 路由 coding agent |
| 14 | [theagentrouter/agent-router](https://github.com/theagentrouter/agent-router) | 2,532 | Go | Apache-2.0 | 2024-10-21 | Envoy Gateway 统一 AI 服务访问 |
| 15 | [APIParkLab/APIPark](https://github.com/APIParkLab/APIPark) | 1,826 | TypeScript | Apache-2.0 | 2024-08-12 | 云原生 AI&API 网关 |

---

## 三、核心「成本-质量路由器」精读

### 1. vllm-project/semantic-router — 6,751★ 最近半年最热"真·语义路由器"
- Go / Apache-2.0 / 2025-08-26 / 极活跃（2026-12-17 仍有提交）。
- 核心：vLLM 团队"开源可编程的模型与算力决策层（decision layer）"。Topics 含 semantic-router、mixture-of-models、llmrouter、ai-gateway、guardrails、vllm。对进入 vLLM 栈的请求按语义/策略路由到不同模型/专家，兼做守卫与推理分发，面向生产 K8s。
- 火因：背靠 vLLM 生态，把"路由"从离线库推向推理网关，2026 年 star 持续大涨。

### 2. weave-os/router — 6,509★ 近半年新起成本-质量路由器（本轮新增）
- Go / Apache-2.0 / 2026-04-27 / 活跃（2026-12-17）。
- 核心："Model router for agentic systems"，按 prompt 路由到合适模型，宣称路由开销 <50ms、改一个 endpoint 即省 40-70% 成本。
- 火因：agentic 系统对「质量-成本」路由的工程需求爆发，半年内冲到 6.5k。

### 3. lm-sys/RouteLLM — 5,784★ 奠基，已停更
- Python / Apache-2.0 / 2024-06-03 / 停更 2024-08-10。**原 `lmsys/RouteLLM` 已迁 `lm-sys`（旧地址 404，已核实）**。
- 核心：偏好标注 + 数据增强训练 strong/weak 二选一路由器（矩阵分解 MF / BERT 分类器 / 相似度加权）；`cost threshold` 在强/弱模型间权衡，输出成本-质量曲线（即帕累托前沿）。后端 OpenAI 兼容/本地 HF。
- 火因：RouteLLM 论文（被引 994，OpenAlex）是方向标准参考实现，后续 router 几乎都拿它当 baseline。
- 与帕累托关系：直接给出 cost-quality Pareto 曲线。

### 4. aurelio-labs/semantic-router — 4,082★ 语义路由奠基库
- Python / MIT / 2023-10-30 / 活跃（2026-12-08）。
- 核心："Superfast AI decision making"（LangChain 生态常用）。embedding 相似度 + 阈值/动态阈值把请求路由到不同 route/工具/模型，多模态。
- 火因："semantic router"概念事实标准之一。

### 5. NVIDIA-NeMo/Switchyard — 3,906★ 近半年新起（2026-05-19）
- Rust / Apache-2.0 / 2026-05-19 / 活跃。
- 核心：LLM 应用在模型与 provider 间路由流量，保持 OpenAI/Anthropic API 兼容；灵活模型选择 + 基准测试 + 成本/性能优化。
- 火因：NVIDIA 官方背书 + Rust 高性能，成本-质量帕累托的工程落地。

### 6. ulab-uiuc/LLMRouter — 3,127★ 学术路由库
- Python / MIT / 2025-10-07 / 活跃（2026-12-02）。
- 核心："An Open-Source Library for LLM Routing"（UIUC），统一路由器训练/评测，覆盖 cascade 与 router 两类范式、RouterBench 评测。
- 火因：SHADOWPREFILL（2611.13176）等系统工作用它做路由引擎（路由 24 个模型对），是"可直接 pip 装来当 baseline"的库。

### 7. togethercomputer/MoA — 3,003★ mixture-of-agents 聚合（非单模型路由）
- Python / Apache-2.0 / 2024-06-04 / 基本停更（2025-01-07）。
- 核心：多层 proposal + aggregator（layer-cake），用开源模型组合逼近大模型（AlpacaEval 65.1%）。**属多模型聚合，非逐请求路由**，对你们 MoA 复合档是参照，不当路由 baseline。

### 8. NadirRouter/NadirClaw — 664★ 近半年新起成本优化路由
- Python / 源码可用(Other, NOASSERTION) / 2026-02-11 / 活跃（2026-12-15）。
- 核心：简单 prompt 路由到便宜/本地模型、复杂 prompt 到高端模型；OpenAI 兼容代理，适配 Claude Code/Codex/Cursor。

### 9. withmartian/routerbench — 194★ 路由基准
- Python / MIT / 2024-03-18。ROUTERBENCH 多 LLM 路由评测集。

---

## 四、2026 年新起 / 明显增长的高星仓

| owner/repo | ⭐ | 创建 | 说明 |
|---|---|---|---|
| cheaper-inference/OmniRoute | 94,701 | 2026-02-13 | 免费 provider 聚合网关 |
| tashfeenahmed/freellmapi | 66,545 | 2026-04-21 | 免费 provider 聚合网关 |
| lidge-jun/opencodex | 19,118 | 2026-06-18 | 多 provider 代理路由 |
| BlockRunAI/ClawRouter | 6,675 | 2026-02-03 | agent 原生路由器（支付） |
| weave-os/router | 6,509 | 2026-04-27 | 成本-质量路由器 |
| Continuum-AI-Corp/OrcaRouter-Lite | 4,296 | 2026-05-03 | 自托管路由器 |
| NVIDIA-NeMo/Switchyard | 3,906 | 2026-05-19 | 成本/性能路由（近半年爆发） |
| fuxicodex/Fuxi | 3,080 | 2026-08-04 | cost-aware 路由 coding agent |
| NadirRouter/NadirClaw | 664 | 2026-02-11 | 难度分流成本优化 |

> 注意：2026 年新起的"免费模型智能路由网关"（OmniRoute 94.7k / freellmapi 66.5k / 9router 33.5k）是 star 增量最大的一类，但主打"免费 provider 聚合 + 自动 fallback/配额路由"，与 RouteLLM 式"成本-质量帕累托"学术路由是两类，已在第二节单独列出。

## 五、结论

1. **成本-质量路由器 Top**：vLLM semantic-router（6.8k，活跃）> weave-os/router（6.5k，活跃）> RouteLLM（5.8k，停更）> aurelio semantic-router（4.1k）> Switchyard（3.9k，活跃）> LLMRouter（3.1k，活跃）。
2. **网关/代理类 star 更高但算法不同**：OmniRoute 94.7k / freellmapi 66.5k / LiteLLM 65.2k / new-api 53.7k / claude-code-router 38.6k / 9router 33.5k / Portkey 13.5k / plano 7.2k。
3. **可当 baseline 直接复现的**：RouteLLM、LLMRouter（UIUC）、routerbench、CodeRouteBench（论文仓）。
4. **需进一步核实**：Switchyard / LLMRouter / vLLM semantic-router / weave-os 的具体路由信号与策略细节；NadirClaw、Fuxi 的 "Other"（NOASSERTION）源码可用 license 具体条款；HybridInfer 是否更名。

> 本轮复核（2026-12-18）：全量 star/语言/License/创建/最近提交 已按 GitHub API 重新核实并更新；修正了 NadirClaw(664) 与 routerbench(194) 的排序倒置；将 MoA 明确标注为「聚合非路由」；新增 weave-os/router、BlockRunAI/ClawRouter、Continuum-AI-Corp/OrcaRouter-Lite 三仓。