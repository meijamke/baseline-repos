# 模型路由仓库清单（分门别类 · star 2026-12-18 已复核）

## A. 研究型「模型路由算法」库 / 质量-成本路由器（可作算法基线）

| 仓库 | Star | 创建 | 说明 | 端边云/端端相关度 |
|---|---|---|---|---|
| [vllm-project/semantic-router](https://github.com/vllm-project/semantic-router) | **6.8k** | 2025-08 | vLLM 团队"模型与算力决策层"（Go），语义路由进推理网关 | 高（决策层/语义路由接口） |
| [weave-os/router](https://github.com/weave-os/router) | **6.5k** | 2026-04 | 按 prompt 的 agentic 路由器（Go），<50ms、成本降 40-70% | 高（成本-质量路由 baseline） |
| [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM) | **5.8k** | 2024 | LLM 路由器框架与评测：矩阵/MLP/LLM-judge 路由器 + 公开路由数据，是「学习式路由」的经典对照 | 高（路由算法基线，服务级路由） |
| [aurelio-labs/semantic-router](https://github.com/aurelio-labs/semantic-router) | **4.1k** | 2023-10 | embedding 相似度语义路由库（多模态、LangChain 生态） | 高（语义路由/决策层接口） |
| [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | **3.1k** | 2025-10 | "An Open-Source Library for LLM Routing"，开源 LLM 路由库（GraphPlanner 同组） | 高（路由算法基线） |

> 说明：togethercomputer/MoA 是「多模型聚合」非「路由」，不列入本类（供 MoA 复合档对照，见 survey.md）。

## B. LLM 网关 / 平台（含路由，但非研究型路由算法 → 广义参考）

| 仓库 | Star | 说明 |
|---|---|---|
| [cheaper-inference/OmniRoute](https://github.com/cheaper-inference/OmniRoute) | **94.7k** | 免费 provider 聚合 + smart routing / quota fallback（网关） |
| [tashfeenahmed/freellmapi](https://github.com/tashfeenahmed/freellmapi) | **66.5k** | 免费 LLM provider 聚合 + smart routing / auto failover（网关） |
| [BerriAI/litellm](https://github.com/BerriAI/litellm) | **65.2k** | LLM 网关/代理，内置成本路由、fallback、多 provider 池化 |
| [QuantumNous/new-api](https://github.com/QuantumNous/new-api) | **53.7k** | 自托管 AI 网关，model routing + 用量/成本统计 |
| [musistudio/claude-code-router](https://github.com/musistudio/claude-code-router) | **38.6k** | agent 本地控制面，跨模型路由 |
| [decolua/9router](https://github.com/decolua/9router) | **33.5k** | AI 编码网关，auto-fallback + token 节省 |
| [deepset-ai/haystack](https://github.com/deepset-ai/haystack) | **27.3k** | AI 编排框架（含 routing 组件，非专一路由算法） |
| [lidge-jun/opencodex](https://github.com/lidge-jun/opencodex) | **19.1k** | Codex/Claude Code 通用 provider 代理 |
| [Portkey-AI/gateway](https://github.com/Portkey-AI/gateway) | **13.5k** | 路由 1,600+ LLM + guardrails |
| [katanemo/plano](https://github.com/katanemo/plano) | **7.2k** | AI 原生代理，smart LLM routing + observability |
| [BlockRunAI/ClawRouter](https://github.com/BlockRunAI/ClawRouter) | **6.7k** | agent 原生路由器 + USDC/x402 支付（网关/代理） |
| [Continuum-AI-Corp/OrcaRouter-Lite](https://github.com/Continuum-AI-Corp/OrcaRouter-Lite) | **4.3k** | 自托管 LLM 路由器 + 托管安全网 |
| [duolahypercho/codex-router](https://github.com/duolahypercho/codex-router) | **4.0k** | Codex 外部模型路由（Kimi OAuth/DeepSeek），含安全迁移与回滚 |
| [fuxicodex/Fuxi](https://github.com/fuxicodex/Fuxi) | **3.1k** | cost-aware 路由 coding agent |
| [theagentrouter/agent-router](https://github.com/theagentrouter/agent-router) | **2.5k** | Envoy Gateway 统一 AI 服务访问 |
| [APIParkLab/APIPark](https://github.com/APIParkLab/APIPark) | **1.8k** | 云原生 AI&API 网关 |

> 说明：以上是「含路由能力的网关/框架/代理」，符合「广义模型路由」，但**不是端边云/端端的模型路由算法**，故单列，不混入基线。

## C. 2026 论文配套代码（端边云/端端相关，星数低但时效强）

| 仓库 | Star | 对应论文 | 说明 |
|---|---|---|---|
| [ulab-uiuc/GraphPlanner](https://github.com/ulab-uiuc/GraphPlanner) | **25** | GraphPlanner（2604.23626, ICLR 2026） | agentic routing MDP 官方实现 |
| [xinyuangui2/pro-router](https://github.com/xinyuangui2/pro-router) | **0** | Pro-Router（2608.28726） | token 级渐进 + 端云自适应 serving |
| [SimranKoul2026/HybridInfer](https://github.com/SimranKoul2026/HybridInfer) | 待核实 | HybridInfer（2609.30270） | 三层真机 RL 路由（GitHub API 404，可能更名/未公开） |

## D. 参考仓库（本项目自身，非基线）

| 仓库 | 说明 |
|---|---|
| [meijamke/edge-router](https://github.com/meijamke/edge-router) | 端边云：零训练分层路由（端端 Wilson/共识 + 端云 ACI/θ 阈值） |
| [meijamke/AgentRouter](https://github.com/meijamke/AgentRouter) | 端端：learning-to-rank 跨设备路由 + 实例选择层 |
| [meijamke/xrouter-bandit](https://github.com/meijamke/xrouter-bandit) | LinUCB/Thompson bandit + pareto（与上两仓并列的三仓之一） |
| [meijamke/device-router-bench](https://github.com/meijamke/device-router-bench) | DeviceRouterBench 评测基准（三仓之一） |

## E. 待补（网络/限流恢复后）

- HybridInfer 精确 star / 是否更名（已确认 GitHub 上 404）。
- RLCascadeRouter、Hera、ConsRoute 是否有 GitHub 社区复现（随精读 agent 一并核查）。
- 已检索但暂未单列的高星项：`edison7009/EchoBird`(3.6k，AI 桌面应用)、`higress-group/HiRoute`(0.5k)、`NVIDIA-AI-Blueprints/llm-router`(0.4k)、`RouteWorks/RouterArena`(0.2k，路由评测框架/榜单)——多为桌面应用/工具/参考实现，与本仓「路由算法基线」目标不同，故不混编。（`duolahypercho/codex-router` 为 4.0k 路由代理，已归入 §B。）
- 补充「edge-cloud / device-cloud / on-device routing」等更贴切关键词的专项检索（本轮已用 `llm router` 主查，端边云专项见论文检索关键词）。