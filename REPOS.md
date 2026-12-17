# 模型路由仓库清单（分门别类 · star 已核实）

## A. 研究型「模型路由算法」库（可作算法基线）

| 仓库 | Star | 创建 | 说明 | 端边云/端端相关度 |
|---|---|---|---|---|
| [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM) | **5.8k** | 2024 | LLM 路由器框架与评测：矩阵/MLP/LLM-judge 路由器 + 公开路由数据，是「学习式路由」的经典对照 | 高（路由算法基线，服务级路由） |
| [ulab-uiuc/LLMRouter](https://github.com/ulab-uiuc/LLMRouter) | **3.1k** | 2025-10 | "An Open-Source Library for LLM Routing"，开源 LLM 路由库（GraphPlanner 同组） | 高（路由算法基线） |

## B. LLM 网关 / 平台（含路由，但非研究型路由算法 → 广义参考）

| 仓库 | Star | 说明 |
|---|---|---|
| [tashfeenahmed/freellmapi](https://github.com/tashfeenahmed/freellmapi) | **66k** | 免费 LLM provider 聚合 + smart routing / auto failover（网关） |
| [BerriAI/litellm](https://github.com/BerriAI/litellm) | **65k** | LLM 网关/代理，内置成本路由、fallback、多 provider 池化 |
| [QuantumNous/new-api](https://github.com/QuantumNous/new-api) | **54k** | 自托管 AI 网关，model routing + 用量/成本统计 |
| [decolua/9router](https://github.com/decolua/9router) | **33k** | AI 编码网关，auto-fallback + token 节省 |
| [deepset-ai/haystack](https://github.com/deepset-ai/haystack) | **27k** | AI 编排框架（含 routing 组件，非专一路由算法） |

> 说明：以上是「含路由能力的网关/框架」，符合「广义模型路由」，但**不是端边云/端端的模型路由算法**，故单列，不混入基线。

## C. 2026 论文配套代码（端边云/端端相关，星数低但时效强）

| 仓库 | Star | 对应论文 | 说明 |
|---|---|---|---|
| [ulab-uiuc/GraphPlanner](https://github.com/ulab-uiuc/GraphPlanner) | **25** | GraphPlanner（2604.23626, ICLR 2026） | agentic routing MDP 官方实现 |
| [xinyuangui2/pro-router](https://github.com/xinyuangui2/pro-router) | **0** | Pro-Router（2608.28726） | token 级渐进 + 端云自适应 serving |
| [SimranKoul2026/HybridInfer](https://github.com/SimranKoul2026/HybridInfer) | 待核实 | HybridInfer（2609.30270） | 三层真机 RL 路由（shields 查询 repo not found，可能更名） |

## D. 参考仓库（本项目自身，非基线）

| 仓库 | 说明 |
|---|---|
| [meijamke/edge-router](https://github.com/meijamke/edge-router) | 端边云：零训练分层路由（端端 Wilson/共识 + 端云 ACI/θ 阈值） |
| [meijamke/AgentRouter](https://github.com/meijamke/AgentRouter) | 端端：learning-to-rank 跨设备路由 + 实例选择层 |

## E. 待补（网络/限流恢复后）

- HybridInfer 精确 star / 是否更名。
- RLCascadeRouter、Hera、ConsRoute 是否有 GitHub 社区复现（随精读 agent 一并核查）。
- 补充「edge-cloud / device-cloud / on-device routing」等更贴切关键词的专项检索（本轮已用 `llm router` 主查，端边云专项见论文检索关键词）。
