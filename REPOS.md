# 模型路由仓库清单（按 star 分级）

## A. 经典 / 高星（长期基线，早于 2026）

| 仓库 | Star | 说明 | 与本项目相关度 |
|---|---|---|---|
| [lm-sys/RouteLLM](https://github.com/lm-sys/RouteLLM) | **5.8k**（已核实） | LLM 路由器框架与评测：矩阵/MLP/LLM-judge 多种路由器、公开路由数据，是「学习式路由」的经典对照 | 高（学习式路由基线） |
| [BerriAI/litellm](https://github.com/BerriAI/litellm) | 数万（网关，精确值待核实） | LLM 网关/代理，内置成本路由、fallback、多 provider 池化；「路由」是其中一项能力而非研究型路由器 | 中（成本路由参考） |

## B. 2026 论文配套代码（最近半年，星数低但时效强）

| 仓库 | Star | 对应论文 | 说明 |
|---|---|---|---|
| [ulab-uiuc/GraphPlanner](https://github.com/ulab-uiuc/GraphPlanner) | 待核实（新） | GraphPlanner（2604.23626, ICLR 2026） | agentic routing MDP 官方实现 |
| [xinyuangui2/pro-router](https://github.com/xinyuangui2/pro-router) | 0（极新） | Pro-Router（2608.28726） | token 级渐进 + 端云自适应 serving |
| [SimranKoul2026/HybridInfer](https://github.com/SimranKoul2026/HybridInfer) | 待核实（可能更名） | HybridInfer（2609.30270） | 三层真机 RL 路由 + Android 测量 harness |

## C. 近期低星但相关（GitHub API 首批检索结果，2026 年创建/活跃）

| 仓库 | Star | 说明 |
|---|---|---|
| [cebernic/deepnow](https://github.com/cebernic/deepnow) | 53 | Go 高性能 LLM 计算网关/路由，多模型池化 + 级联最优路由 |
| [ymoslem/awesome-llm-routing-cascading](https://github.com/ymoslem/awesome-llm-routing-cascading) | 7 | 动态模型路由与级联综述的配套清单 |
| [desenyon/modelrouter](https://github.com/desenyon/modelrouter) | 4 | Go 模型路由网关：feature→policy→circuit→cascade |
| [sid-stack001/FluxRouter](https://github.com/sid-stack001/FluxRouter) | 2 | Python 复杂度感知路由层：分类 prompt → 级联快/强模型 |

## D. 参考仓库（本项目自身，非基线）

| 仓库 | 说明 |
|---|---|
| [meijamke/edge-router](https://github.com/meijamke/edge-router) | 零训练分层路由（端端 Wilson/共识 + 端云 ACI/θ 阈值），15 工单 + 141 测试 |
| [meijamke/AgentRouter](https://github.com/meijamke/AgentRouter) | learning-to-rank 跨设备路由 + 实例选择层三层分工 |

## E. 待补（网络/限流恢复后）

- LiteLLM、GraphPlanner、HybridInfer 的精确 star 数。
- 检索「edge-cloud / on-device routing / distributed LLM inference」等更贴切的端边云仓库（如 Petals、各类 device-cloud 协同推理库）。
- 确认 RLCascadeRouter / Hera 是否已有社区复现仓库。