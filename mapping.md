# 代码仓 ↔ 你们现有三仓 · 对照与吸收建议

> 对照对象（本地已读）：`agent-router`（AgentRouter）、`xrouter-bandit`（LinUCB/Thompson bandit + pareto）、`DeviceRouterBench`（评测基准）。

## 一、你们缺什么、这些仓补什么

| 你们的缺口 | 对应仓库 | 吸收点 |
|---|---|---|
| 缺一个"标准成本-质量路由器 baseline" | lm-sys/RouteLLM、ulab-uiuc/LLMRouter、weave-os/router | 直接 pip/克隆当 baseline，画进你们帕累托图（weave-os/router 为 2026 新起的 Go 成本-质量路由器，6.5k） |
| 缺"语义路由/决策层"的工程接口参照 | vllm-project/semantic-router、aurelio-labs/semantic-router | 借鉴"可编程决策层 + 路由信号抽象"的接口设计 |
| 缺"成本/性能路由代理"的工程参照 | NVIDIA-NeMo/Switchyard、katanemo/plano | 借鉴 Rust 高性能代理 + 成本/性能权衡策略 |
| 缺统一评测基准 | withmartian/routerbench、RouteWorks/RouterArena（+论文 CodeRouteBench/LLMRouterBench） | 统一评测口径（RouterArena 提供标准化数据集/指标/自动评测框架 + 在线榜单） |
| 缺"多模型聚合"参照（你们 MoA 复合档） | togethercomputer/MoA | 对照你们的 M3.5 MoA 复合档 |
| 网关类（LiteLLM/new-api/OmniRoute/9router 等） | — | 与你们目标不同，仅借鉴接口/fallback 工程，不做 |

## 二、吸收优先级

**P0（先做）**
1. 把 **RouteLLM + LLMRouter** 作为 baseline 装进 `xrouter-bandit` 的离线回放/OPE 里，与你们八版 bandit 同图对拍。
2. 用 **routerbench / CodeRouteBench / LLMRouterBench** 统一评测口径（AIQ + 成本-质量前沿）。

**P1**
3. 研究 **vLLM semantic-router 的"决策层"接口**，看能否抽象出你们"实例选择层"的通用接口（模型@设备 vs 语义路由的对照）。
4. **Switchyard/plano** 的 Rust 代理做性能参照——你们 score 前向已 0.095–0.134ms，可对标其路由开销。

**P2（视野）**
5. 网关类只取工程接口思想（fallback、配额、token 压缩），不跟"免费 provider 聚合"路线。

## 三、下一步：实现 → 评测 → 帕累托前沿（与论文仓 mapping.md 合并执行）

1. **实现**：xrouter-bandit 加 ADP-HT 预算 bandit（`bandit_budget.py`）；AgentRouter 加 CoSTA 式历史上下文进 score 输入。
2. **baseline 对齐**：RouteLLM、LLMRouter、Random、Always-Strong、Oracle 全上同一张图。
3. **评测**：DeviceRouterBench / LLMRouterBench / CodeRouteBench 口径，输出 AIQ + hypervolume + CARS。
4. **帕累托前沿**：一张图叠加你们现有 + 新实现 + 论文/仓 baseline，标 AIQ 与 hypervolume，并附 routeability 诊断（先证明"路由可行"）。

> 说明：本仓与 `model-routing-papers/` 是"一个调研、两个维度"的关系；实现/评测的最终落点仍是你们现有三仓，不在本调研仓内直接改代码。