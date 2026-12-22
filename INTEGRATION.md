# INTEGRATION.md — 论文支撑的低星仓库 ↔ baseline-papers 整合

> 目标：把「只有论文支撑、star 低甚至 0★」的官方/社区代码仓库，与 `baseline-papers` 的 125 篇 notes 逐篇对上，回答「这篇论文有没有公开代码、代码仓库在哪、star 多少、是什么拓扑、能不能当基线」。
>
> 本文件只登记事实与链接，**不新增实现、不恢复任何已删除的实现**。

---

## 一、纳入标准与「高星池」的关系

### 1.1 低星纳入标准（本轮新口径）

| 规则 | 内容 |
|---|---|
| **不再只看 star** | 之前只按 `>1k` 高星筛（RouteLLM / LLMRouter / vLLM semantic-router 等），漏掉了有论文支撑的低星/社区实现。 |
| **改为「有论文支撑都可纳入」** | **低星（含 0★）也可纳入，条件是「论文官方代码 / 论文配套社区实现」**存在且可定位到 GitHub 仓库。 |
| **论文支撑的判定** | 以 `baseline-papers/notes/<arxiv-id>-<简称>.md` 里「代码实现」字段为准：`✅官方` / `✅可跑` / `✅复现包` 算「有论文支撑代码」；`无 / 404 / 无公开代码` 算「暂无公开代码」。 |
| **star 口径不变** | **实测精确或标「待核实」，绝不编数**（红线）。拿得到 API/shields.io 值就写实值，拿不到写「待核实」。 |
| **分门别类不变** | 「研究型路由算法库」与「含路由能力的网关」仍分开；低星论文代码仓库单列一类（§C），不与高星研究型基线（§A）、网关（§B）混编。 |

### 1.2 与高星池的关系（一个调研、两个维度）

- **高星池（`REPOS.md` §A + §B）**：GitHub `sort=stars` 检索到的「最多 star 的模型路由代码仓」，代表**工程热度**。研究型路由库 3k~7k、网关类动辄几万 star。
- **低星论文代码池（本文件 §C + `baseline-papers/`）**：按**论文**反查官方/社区代码，代表**学术可复现性**。多为 0~数十 star（2026 新论文刚发布、代码刚开源）。
- **两者**互补：高星池里的「可作基线的研究型库」多是 2024/2025 奠基工作（RouteLLM、LLMRouter）；低星论文代码池覆盖 2026 端边云/端端新论文（Hera、PACE、ConsRoute、BABR…），是 `device-router-bench` 的端边云直接可比来源。二者**不混编**，分别列清单。

---

## 二、12 篇端边云/端端论文 ↔ 代码仓库对照表

> 论文即 `baseline-papers` 归类为「端边云模型/服务路由」的 12 篇（与其 `INDEX.md` 第一节、`审视与选型修订.md` §2.1 一致）。notes 链接指向 baseline-papers 仓库 `master` 分支。
>
> 「本地参考实现」= `baseline-papers/implementations/` 下的离线参考实现（lead 实现，自带 pytest，fidelity 边界见各目录 README），**不是**上游官方仓库。

| # | 论文 | arXiv | 官方/社区代码仓库 | star（实测） | 拓扑 | 语言 / license / 活跃 | 本地参考实现 | 能否作基线 |
|---|---|---|---|---|---|---|---|---|
| 1 | **Hybrid-LLM** | [2404.14618](https://arxiv.org/abs/2404.14618) · ICLR'24 · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2404.14618-Hybrid-LLM.md) | 无公开官方代码 | — | edge-cloud 两层 | — / — / — | ✅ [hybrid-llm](https://github.com/meijamke/baseline-papers/tree/master/implementations/hybrid-llm) | ✅ 端边云（edge-cloud 阈值路由） |
| 2 | **ConsRoute** | [2603.21237](https://arxiv.org/abs/2603.21237) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2603.21237-ConsRoute.md) | 无公开代码 | — | 端边云三层 | — / — / — | ✅ [consroute](https://github.com/meijamke/baseline-papers/tree/master/implementations/consroute) | ✅ 端边云（三层 3D 齐全） |
| 3 | **Hera** | [2605.24598](https://arxiv.org/abs/2605.24598) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2605.24598-Hera.md) | 无公开代码 | — | device-cloud 两层 | — / — / — | ✅ [hera](https://github.com/meijamke/baseline-papers/tree/master/implementations/hera) | ✅ 端边云（device-cloud step 级） |
| 4 | **PACE** | [2609.10372](https://arxiv.org/abs/2609.10372) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2609.10372-PACE.md) | 无公开仓库 | — | edge-cloud 三级级联 | — / — / — | ✅ [pace](https://github.com/meijamke/baseline-papers/tree/master/implementations/pace) | ✅ 端边云（latency-aware PTFR） |
| 5 | **BABR** | [2612.02027](https://arxiv.org/abs/2612.02027) · AAAI'27 · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2612.02027-BABR.md) | ✅ 官方 [XLIAaron/BABR](https://github.com/XLIAaron/BABR) | **0** | 端-云-人级联 | Python / 无(未声明) / 2026-12-02 | ✅ [babr](https://github.com/meijamke/baseline-papers/tree/master/implementations/babr) | ✅ 端边云（多阶段级联 + 证书） |
| 6 | **Pro-Router** | [2608.28726](https://arxiv.org/abs/2608.28726) · AAAI'27 · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2608.28726-Pro-Router.md) | ✅ 官方 [xinyuangui2/pro-router](https://github.com/xinyuangui2/pro-router) | **0** | 边缘-云两层（多模态） | Python / Apache-2.0 / 2026-12-02 | —（官方可直接 demo） | ⚠️ P2 观察（成本轴缺位、verifier 不可迁移） |
| 7 | **HybridInfer** | [2609.30270](https://arxiv.org/abs/2609.30270) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2609.30270-HybridInfer.md) | 声称 [SimranKoul2026/HybridInfer](https://github.com/SimranKoul2026/HybridInfer) 但 **404** | 404 | 端边云三层 | — / — / — | — | ❌ 不可（代码 404、样本极小） |
| 8 | **Self-REF** | [2410.13284](https://arxiv.org/abs/2410.13284) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2410.13284-Self-REF.md) | 无公开代码 | — | 端边云结构（可退化端端） | — / — / — | — | ❌ 不可（无代码；需置信 token/logprobs） |
| 9 | **RSI-Router** | [2609.34712](https://arxiv.org/abs/2609.34712) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2609.34712-RSI-Router.md) | 无公开代码/权重 | — | 端边云两档（subtask 级） | — / — / — | — | ❌ 不可（无代码） |
| 10 | **Feasibility-Condition** | [2611.05394](https://arxiv.org/abs/2611.05394) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2611.05394-Feasibility-Condition.md) | 无（position paper） | — | 端边云三层理论 | — / — / — | — | ❌ 不可（无数值/无实现） |
| 11 | **Delegent** | [2611.33098](https://arxiv.org/abs/2611.33098) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2611.33098-Delegent.md) | ✅ 官方 [castorini/delegent](https://github.com/castorini/delegent) | **14** | 端-云多 agent harness | Python / Apache-2.0 / 2026-11-25 | — | ⚠️ 可作基线（官方代码，但非经典成本-延迟路由器） |
| 12 | **Structure-Aware-Uncertainty** | [2612.22031](https://arxiv.org/abs/2612.22031) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2612.22031-Structure-Aware-Uncertainty.md) | ✅ 复现包（匿名 [4open.science](https://anonymous.4open.science/r/Structure-aware-uncertainty-FBD3/)，非 GitHub） | — | 端-云 coding-agent | — / — / — | — | ⚠️ 可作基线（复现包，非 GitHub star 无意义） |

> star / 语言 / license / 活跃来源与日期：均 2026-12-22 GitHub API `repositories` 端点实测（`stargazers_count` / `language` / `license.spdx_id` / `pushed_at`）。「活跃」列 = 最近一次 `pushed_at` 日期；无 license 文件则标「无(未声明)」。不编数。

---

## 三、逐篇代码可得性说明（诚实标注）

### ✅ 有论文支撑代码（可直接定位到仓库）

1. **BABR（2612.02027）**：官方 `XLIAaron/BABR`（notes 标 ✅官方，仓库存在；未实测运行）。官方实现依赖 `pandas/scipy/sklearn/pyarrow` 且需 `canonical_{mmlu,hotpotqa}.parquet`（未随仓库发布）+ GPU/API 预处理；`baseline-papers/implementations/babr` 因此把其路由算法核心用纯 `numpy` 重写（fidelity 边界见该目录 README）。
2. **Pro-Router（2608.28726）**：官方 `xinyuangui2/pro-router`（Apache-2.0，0★）。notes 标「能跑」：`pip install` 仅需 NumPy、demo 无 GPU 可跑；train/serving 需 `[train]` 与 Ray+vllm；释出的 verifier 权重只在 Qwen2.5-VL-7B 训练、不可迁移其他小模型。
3. **Delegent（2611.33098）**：官方 `castorini/delegent`（正文明文给出，未实测运行）。多智能体 harness（本地 SLM + 云端 frontier），非训练式 router。
4. **Structure-Aware-Uncertainty（2612.22031）**：匿名复现包 4open.science（非 GitHub）。端-云 coding-agent 路由。

### ❌ 暂无公开代码（标「无公开代码 / 待核实」）

5. **Hybrid-LLM（2404.14618）**：notes 判定「无公开代码」；论文正文/附录无代码链接或开源声明。已由本地参考实现覆盖。
6. **ConsRoute（2603.21237）**：notes 判定「无公开代码」。已由本地参考实现覆盖。
7. **Hera（2605.24598）**：notes 判定「无」。已由本地参考实现覆盖。
8. **PACE（2609.10372）**：notes 判定「无公开仓库」（正文无 GitHub/代码 URL）。已由本地参考实现覆盖。
9. **Self-REF（2410.13284）**：notes 判定「无公开代码」（正文/附录无代码链接或开源声明）。
10. **RSI-Router（2609.34712）**：notes 判定「无 GitHub/代码 URL，未见代码/权重发布」。
11. **HybridInfer（2609.30270）**：notes 判定「声称 `SimranKoul2026/HybridInfer` 但实测 404」。

> 以上「无公开代码」均为 `baseline-papers` notes 逐篇全文核对后的结论，**本轮另以 arXiv 编号（`2404.14618` / `2603.21237` / `2605.24598` / `2609.10372` / `2410.13284` / `2609.34712`）在 GitHub 检索复核，均无同名/对应仓库**，与 notes 一致；若未来新出现社区复现再行补录，防止 star/URL 编造。

---

## 四、已删除的 implementations 保持删除

- 用户 2026-12-22 决定：`baseline-repos/implementations/`（6 个路由算法实现，含 `routellm` / `llmrouter` / `semantic-router` / `switchyard` / `vllm-semantic-router` / `weave-router`）**已全部删除**；`baseline-papers/implementations/` 的 P1 三个纯云端实现（`routerdc` / `adp-ht` / `routeweaver`）**也已删除**。
- 本文件与后续任何工单**均不恢复**这些已删除实现。`baseline-papers/implementations/` 现只保留 5 个端边云直接可比基线（ConsRoute / Hybrid-LLM / Hera / PACE / BABR），在 §二 表中以「本地参考实现」列引用，不视为上游官方仓库。

---

## 五、与 baseline-papers 的对应关系 + 后续

- 本文 §二 的 12 篇，与 `baseline-papers/INDEX.md` 第一节「端边云模型/服务路由」逐篇一致；notes 链接为权威口径来源（质量/成本/延迟定义均引论文原文）。
- 低星代码仓库的「是否可作基线」判定，遵循 `baseline-papers` 红线：**能做端边云(质量-成本-延迟)的去掉成本轴自动能做端端(质量-延迟)**；只做质量-成本无延迟的，需在 `device-router-bench` 补测延迟。
- 待补：HybridInfer 是否更名（现 `SimranKoul2026/HybridInfer` 404）；`RLCascadeRouter` 是否有 GitHub 社区复现（原 `REPOS.md` §E 已列）；`Self-REF`/`RSI-Router` 等 6 篇本轮按 arXiv 编号检索仍无仓库，若未来新开源再补录。