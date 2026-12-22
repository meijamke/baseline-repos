# BENCHMARKS.md — 路由评测基准仓库整理（指导 DeviceRouterBench）

> 目标：把 GitHub 上能找到的路由评测基准仓库 + 对应论文整理成一张表，判明「每个基准测什么、怎么用、对 DeviceRouterBench 有什么启发与差距」。
>
> 与 `baseline-papers` 的 benchmark 类 notes（`notes/2403.12031-RouterBench.md`、`notes/2601.07206-LLMRouterBench.md`、`notes/2605.18859-TwinRouterBench.md`、`notes/2612.10245-CodeRouteBench.md`、`notes/2611.28099-VidRouteBench.md`、`notes/2611.34825-RouteabilityBench.md`、`notes/2610.26511-RouterWorld.md`）互补交叉引用：**本文只列仓库级事实（URL/star/如何使用），论文口径细节以 notes 为准**。

---

## 一、范围与口径

- 只收「**评测基准 / 榜单 / 评测框架**」仓库，不收「路由算法实现」仓库。
- star **实测精确或标「待核实」**，不编数（红线）；star/语言/license/活跃均 2026-12-22 GitHub API 实测（「活跃」= 最近 `pushed_at`）。
- 每个基准给出：名称 / URL / star / 对应论文 / **评测维度（质量-成本-延迟）** / **指标** / **数据规模** / **如何使用** / **对 DeviceRouterBench 的启发与差距**。

---

## 二、基准仓库对照表（速览）

| 基准 | 仓库 URL | star（实测） | 对应论文 | 维度 | 核心指标 | 数据规模 |
|---|---|---|---|---|---|---|
| **RouterBench** | [withmartian/routerbench](https://github.com/withmartian/routerbench)（Python/MIT，2024 停更） | **194** | [2403.12031](https://arxiv.org/abs/2403.12031) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2403.12031-RouterBench.md) | 质量×成本（延迟缺失） | AIQ、NDCH 前沿 | 405,467 样本 / 11 模型 / 8 数据集 / 64 任务 |
| **RouterArena** | [RouteWorks/RouterArena](https://github.com/RouteWorks/RouterArena)（Python/Apache-2.0，活跃 2026-12-14） | **170** | 待核实（路由评测框架/榜单） | 待核实 | 标准化数据集/指标/自动评测 + 在线榜单 | 待核实 |
| **RouterEval** | [MilkThink-Lab/RouterEval](https://github.com/MilkThink-Lab/RouterEval)（Python/MIT，活跃 2026-06） | **126** | [2503.10657](https://arxiv.org/abs/2503.10657) | 质量×成本（路由 LLM 选择） | 基线路由器（kNN/MLP/oracle/random/RoBERTa）指标 | 12 LLM 评测 / 8,500+ LLM / 2 亿+ 数据记录 |
| **LLMRouterBench** | [ynulihao/LLMRouterBench](https://github.com/ynulihao/LLMRouterBench)（Python/NOASSERTION，活跃 2026-12-21） | **151** | [2601.07206](https://arxiv.org/abs/2601.07206) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2601.07206-LLMRouterBench.md) | 质量×成本（延迟≈第三轴） | AvgAcc、Gain@B、Gap@O、CostSave、ParetoDist | 400K+ 实例 / 21 数据集 / 33 模型 |
| **CodeRouteBench** | [sangfor-ai-infra-research/CodeRouteBench](https://github.com/sangfor-ai-infra-research/CodeRouteBench)（Python/MIT，12-08 新建） | **0** | [2612.10245](https://arxiv.org/abs/2612.10245) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2612.10245-CodeRouteBench.md) | 质量×成本（延迟缺失） | AIQ（成本-质量前沿下面积） | 2000 编码请求 / 14 rubric |
| **TwinRouterBench** | [CommonstackAI/TwinRouterBench](https://github.com/CommonstackAI/TwinRouterBench)（Python/Apache-2.0，活跃 2026-12-20） | **37** | [2605.18859](https://arxiv.org/abs/2605.18859) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2605.18859-TwinRouterBench.md) | 质量×成本（延迟缺失） | RowPass/RowExact/TrajPass、resolve rate、realized spend | 静态 970 prefix/520 实例 + 动态 SWE-bench 500（锁定 100） |
| **VidRouteBench** | [dayuwang401/VidRouteBench](https://github.com/dayuwang401/VidRouteBench)（Python/Apache-2.0，11-26 停更） | **302** | [2611.28099](https://arxiv.org/abs/2611.28099) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2611.28099-VidRouteBench.md) | 多目标质量×成本（延迟缺失） | 9 维质量 + hypervolume | 27,110 clips / 16 arm（非 LLM，视频） |
| **RAP / RouteabilityBench** | 同名仓库 [sebastianlu0414/RouteabilityBench](https://github.com/sebastianlu0414/RouteabilityBench)（0★、空仓库，疑似非官方） | **0** | [2611.34825](https://arxiv.org/abs/2611.34825) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2611.34825-RouteabilityBench.md) | 路由可行性审计 | D1–D5 诊断、gap closure、regret | 66 模型 × HELM 分数 |
| **RouterWorld** | 无 GitHub URL（论文称「Code 公开」，正文未给 URL） | 待核实 | [2610.26511](https://arxiv.org/abs/2610.26511) · [notes](https://github.com/meijamke/baseline-papers/blob/master/notes/2610.26511-RouterWorld.md) | **质量×延迟**（去货币成本，端端口径） | Acc@1、DCG、L-DCG、Acc@1-L | 371k 单轮 + 76k 多轮 agentic |

> star / 语言 / license / 活跃：2026-12-22 GitHub API 实测（`stargazers_count` / `language` / `license.spdx_id` / `pushed_at`）。「待核实」= 本轮未拿到实值，不编数。

---

## 三、逐基准说明（对 DeviceRouterBench 的启发与差距）

### 1. RouterBench（withmartian/routerbench，194★）
- **是什么**：首个标准化多 LLM 路由评测框架 + 预生成推理结果库。把路由器抽象为「成本-质量平面上的点」，用**非递减凸包 NDCH + AIQ 单一指标**比较。
- **维度/指标**：质量-成本 2D；`AIQ = (1/(c_max−c_min)) ∫ NDCH dc`。**延迟缺失**（论文 Limitations 自认）。
- **数据规模**：405,467 样本 / 11 模型（另 3 RAG 专用）/ 8 数据集（MMLU/GSM8K/HellaSwag/ARC/Winogrande/MBPP/MT-Bench/RAG）/ 64 任务。
- **如何使用**：粘贴/克隆后加载其预生成 `RouterBench` 数据集，把你的路由器喂进评估脚本，比对 NDCH 与 AIQ。仓库 2024-06 后停更。
- **启发/差距**：AIQ 是 DeviceRouterBench 可直接复用的「成本-质量前沿归一化面积」指标；但**无延迟轴、云端 API 模型口径**，DeviceRouterBench 需补上设备级延迟后才是「设备路由」的 AIQ。

### 2. RouterArena（RouteWorks/RouterArena，170★）
- **是什么**：路由评测框架 + 在线榜单（mapping.md 记为「标准化数据集/指标/自动评测框架 + 在线榜单」）。Apache-2.0，活跃（2026-12-14 仍提交）。
- **待核实**：对应论文、评测维度、数据规模需读仓库 README 进一步核对（本仓 notes 尚无该库单篇核对）。

### 3. RouterEval（MilkThink-Lab/RouterEval，126★）
- **是什么**：「Routing LLMs to Explore Model-level Scaling Up」官方基准（arXiv 2503.10657）。提供 ready-to-use router 数据集 + leaderboard + 预计算 embedding + 基线路由器（`knn`/`mlp`/`oracle`/`random`/`r_o`/`C-RoBERTa-cluster`/`RoBERTa-MLC`）。
- **维度/指标**：路由 LLM 选择（质量×成本）；指标由 `test_router.py` 输出（`mu/vb/ep`），逐字口径待读论文核实。
- **数据规模**：12 个 LLM 评测系列 / 8,500+ LLM / 2 亿+ 条数据记录。
- **如何使用**：下载 `router_dataset` → `quick_start.ipynb` 建简单 router → `test_router.py` 换 baseline 训测。
- **启发/差距**：数据规模（2 亿记录）是现有基准里最大的，DeviceRouterBench 可对照其「路由 LLM 大规模榜单」的数据组织；但同样是云端模型级路由、非设备/边/云分层。

### 4. LLMRouterBench（ynulihao/LLMRouterBench，151★）
- **是什么**：大规模 LLM 路由基准 + 统一框架，整合 10 个代表性路由 baseline。三模块 Collector / Evaluator / Adaptor。
- **维度/指标**：质量(accuracy)×成本(API $) 2D（正式）；**延迟≈近似第三轴**（token 数 × OpenRouter TTFT/tokens-per-second 估算，论文自认 "indicative rather than definitive"）。指标：AvgAcc、Gain@B、Gap@O、CostSave、ParetoDist。
- **数据规模**：400K+ 实例 / 21 数据集 / 33 模型（20 轻量开源 + 13 旗舰/专有）。
- **如何使用**：clone 后用 Collector 取数、Evaluator 跑分、Adaptor 接自定义路由器。活跃（2026-12-21）。
- **启发/差距**：它是「统一框架 + 大数据」的范本，DeviceRouterBench 可借用其 Adaptor 抽象；但同为**云端模型池、延迟仅为估算**，且 SWE-Bench 仅 single-query Pass@1（无 agent scaffold），不覆盖设备/边缘层。

### 5. CodeRouteBench（sangfor-ai-infra-research/CodeRouteBench，0★）
- **是什么**：质量约束下成本最优路由基准（coding assistant）。
- **维度/指标**：质量(可替代性二值 acceptability)×成本($) 2D；`AIQ` 为归一化前沿下面积。**延迟缺失**（路由成本显式排除 latency）。
- **数据规模**：2000 条脱敏企业编码请求，每请求 1 强参考（Claude Opus 4.8）+ 5 低成本候选；14 个 task 类别 rubric（人审 91.7% 一致、κ=0.807）。
- **如何使用**：clone 后按其 rubric + judge 协议复现 acceptability 判定与 AIQ。
- **启发/差距**：「质量约束 + 人工校准 rubric」是「质量可替代性」的干净定义，DeviceRouterBench 的评分维度可借鉴；但它是单次云端模型选择、无设备层级、无延迟。

### 6. TwinRouterBench（CommonstackAI/TwinRouterBench，37★）
- **是什么**：step 级 agentic LLM 路由基准，静态 track（970 router-visible prefix）+ 动态 track（SWE-bench Verified harness）。
- **维度/指标**：质量（RowPass/RowExact/TrajPass、resolve rate）×成本（token/API $，含 prompt-cache 四桶计价）；**延迟完全缺失**。
- **数据规模**：静态 970 prefix/520 实例；动态 full 500 SWE-bench Verified（本文报告锁定 100）。
- **如何使用**：README 有 smoke-test 命令，静态 JSONL + 评分代码 + 动态 harness。活跃（2026-12-20）。
- **启发/差距**：**step 级路由 + 确定性静态打分 + cache-aware 成本**最接近 DeviceRouterBench 的 step 级设备路由场景，其「执行验证的目标 tier」标注协议可借用；但仍是云端模型 tier、无设备/边缘层、无延迟。

### 7. VidRouteBench（dayuwang401/VidRouteBench，302★）
- **是什么**：预算视频生成路由基准 + OPMU 冷启动算法（**视频生成，非 LLM**）。
- **维度/指标**：多目标质量（9 维，Bradley-Terry 校准）×成本($/clip) 2D，hypervolume；延迟缺失。
- **数据规模**：27,110 clips / 16 arm / 成本跨度 121×。
- **启发/差距**：其「冻结质量目标 + arm（臂=模型×采样配置）」抽象，可迁移到 DeviceRouterBench 的「设备×模型×配置」多臂路由；但领域是视频生成，仅借框架思想。

### 8. RAP / RouteabilityBench（2611.34825）
- **是什么**：路由可行性审计（非路由器）——先判「这个 bench×模型池是否可路由」。
- **维度/指标**：D1–D5 诊断、forced routing regret、gap closure。
- **数据规模**：66 模型 × HELM 分数（GPQA/MMLU-Pro/IFEval/Omni-MATH）。
- **如何使用**：runable claim-verification package（ZIP-runnable，附录 J，明确不发布 embedding/重训代码）。GitHub 检索到同名仓库 `sebastianlu0414/RouteabilityBench`（0★、空、无 license，疑似非官方/占位），官方 URL 仍待核实。
- **启发/差距**：**「先做 routeability 诊断再报路由增益」正是 DeviceRouterBench 应内置的门禁**——避免画出自欺的帕累托前沿；成本只是参数规模代理、无延迟。

### 9. RouterWorld（2610.26511）
- **是什么**：latency-aware 路由基准（Amazon/HKU）。
- **维度/指标**：**质量×延迟 2D（刻意去货币成本，第一性效率轴=硬件实测延迟）**；`latency(q,m)=TTFT+(N−1)×ITL`、L-DCG、Acc@1-L。
- **数据规模**：371k 单轮 + 76k 多轮 agentic（7 个开源模型 2B–235B）。
- **如何使用**：论文称「Code and benchmark data publicly available（RouterWorld-Core/Agentic）」，但正文未给 URL；GitHub 检索未找到官方仓库（同名 `deltanedas/routerworld` 无关），待核实。
- **启发/差距**：**这是与 DeviceRouterBench「端端（质量-延迟）」口径最对齐的基准**——用硬件实测延迟取代货币价；差距是其候选仍为云端开源模型池（无设备/边/云硬件分层）、无货币成本轴（端边云 3D 需自行补成本）。

---

## 四、对 DeviceRouterBench 的差距小结

1. **没有现成「设备/边/云三层 + 质量-成本-延迟」基准**：上述基准要么「质量-成本、缺延迟」（RouterBench / CodeRouteBench / TwinRouterBench / LLMRouterBench 正式口径 / RouterEval），要么「质量-延迟、缺成本」（RouterWorld），要么「非 LLM」（VidRouteBench）。DeviceRouterBench 的差异化缺口 = **同时落地设备级延迟 + 成本 + 质量三层**。
2. **AIQ 是跨基准通用的「成本-质量前沿」指标**（RouterBench / CodeRouteBench 都用），DeviceRouterBench 复用 AIQ + 补上延迟轴即可自成一档。
3. **先 routeability 后增益**：RAP/RouteabilityBench 的教训是「先证明路由可行」，DeviceRouterBench 应内置 D1–D5 式诊断，与帕累托图一起报。
4. **step 级 + cache-aware 成本**：TwinRouterBench 的确定性静态打分与 prompt-cache 四桶计价，是 DeviceRouterBench 端边云 step 级计费的直接参照。

---

## 五、与 baseline-papers 的互补关系

- 本文 = **仓库级事实**（URL / star / 怎么用）；`baseline-papers` notes = **论文口径事实**（质量/成本/延迟逐字定义 + 原始公式/章节）。
- 两者交叉引用：本文每条基准都挂 `notes/<arxiv>.md` 链接；`baseline-papers` 侧把 RouterBench/LLMRouterBench/TwinRouterBench/CodeRouteBench/VidRouteBench/RouteabilityBench/RouterWorld 归入「benchmark / 审计」类。
- RouterEval（2503.10657）为需求方点名项、本轮专项检索确认存在（126★），但未在 `baseline-papers` 125 篇内 —— 若需逐字口径可另行补一篇 note。
- 待补（另行派单）：RouterArena 对应论文/维度；RouterWorld 官方仓库 URL；RouteabilityBench 官方 URL（当前同名仓库疑似非官方）。