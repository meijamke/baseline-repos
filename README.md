# 模型路由算法 · GitHub 仓库基线

> 用 git 单独管理「2026 年 6 月至今（近半年）模型路由算法最多 star 的 GitHub 代码仓」调研结果。分门别类，不散乱。

> ⚠️ **2026-12-22 用户决定：不保留 P0/P1，本仓不保留已实现的路由算法。** `implementations/` 已清空，`SELECTION.md` 选型表仅作历史记录（已撤销、不保留）。

## 检索口径（关键词 + 方法）

- **本轮已用关键词**（GitHub Search API，sort=stars）：`llm router`、`model routing`、`llm cascade`、`llm routing model router cascade`。
- **建议补检索关键词**（本轮未系统覆盖，见 issue #3 审视）：`semantic router` / `semantic routing`、`edge routing` / `edge-cloud routing` / `device-cloud routing`、`on-device LLM` / `on-device routing`、`cascade` / `model cascade` / `cascade routing`、`mixture-of-agents` / `MoA`、`router benchmark` / `route benchmark`、`model router`。
- **star 来源**：GitHub Search API（`sort=stars`）+ shields.io 徽章（`img.shields.io/github/stars/<owner>/<repo>.json`）。均已核实，见下表。
- **时间口径**：2026 年 6 月至今（近半年）；更早的经典仓库（2024/2025）单列并标年份。
- **网络失败**：指数退避重试 5 次，仍失败才标「待核实」，不编数。

## 分类结论（先说结论）

「模型路由算法」的**高星仓库 = 研究型路由库（RouteLLM / LLMRouter / vLLM semantic-router）**，star 在 3k~7k；**动辄几万 star 的是 LLM 网关**（LiteLLM/freellmapi/new-api 等，路由只是其中一个能力，非研究型路由算法）。二者要分开，否则会误把「网关」当「路由算法基线」。

## 目录

- `README.md` —— 本文件（检索口径 + 结论）
- `REPOS.md` —— 分门别类主清单（研究型路由库 / 网关 / 论文代码 / 参考仓库）
- `survey.md` —— 高 star 总榜 + 核心路由器精读（含 Star/语言/License/创建/活跃）
- `mapping.md` —— 与你三仓（agent-router / xrouter-bandit / DeviceRouterBench）对照 + 吸收建议
- `SELECTION.md` —— 选型结果（历史记录，2026-12-22 已撤销 P0/P1，见下）
- `SELECTION_RATIONALE.md` —— 入选理由（历史记录）
- `AGENTS.md` —— 本仓工作守则

## 撤销（2026-12-22 用户决定）

> **2026-12-22 用户决定：不保留 P0/P1，本仓不保留已实现的路由算法。**

- `implementations/` 下已实现的 6 个路由算法目录（`routellm`、`llmrouter`、`semantic-router`、`switchyard`、`vllm-semantic-router`、`weave-router`）及其测试 / `pyproject.toml` / README 等已**全部删除**。
- `SELECTION.md` 的 P0/P1 入选表与 `SELECTION_RATIONALE.md` 的入选理由**仅作历史记录保留**，均标注「已撤销、不保留」。
- 调研内容本身（`REPOS.md` / `survey.md` / `mapping.md` 等）**保留不动**。
