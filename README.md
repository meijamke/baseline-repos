# 模型路由算法 · GitHub 仓库基线

> 用 git 单独管理「2026 年 6 月至今（近半年）模型路由算法最多 star 的 GitHub 代码仓」调研结果。分门别类，不散乱。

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
- `AGENTS.md` —— 本仓工作守则
