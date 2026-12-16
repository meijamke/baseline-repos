# 模型路由算法 · 高星 GitHub 仓库基线

> 本目录用 git 单独管理「最近半年模型路由算法最多 star 的 GitHub 代码仓」的调研结果。

## 1. 目的

梳理可作为对比基线的开源模型路由仓库，按 star 排序，并标注其与「端边云 / 端端」场景的相关度。

## 2. 调研口径与限制（重要）

- **GitHub Search API 被限流**（未认证 403 `API rate limit exceeded`），star 数据改由 **shields.io 徽章**（`img.shields.io/github/stars/owner/repo.json`）与 **GitHub 页面**获取；部分仓库因网络/限流暂缺精确 star，已在表中标注「待核实」。
- **`web_search` 不可用**（DeepSeek Search API 402 余额不足）；浏览器插件在本环境对 github.com/arxiv.org 连续出现 `ERR_CONNECTION_RESET` / 超时，故改用 API + 徽章 + 直接页面抓取。
- **时间窗**：重点「最近半年」（2026-06 之后创建/活跃）；经典路由仓库（RouteLLM、LiteLLM 等，早于 2026）作为长期基线一并列出并标注创建年份。

## 3. 结论摘要

- 「模型路由算法」的**高星仓库仍被 2024 年经典**（RouteLLM 5.8k★、LiteLLM 网关）占据；**最近半年的新仓库多是 2026 论文配套代码**，星数普遍很低（个位数到几十）。
- 与**端边云/端端**直接相关的仓库极少且分散：Pro-Router（端云协作）、HybridInfer（三层真机路由）、ConsRoute/edge-router/AgentRouter 等；「端端」方向几乎无独立高星仓库。
- 因此「最多 star」与「最近半年」存在张力：**按 star 排序的基线是经典仓库；按时效的基线是 2026 论文代码**。建议评测时两者都纳入，分「经典基线」与「2026 前沿基线」两组。