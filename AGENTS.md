# AGENTS.md — baseline-repos 调研守则

> 本文件是 agent 在 `baseline-repos/` 工作时必读的守则。这是「最近半年模型路由算法最多 star 的 GitHub 代码仓」基线调研库。

## 1. 仓库结构（分门别类，不散乱）

- `README.md`：总览 + 检索关键词（GitHub Search API 关键词）+ star 来源 + 结论。
- `REPOS.md`：主清单，按类分：`研究型路由库(可作基线)` / `LLM 网关(广义参考)` / `2026 论文代码` / `参考仓库`。

## 2. 红线（务必遵守）

1. **star 精确或标「待核实」**：GitHub API / shields.io 拿到的写实值；拿不到就写「待核实」，**绝不编数**。
2. **分门别类口径**：区分「研究型模型路由算法库」(RouteLLM / LLMRouter) 与「含路由能力的网关」(LiteLLM / freellmapi / new-api / 9router / haystack)——后者不是路由算法基线，是广义参考，不混编。
3. **成本/延迟口径**：每个可作基线的仓库，要在 README 里判明其 cost 定义（货币/算力/能耗）与是否含 latency，正如同 `baseline-papers` 的红线 2/3。
4. **能做端边云(质量-成本-延迟)的，去掉成本轴自动能做端端(质量-延迟)**；只做质量-成本的，两条前沿都不直接适配，需在 device-router-bench 补测延迟。
5. **诚实标注**：仓库「能跑」仅当实际验证；网络失败**指数退避重试 5 次(1/2/4/8/16s)**，仍失败才放弃并标注。

## 3. 提交

- 中文提交信息，格式 `<动作>: <一句话>`；一次改一件事。

## 4. 与 dsh-superagent 的协作纪律（避免 PR 冲突）

- **串行派工**：一次只派一个工单，等它的 PR 合并进 master 后才派下一个。
- 共享汇总文件（`REPOS.md`、`survey.md`、`mapping.md`）由 lead 统一更新；工单只写独立文件，不碰共享文件。
- 工单 PR 的合并由 lead 验收后执行。