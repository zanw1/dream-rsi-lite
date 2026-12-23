# dream-rsi-lite

把历史探索尝试当模拟器，离线回放比较探索策略，选出省探针又不漏达标候选的策略再上线。

## 是什么

Dream-RSI 方法的轻量自研实现：借方法、未复制上游代码（纯 Python 标准库，三个文件）。
方法出处：Dream-RSI: Recursive Self-Improvement through Evolving Worlds
（Google / Google DeepMind，ICLR 2027），论文 arXiv:2609.14858，
官方代码 github.com/google-research/dream-rsi（Apache-2.0），官网 dream-rsi.com。

核心想法：已完成的历史尝试（每条带真实分数/成本）本身就是精确模拟器。
换一种探索策略（探针宽度、剪枝、停止、加宽时机）不用真跑，
在历史账上以不同顺序/上限重放就能打分，零执行成本。
论文关键消融：把历史抽象成语义摘要注入 prompt 有害——结构化账优于语义引导。

本实现来自 make.fun 赏金赛事 120 轮真实优化探索：
每场每轮固定探针的旧策略在平台期反复测噪声带，
回放验证后改为自适应策略并已上线任务书。

## 回放验证结果（671 条尝试账，39 个真实提交事件漏检判定）

打分仿 Dream-RSI Eq.1 精神：score = 质量-成本前沿 AUC − 0.05×串行惩罚；
策略跳过某轮且该轮有真实提交 = 漏检，漏检 > 0 直接否决。

| 策略 | score | 探针 | 省探针 | 漏检 |
|---|---|---|---|---|
| 现行固定（≥3 探针不剪枝） | 0.3408 | 671 | — | 0 |
| 低 beta 早停强剪枝 | 0.2095 | 51 | 92.4% | 6，否决 |
| 高 beta 全探永不停 | 0.3408 | 671 | 0% | 0 |
| **自适应（平台 2 轮收窄 cap2，4 轮停 1 轮再加宽）** | **0.3985** | **610** | **9.1%** | **0** |
| 自适应2（平台隔轮探） | 0.3906 | 342 | 49.0% | 3，否决 |

结论：早停省得多但漏掉长平台后才出的达标提交（Grid 第 109/112/113 轮、
Group-By 第 115 轮等）；对的动作是平台期收窄 + 周期性加宽强制新机制，不是砍线。
与论文学到的自适应策略行为一致（上升期收缩、平台期加宽）。

policy.py 另搬入官方 plan_grid / 策略改写 prompt 中值得借的件（自研重写）：
下轮规划 plan_next_round、批次动态组合 compose_batch（利用+探索+≤1 修复位）、
失败四分类与锚点保护、prefix-only 防偷看、beta 跨轮小步调整、逐轮决策轨迹。
回放验证不降分、不漏检（score 0.3985 不变）。

## 数据说明

（本仓库只发布代码，不含尝试账数据；下述数据为验证所用账目说明。）

`data/attempts.jsonl`：671 条结构化尝试账，13 场比赛、第 19–120 轮。
每行字段：

- `field` 场名；`round` 轮次；`probe` 探针/路线名；`parent` 父版本（多为 unknown）
- `gain_pct` 实测增益 %（262/671 条可提取，其余 `unknown`，不编造）
- `rejected` 是否淘汰；`submitted` 是否提交
- `fail_class` 失败四分类：hard_unrecoverable / fixable / weak_underexplored /
  repeated_hopeless（另有 adopted_candidate）
- `source` 来源报告路径

`data/fields/`：三场在打场次的分场账（subset-sum 148 条、grid-path 122 条、
jsonl-groupby 88 条），供单场回放/喂探索 agent 用。
`data/decision_traces.jsonl`：212 行逐轮决策轨迹（cap/mode/reason）。

局限：gain 覆盖率 39%；探针顺序为报告书写序；真实提交多为组合版不在探针账内，
漏检用台账「场×轮」提交事件做轮级判定；单轨迹回放有过拟合历史风险，
上线后新数据持续入账再回放（世界池增长）。

## 怎么跑

```bash
cp data/attempts.jsonl .   # replay.py 从同目录读账
python3 replay.py          # 输出六种策略对比表（已实测可跑）
```

注意：replay.py 的漏检判定读取本地台账
`~/workspace/goals/make-fun/hidden_files/paid-pilot-ledger.md` 提取 39 个提交事件；
在没有该台账的机器上需改该路径或自备提交事件清单。
extract.py 从各场 variants/round*/REPORT.md 提取尝试账（依赖原项目目录结构）。
policy.py 提供 plan_next_round / compose_batch / adjust_beta 供探索循环调用。

适用场景见 SCENARIOS.md。许可证见 LICENSE（MIT，方法出处见上）。
