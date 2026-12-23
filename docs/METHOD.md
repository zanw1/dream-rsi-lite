# Replay Method

## 为什么要改成候选级账本

旧版把每行报告当成可截断的 probe：

- `unknown` 增益在看板中是缺失，在策略里却变成 `0`；
- 只检查整轮 skip，收窄导致的部分截断不会计漏检；
- 父子关系全为 `unknown`，无法表达 refinement、repair 和不同世界；
- 没有重复评估，3% 阈值只能当主观规则，不能当噪声带。

当前账本将这些语义显式化。legacy 导入会保留缺口，不会“修好”不存在的事实。

## 合法动作与信息边界

每个候选在账本中是节点。重放一个世界时：

- 新候选（`New`）只能在所属 `round` 被揭示；
- 有父节点的候选只有在父节点已揭示后才合法；
- 已揭示但仍有额外 evaluations 的候选，在其 `evaluations[].round` 到达后可以被 `Confirm`；
- 当前轮未揭示候选的 `delta`、`submitted`、`rejected`、`fail_class` 对控制器不可见；
- 控制器只能看到：
  - 已揭示节点的数值证据（不再读取事后审计标签 `submitted` 作为家族锚点）；
  - 当前合法动作的结构元数据：`name`、`route_family_id`、`origin`、机制签名；
  - 历史平台状态和已花费成本。

`fixed` 与 `cap-2` 不执行 confirmation。`adaptive-cautious` 和启用确认的参数化策略会把噪声带中的高不确定候选放到确认动作队列。
每个候选默认最多追加 2 次 confirmation（可通过 `replay/dream --max-confirmations` 调整）；达到上限后仍不确定就保持 `inconclusive`，并在 `triage` 中转为 `park`，不再无限复测。

## 证据分类与精确 Student-t 序贯区间

给定一个候选已经揭示的 delta 样本：

1. 没有数值样本：`unknown`；
2. 只有一个样本且没有噪声模型：`point`，不能确认 gain 或 no-gain；
3. 否则计算双侧 Bonferroni 调整显著性水平 `alpha = 0.05 / planned_looks`（`planned_looks = max_confirmations + 1`）：
   - 噪声模型取保守项 `cal_sigma = max(stdev, robust_sigma)` 与自由度 `cal_df = max(n - 1, 1)`；
   - 若样本标准差 `sample_stdev >= cal_sigma`（或无噪声模型），使用 `(sample_stdev, t_{n-1, alpha})`；否则使用 `(cal_sigma, t_{cal_df, alpha})`；
   - `t_{df, alpha}` 在 `df=1, 2` 时取精确闭式解析解，在 `df>=3` 时通过正则化不完全 Beta 函数（Lanczos `ln_gamma` + Lentz 连续分数）与二分求根得到，`df>=1000` 时收敛至正态分位数；
   - 下界高于 `min_gain`：`gain`；
   - 上界低于 `min_gain`：`no_gain`；
   - 其余：`inconclusive`。

相比早期把 `t_{n-1, 0.05}` 与 `z` 线性相加的近似，精确 Student-t 在极小自由度下更严谨（例如 `df=1, looks=3` 时从 `13.14` 修正为 `38.188`），降低过早确认的假阳性风险。

这里的重复测量只回答“同一 world/任务下的 seed 或机器噪声”。同一候选在同一天的多个 seed 不是多个独立历史世界，不能据此声称跨日泛化。`noise.json` 记录标定来源 `task_id / world_id / candidate_id`，跨任务或跨 evaluator 复用前应确认口径一致。

## 跑后裁决状态机（`triage`）

`triage` 将候选映射为确定性动作，按以下优先级判定：

1. `submitted == true` → `already_submitted`；
2. `fail_class == "fixable"` 且未确认增益、**且当前均值低于 `min_gain`（或无数值）**、且同家族已有正锚点或尚无数值样本 → `repair`（最多保留 1 个修复位，并显式输出触发字段、均值与锚点 ID）；高增益 `fixable` 候选不进入 `repair`；
3. 证据状态 `gain` → `promote`；
4. 证据状态 `no_gain` → `reject`；
5. 证据状态 `inconclusive`：若 `samples < planned_looks` → `confirm`，否则 → `park`（强制停测）；
6. 证据状态 `point` → `needs_calibration`；
7. 证据状态 `unknown` → `unknown`。

## 准入硬门、中文分词与记录链

- `admit` 是运行前 gate：要求显式 `mechanism.signature`，校验父节点、同一 world、父轮次早于子轮次、ID 唯一和完整 `artifact_hash`。
- 自动拒绝只依据确定性身份：同 world 相同 artifact hash；或 `new/unknown/combination` 与既有显式机制签名完全相同。
- 既有 `legacy_name` 非显式签名（或非占位名规范化 `name`）精确碰撞默认返回 `review`（退出码 `3`），在 `--strict-near` 下返回 `reject`（退出码 `2`），防止旧账 `explicit=0` 时硬门形同虚设。
- 词法分词 `tokens()` 保留完整小写词、按驼峰/数字边界拆分子词，并对连续 CJK 字符生成相邻 2-gram（单字保留原字符）。
- 相似度采用多通道最大值：`mechanism_jaccard`、`description_overlap`（描述/算子 Dice，需 ≥3 个共有词）、`identifier_rename`（驼峰子词混合分与 ≥5 字符非占位前缀/子串包含）；默认 `near_threshold = 0.65`。无论 `allow / review / reject`，决策均返回 `top_matches`（最多 3 条）；`artifact_hash_missing` 归入 `info`（可用 `--quiet` 抑制）。
- `dedup` 将仅由非显式占位名（如 `candN`、`benchN`、`grade-local`、`NO-GO`）组成的重复组标记为 `generic_placeholder = true` 并单独列示。
- `repair/refine` 可以用相同机制签名，但必须有父节点；新签名或代码改动仍是推荐做法。
- `import` 与 `append` 写入 `seq / prev_hash / record_hash`。hash 是该记录在 `record_hash=null` 时的确定性 JSON SHA-256，并包含上一条 hash。

## 四区有界状态包（`brief`）

依据官方 Dream-RSI §5.1 / Fig. 5 消融结论（将历史总结成强语义方向指导会压制多线程多样性），`brief` 不生成处方性“未来方向推荐”，仅渲染四个确定性事实分区，并受 `--max-bytes` 硬上限保护：

1. 概览指标（worlds、candidates、missing deltas、duplicate rate、parked、retired 总数与隐藏数、best observed 及 `[rejected]` 标记）；
2. `Noise-Band Confirmation & Repair Queue`（来自 `triage` 的 `confirm` / `repair` 项，上限 5 条）；
3. `Active & Recoverable Families`（使用 `noise` 模型与序贯检验分类，含核心算子摘要）；
4. `Retired / Saturated Mechanism Index`（受 `--max-retired` 控制表格行数，并在表格下方附 `--max-retired-signatures` 上限的紧凑全量封口签名列表，避免长列表被隐藏后重复踩坑）；
5. `best_observed` 标明样本数、证据状态、`[rejected]` 标记以及相对最新轮次的滞后轮数。

## 参数化离线寻优与下轮规划（`dream`）

`dream` 在 12 组结构化参数策略网格（覆盖 `plateau_narrow_after ∈ {2, 3}`、`plateau_rest_after ∈ {None, Some(4/5)}`、`narrow_cap ∈ {2, 3}`、`dedup_family_cooldown ∈ {false, true}` 及可选确认复测）上执行 prefix-only 回放：

- 每个 task 按 `day_index → round → world_id` 排序切分 worlds；
- 若存在测试 world（`chronological_holdout`），仅在训练集上按提交守门和得分选优，再于测试集无偏汇报 `test_score` 与 `vs_fixed`；
- 若每 task 仅 1 个 world，降级为 `in_sample_only` 并显式警告；
- 对入选策略运行 world 内标签置换负控制（`p = (1 + #{null >= real}) / (valid + 1)`），未达 `alpha=0.05` 时强制告警；
- `plan_next_round_for_task` 输出 prefix-safe 下轮建议（`exploit / narrow / rest / widen`、新探针上限、确认数、修复位、beta 构成与近期重复率）；仅当 `chronological_holdout` 且 `p <= 0.05` 时标为 `validated`，否则标为 `advisory_only`（`[ADVISORY / 仅供参考]`）并在与 `--protocol-widen-min` 冲突时输出 `protocol_diff`。
- 当缺少配对复测时，可通过 `calibrate --fallback-repeated-probes` 或 `--fallback-task-band --task <id>` 生成低置信代理噪声模型，所有下游输出均携带 `low_confidence_proxy` 告警。

## 成本口径

未提供 `--cost-config` 时，回放直接使用每个 evaluation 的 `cost_units`。提供价格表时，若 evaluation 存在 usage 向量，则计算：

```text
uncached = max(input_tokens - cache_read_input_tokens, 0)
cost = [
  uncached * input_weight
  + cache_read * cache_weight
  + output_tokens * output_weight
  + billed_eval_calls * eval_call_weight
  + wall_seconds * wall_weight
  + gpu_seconds * gpu_weight
] / unit_scale
```

没有任何 usage 字段时回退到 `cost_units × fallback_cost_unit_weight`。`require_complete_usage=true` 会拒绝缺失正权重字段的旧账。

## 平台、评分与漏检

- 缺失或不确定结果不会增加平台计数；确认 `gain` 清零平台；确认 `no_gain` 才增加平台；
- `world_score = AUC - lambda * parallel_penalty`，其中 `AUC` 为跨 beta 质量-成本非支配前沿相对于 `(ref_budget, 0)` 的归一化 hypervolume，`parallel_penalty` 为 `effective_waves / probes` 均值；
- 没有正 `run_best` 或没有正参考成本的世界不参与平均；
- `missed_submitted` 按候选级检查，任何部分截断均计漏检；无 `submitted` 标签时 `guard` 显示 `n/a`。

## 为什么不在旧 trace 上直接比较新上下文策略

更换提示词、上下文压缩方式或工具，会改变 `pi` 生成哪些候选。旧账中没有这些候选的结果，因此回放不能给出无偏答案。回放只适合比较已存在候选上的选择、确认、停止、宽度与冷却规则；上下文形态本身必须在线做随机 A/B。
