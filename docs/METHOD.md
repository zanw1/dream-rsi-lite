# Replay Method

## 为什么要改成候选级账本

旧版把每行报告当成可截断的 probe：

- `unknown` 增益在看板中是缺失，在策略里却变成 `0`；
- 只检查整轮 skip，收窄导致的部分截断不会计漏检；
- 父子关系全为 `unknown`，无法表达 refinement、repair 和不同世界；
- 没有重复评估，3% 阈值只能当主观规则，不能当噪声带。

Rust v2 把这些语义显式化。legacy 导入会保留缺口，不会“修好”不存在的事实。

## 合法动作与信息边界

每个候选在账本中是节点。重放一个世界时：

- 新候选（`New`）只能在所属 `round` 被揭示；
- 有父节点的候选只有在父节点已揭示后才合法；
- 已揭示但仍有额外 evaluations 的候选，在其 `evaluations[].round` 到达后可以被 `Confirm`；
- 当前轮未揭示候选的 `delta`、`submitted`、`rejected`、`fail_class` 对控制器不可见；
- 控制器只能看到：
  - 已揭示节点的结果；
  - 当前合法动作的结构元数据：`name`、`route_family_id`、`origin`、机制签名；
  - 历史平台状态和已花费成本。

`fixed` 与 `cap-2` 不执行 confirmation。`adaptive-cautious` 会把噪声带中的高不确定候选放到确认动作队列。
每个候选默认最多追加 2 次 confirmation（可通过 `replay --max-confirmations` 调整）；达到上限后仍不确定就保持 `inconclusive`，不再无限复测。

## 证据分类

给定一个候选已经揭示的 delta 样本：

1. 没有数值样本：`unknown`；
2. 只有一个样本且没有噪声模型：`point`，不能确认 gain 或 no-gain；
3. 否则在样本标准差与校准噪声标准差之间取更保守者，计算 95% 区间（样本标准差使用小样本 Student-t 临界值，已知校准噪声使用正态近似）：
   - 下界高于 `min_gain`：`gain`；
   - 上界低于 `min_gain`：`no_gain`；
   - 其余：`inconclusive`。

回放中的 confirmation 会按计划查看次数 `max_confirmations + 1` 做 Bonferroni 临界值调整，避免每加一个样本就看一次却仍把区间称为固定样本 95%。这比严格 confidence sequence 更简单保守，计划查看次数必须在实验前固定。

这里的重复测量只回答“同一 world/任务下的 seed 或机器噪声”。同一候选在同一天的多个 seed 不是多个独立历史世界，不能据此声称跨日泛化。

`noise.json` 会记录标定来源的 `task_id / world_id / candidate_id`。跨任务或跨 evaluator 复用前应确认这些来源仍属于同一测量口径。

`adaptive-point` 仅作为旧数据诊断：它使用点均值，但缺失轮仍保持中性。`adaptive-cautious` 只有在确认 gain/no-gain 时才改变平台计数。

## 准入硬门、机制与记录链

- `admit` 是运行前 gate：要求显式 `mechanism.signature`，校验父节点、同一 world、父轮次早于子轮次、ID 唯一和完整 `artifact_hash`。
- 自动拒绝只依据确定性身份：同 world 相同 artifact hash；或 `new/unknown/combination` 与既有显式机制签名完全相同。
- `repair/refine` 可以用相同机制签名，但必须有父节点；新签名或代码改动仍是推荐做法。
- token Jaccard / 字段级 token 重叠只产生 `review`，不自动拒绝；`--strict-near` 必须经过本地 hard-negative 回归并有明确误杀预算后才能启用。
- `import` 与 `append` 写入 `seq / prev_hash / record_hash`。hash 是该记录在 `record_hash=null` 时的确定性 JSON SHA-256，并包含上一条 hash。
- hash chain 只发现意外损坏和局部改写；若攻击者能重写整条链，还需要外部签名或检查点。

## 成本口径

未提供 `--cost-config` 时，回放直接使用每个 evaluation 的 `cost_units`。

提供价格表时，若 evaluation 存在 usage 向量，则计算：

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

没有任何 usage 字段时回退到 `cost_units × fallback_cost_unit_weight`。`require_complete_usage=true` 会让 CLI 拒绝任何缺失正权重字段的旧账。`wall_seconds` 与 GPU/token 时间可能重叠，如不是明确的机会成本，应只作为延迟护栏或给 0 权重。

## 平台与停止

- 缺失或不确定结果不会增加平台计数；
- 确认 gain 会清零平台；
- 确认 no-gain 才增加平台；
- 平台后的收窄和 rest 受 `beta` 控制；
- `early-stop` 是负控制，用来展示强早停会漏掉哪些已提交/高增益候选。

## 评分

对每个 `(task_id, world_id)`：

- 世界最好结果 `run_best = max(delta)`，只用于事后评分归一化，不进入策略状态；
- 参考成本 `ref_budget = sum(每个候选首条 evaluation 的 effective_cost)`；
- 对每个 beta 运行一次控制器，得到最终 `(cost, attainment)`；
- 由跨 beta 点构造非支配前沿，计算相对 `(ref_budget, attainment=0)` 的归一化 hypervolume；
- 并行惩罚为 `effective_waves / probes` 的均值；
- `world_score = AUC - lambda * parallel_penalty`。

没有正 `run_best` 或没有正参考成本的世界不参与平均，避免把无信号世界人为算成负分。
报告表格中的 `probes / cost / missed_*` 取 `default_beta`（默认 0.5）那一次运行；`score` 聚合整个 beta 网格。

## 漏检

`submitted` 或 `delta >= min_gain` 是事后审计标签，不提供给控制器。

漏检分两类：

- `missed_submitted`：已提交候选完全没被揭示；
- `missed_high_gain`：账本中具有高增益记录的候选在回放中完全没被揭示。

任何部分截断都算，不再要求整轮跳过。没有 `submitted` 标签时，工具会警告“零漏检”不可评估。

报告中的 `eligible_by_submission` / `guard` 只有在该世界集至少有一个 `submitted` 标签时才有值；缺标签时为 `null / n/a`，避免空真。

## 时序 holdout、置换与漂移

`backtest` 对每个 task 按最早 `day_index → round → world_id` 排序 world，前面的 world 用来选择控制器，后续 world 只用于测试。控制器必须在 train 上通过提交 guard 才能被选中；只有一个 world 的 task 没有 holdout，工具会显式忽略它而不是随机切行。

置换负控制在每个 `(task, world)` 内打乱 evaluation 的 `delta` 和候选的 `submitted` 标签，保留缺失数、评估数、成本、轮次和机制结构，再重算每个策略相对 `fixed` 的优势。输出：

- 真实优势；
- 置换零分布均值与 95 分位；
- `(1 + #{null >= real}) / (permutations + 1)` 单侧 p 值；
- 对所有非 fixed 策略做 Holm 校正的 `p_value_holm`。

这只检验“机制结构是否真的预测结果”，不提供在线策略的因果效应；p 值也不替代样本量和效应区间。

`drift` 按显式 `artifact_hash`（否则显式 mechanism signature）收集重复 delta，并比较时间排序后的前后两半。需要至少 4 个数值样本和 2 个时间位置；差值超过样本 Welch 标准误阈值及校准噪声带时输出 `drift_detected` 并建议新 world。冻结 champion 重跑发生偏移时，应先隔离、换新 seed 复测，再决定是否新建 `world_id/world_version`。

## 为什么不在旧 trace 上直接比较新上下文策略

更换提示词、上下文压缩方式或工具，会改变 pi 生成哪些候选。旧账中没有这些候选的结果，因此回放不能给出无偏答案。回放只适合比较：

- 从已有合法动作中选择哪些；
- 什么时候确认、什么时候停止；
- 宽度、深度和并行波次；
- 哪些相同口径的历史世界保留在训练池中。

上下文形态本身必须在真实线上做随机 A/B。

