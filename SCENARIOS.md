# 适用场景

## 适合

- 同一个题持续多天或很多轮，每轮产生多个代码/算法候选；
- 每个候选可以自动运行固定 evaluator，得到可比较的数值；
- 同一候选能重复评估，从而估计机器或基准噪声；
- 历史中既有继续深化的孩子，也有完全新开的路线族；
- 需要减少重复阅读、重复路线和噪声带复测。

## 新任务冷启动闭环（空账起步）

1. **有自动评测脚本（推荐一步起步）**：运行 `dream-rsi init --task <id> --evaluator-cmd "<cmd>" --evaluator-entrypoint <script> --calibrate-baseline 4`，一次性密封评测脚本、建账并自动完成 4 次基线复测生成 `noise.json`。
2. **纯离线/手工记账起步**：运行 `dream-rsi init --ledger ledger.jsonl --task <id>` 建空账（或在 `append` 首条记录时自动建账）；用 `dream-rsi template --profile minimal --task <id> --round 1 --name <mech>` 生成同时兼容 `admit` 与 `append` 的记录；未修改的模板占位描述语不会触发虚假的 `description_overlap` 复核。
3. **冷启动期 `dream` 守卫**：当单世界历史少于 2 轮或数值记录 `<= 3` 条时，`dream` 自动进入 `cold_start` 模式，保持 `fixed` 基线策略并输出 `cold_start_calibrate` / `cold_start_explore` 宽探针与基线标定计划，避免在极小样本上过拟合出 `p = 1.0` 的伪策略。

## 典型每日闭环

1. 代理（如 `pi`）只读取 `dream-rsi brief` 生成的四区有界纯事实状态包（不注入 `rounds.md` 全文或语义方向处方）。
2. 需要回查具体证据时调用 `dream-rsi show --candidate-id <id>`。
3. 提交候选时填写 `mechanism.signature / intervention_point / core_operator`、`route_family_id`、`parent_id` 和 `artifact_hash`。
4. 真实评估前执行 `dream-rsi admit` 做 schema、血缘、确定性重复与中英文近重复复核（退出码 `0/3/2`）。
5. 评测完成后用 `dream-rsi append` 追加带 usage 向量和 SHA-256 链的 canonical 记录。
6. 运行 `dream-rsi calibrate` 标定冻结基线噪声，并用 `dream-rsi triage` 裁决 `promote / confirm / repair / park / reject`，超上限噪声带候选强制 `park`。
7. 定期运行 `dream-rsi drift` 检查冻结基线是否偏移；出现 `drift_detected` 时新建 `world_id`。
8. 运行 `dream-rsi dream` / `replay` / `backtest` 做 prefix-only 参数化寻优、时序留出、置换负控制与下轮宽度规划。
9. 只有新世界中的真实结果才进入下一轮控制器选择；改变代理上下文形态仍必须在线做 A/B 或 switchback。

## 不适合

- 纯主观评分，没有稳定标量 evaluator；
- 每题只跑一次，没有下一轮；
- 历史很少且都是同一路线的单次试验；
- evaluator、数据分布或目标在轮与轮之间频繁变化且没有 `world_id` 隔离；
- 想用旧 trace 回放来证明“换一种提示词/上下文压缩会更好”——这会改变候选分布，只能在线验证。

## 噪声带协议

- 先用与当前冠军相同的代码反复跑，标定 `noise.json`；
- 按计划查看次数 `max_confirmations + 1` 做 Bonferroni 精确 Student-t 调整；
- 下界高于 `min_gain` 才判 `promote`（确认增益），上界低于 `min_gain` 才判 `reject`（确认无增益）；
- 其余判 `confirm` 并追加有限次数配对评估；
- 达到最大复测次数仍不确定，强制 `park` 停测，而不是“淘汰”或无限消耗探针。
