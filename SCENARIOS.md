# 适用场景

## 适合

- 同一个题持续多天或很多轮，每轮产生多个代码/算法候选；
- 每个候选可以自动运行固定 evaluator，得到可比较的数值；
- 同一候选能重复评估，从而估计机器或基准噪声；
- 历史中既有继续深化的孩子，也有完全新开的路线族；
- 需要减少重复阅读、重复路线和噪声带复测。

## 典型流程

1. pi 读取 `dream-rsi brief` 生成的短状态包。
2. pi 需要细节时用 `dream-rsi show --candidate-id`，不重读整份历史。
3. pi 提交候选时填写 `mechanism.signature / intervention_point / core_operator`、`route_family_id`、`parent_id` 和 `artifact_hash`。
4. 运行前用 `dream-rsi admit` 做 schema、血缘、确定性重复和 fuzzy review 硬门。
5. 新候选先做低成本评估；落进噪声带的候选追加配对评估。
6. 用 `dream-rsi calibrate` 估计当前机器的噪声，并用 `append` 追加完成评估的记录。
7. 用 `dream-rsi replay --noise-model --cost-config` 离线比较控制器；用 `backtest` 做时序 holdout 和置换负控制。
8. 用 `dream-rsi drift` 检查冻结 champion 是否发生测量漂移；偏移时新开 `world_id`。
9. 只有新世界中的真实结果才进入下一轮控制器选择；改变 pi 上下文形态仍必须在线 A/B。

## 不适合

- 纯主观评分，没有稳定标量 evaluator；
- 每题只跑一次，没有下一轮；
- 历史很少且都是同一路线的单次试验；
- evaluator、数据分布或目标在轮与轮之间频繁变化且没有 `world_id` 隔离；
- 想用旧 trace 回放来证明“换一种提示词/上下文压缩会更好”——这会改变候选分布，只能在线验证。

## 噪声带协议

- 先用与当前冠军相同的代码反复跑，标定 `noise.json`；
- 候选均值减去 95% 置信区间半宽后仍高于最小改进阈值，才算确认增益；
- 候选均值加上 95% 置信区间半宽后仍低于阈值，才算确认无增益；
- 其余标为 `inconclusive`，可追加有限次数确认；
- 达到最大复测次数仍不确定，应标记为 parked，而不是“淘汰”或“无望”。

