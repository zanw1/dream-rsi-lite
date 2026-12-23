# Ledger v2 Schema

账本格式为 JSONL，一行一个候选节点。当前 `schema_version` 为 `2`。

```json
{
  "schema_version": 2,
  "candidate_id": "stable-id",
  "task_id": "task-name",
  "world_id": "world-2026-12-23",
  "round": 12,
  "day_index": 177,
  "ordinal": 0,
  "name": "candidate-name",
  "parent_id": null,
  "route_family_id": "family-id",
  "origin": "new",
  "artifact_hash": "sha256:...",
  "mechanism": {
    "signature": "normalized mechanism signature",
    "description": "concrete algorithmic mechanism",
    "intervention_point": "cache fill path",
    "causal_chain": "prefetch reduces demand misses but can pollute cache",
    "core_operator": "bounded next-line prefetch",
    "assumptions": ["sequential access", "cache capacity budget"],
    "target_bottleneck": "memory bandwidth",
    "tags": ["prefetch", "cache"],
    "provenance": "explicit"
  },
  "evaluations": [
    {
      "id": "candidate:eval-0",
      "metric_name": "gain_pct",
      "seed": "seed-a",
      "round": 12,
      "day_index": 177,
      "value": 9.8,
      "baseline_value": 9.1,
      "delta": 0.7,
      "cost_units": 1.0,
      "input_tokens": 1200,
      "cache_read_input_tokens": 200,
      "output_tokens": 800,
      "reasoning_output_tokens": 100,
      "eval_calls_attempted": 3,
      "eval_calls_billed": 3,
      "failed_calls": 0,
      "wall_seconds": 12.4,
      "gpu_seconds": 0.5
    }
  ],
  "submitted": false,
  "rejected": false,
  "fail_class": "adopted_candidate",
  "source": "evidence/report.md",
  "seq": 1,
  "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000",
  "record_hash": "<64 hexadecimal SHA-256 characters>",
  "actor": "pi",
  "recorded_at": "2026-12-23T09:00:00Z",
  "migration_notes": []
}
```

## 字段语义

| 字段 | 说明 |
|---|---|
| `world_id` | 同一 evaluator、同一目标版本下的世界。跨世界不能直接比较绝对分数。 |
| `round` | 该候选在所属世界中出现的轮次。缺失轮不会被自动补 0。 |
| `day_index` | 可选的连续自然日编号；允许没有尝试的日期被记录。 |
| `ordinal` | 同轮创建/报告顺序，用于确定性平局处理。 |
| `parent_id` | 父候选 ID；新路线为 `null`。 |
| `route_family_id` | 机制族；用于聚合结果和限制重复，不等同于候选名。 |
| `origin` | `new / refine / repair / combination / unknown`。 |
| `mechanism.signature` | 规范化后的机制身份；不要只填参数值或改名结果。 |
| `mechanism.intervention_point / causal_chain / core_operator / assumptions` | 结构化机制轴；用于区分同目标但不同干预机制的 sibling route。 |
| `mechanism.provenance` | `explicit / legacy_name / unknown`。旧版导入只会标为 `legacy_name`。 |
| `artifact_hash` | 代码、补丁、配置或 manifest 的完整内容摘要；同世界精确相同可用于自动拒绝。 |
| `evaluations[]` | 同一候选的重复评估。每个样本都有独立 `id` 和 `cost_units`。 |
| `evaluations[].round` | 该次评估发生的轮次；可晚于候选创建轮，用于表达噪声确认的后续轮次。 |
| `input_tokens / cache_read_input_tokens / output_tokens` | 原始 token 向量；`cache_read` 不得大于输入总量。 |
| `reasoning_output_tokens` | 输出中的 reasoning 子类，只审计，不重复计费。 |
| `eval_calls_attempted / eval_calls_billed / failed_calls` | 评测调用、计费调用和失败重试。 |
| `gpu_seconds / wall_seconds` | GPU 分配时间和端到端墙钟；是否同时进入标量成本由 `CostConfig` 明示。 |
| `delta` | 配对改进量。缺失必须用 `null`；不得写成 0。 |
| `submitted` | 该候选是否真实进入过提交/发布，不是模型主观判断。 |
| `rejected` | 是否已经退出当前探索候选集。 |
| `fail_class` | 失败类型：`fixable`、`hard_unrecoverable`、`weak_underexplored`、`repeated_hopeless`、`adopted_candidate` 等。 |
| `seq / prev_hash / record_hash` | 可选 SHA-256 记录链；`import` 和 `append` 会写入，`validate` 校验。 |
| `actor / recorded_at` | 谁在何时追加这份证据；旧数据保持 `null`，不补造。 |

## 评估优先级

1. 有显式 `delta` 时直接使用；
2. 否则如果同一评估内同时有 `value` 与 `baseline_value`，使用二者差值；
3. 否则视为缺失，不做推断。

## 最小可 `append` 记录与 `null` 容错

`dream-rsi template --profile minimal` 可生成最小可用记录。所有带默认值的非 `Option` 字段在显式传入 `null` 时等价于默认值（不会触发 `invalid type: null`）：

- `schema_version` → `2`、`ordinal` → `0`、`origin` → `"unknown"`、`submitted` / `rejected` → `false`、`fail_class` → `"unknown"`；
- `evaluations[].metric_name` → `"gain_pct"`、`evaluations[].cost_units` → `1.0`；
- `mechanism.tags` / `mechanism.assumptions` / `migration_notes` → `[]`、`mechanism.provenance` → `"unknown"`。

推荐 `fail_class` 枚举：`adopted_candidate`、`weak_underexplored`、`fixable`、`hard_unrecoverable`、`repeated_hopeless`、`unknown`。

## 不变量

- `candidate_id` 在账本中必须唯一；
- `parent_id` 必须指向同一 `(task_id, world_id)` 内的候选；
- 子候选的 `round` 必须严格晚于父候选；
- 每个候选至少有一条 evaluation；
- 所有数值有限，`cost_units >= 0`；
- `schema_version` 必须精确等于 `2`，未知新版本拒绝静默降级；
- `seq`、`prev_hash`、`record_hash` 必须同时存在或同时为空；存在时必须连续且可重算；
- `artifact_hash` 和机制签名的相似度只用于召回；模糊相似不得单独自动拒绝。

