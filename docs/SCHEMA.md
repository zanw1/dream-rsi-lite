# Ledger v2 Schema (v0.3.0)

账本格式为 JSONL，一行一个候选节点。当前 `schema_version` 仍为 `2`。

> [!IMPORTANT]
> **哈希链 100% 向后兼容**：v0.3.0 在 `LedgerRecord` 与 `EvaluationRecord` 上新增的全部字段均采用 `#[serde(default, skip_serializing_if = ...)]`；当未填充新字段时序列化输出与 v0.2.x **逐字节一致**，既有 SHA-256 记录链无需重签即可通过 `dream-rsi validate`。

---

## 完整示例（含 v0.3.0 可选字段）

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
    "intervention_point": "src/cache.rs::fill_line",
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
      "seed": "s0",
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
      "eval_calls_attempted": 1,
      "eval_calls_billed": 1,
      "failed_calls": 0,
      "wall_seconds": 12.4,
      "gpu_seconds": 0.5,
      "fidelity_rung": 0,
      "fidelity_fraction": 1.0,
      "case_deltas": [0.6, 0.8, 0.7, 0.7],
      "regime_deltas": { "dense": 1.1, "sparse": 0.3 },
      "pairing": "abba_interleaved",
      "peak_memory_mb": 128.5
    }
  ],
  "submitted": false,
  "rejected": false,
  "fail_class": "adopted_candidate",
  "source": "dream-rsi-eval",
  "seq": 1,
  "prev_hash": "0000000000000000000000000000000000000000000000000000000000000000",
  "record_hash": "<64 hexadecimal SHA-256 characters>",
  "actor": "standalone",
  "recorded_at": "2026-12-23T09:00:00Z",
  "migration_notes": [],
  "inspiration_ids": ["cand-other-niche"],
  "diff_lines": 18,
  "diff_sketch": {
    "base_artifact_hash": "abc123...",
    "patch_sha256": "<64 hex chars>",
    "added_tokens_count": 64,
    "hunks": [{ "file": "src/cache.rs", "base_start": 40, "base_len": 4, "add_len": 12 }],
    "winnow_skel": [1048576123456],
    "winnow_lit": [9876543210123],
    "global_defs": ["prefetch_line"],
    "global_uses": ["cache_lines"]
  },
  "failure_genealogy": {
    "kind": "regime_regression",
    "failing_case_id": "sparse-4k",
    "worst_delta": -4.2,
    "summary": "prefetch pollutes sparse random-access traces"
  },
  "selection_propensity": 0.25,
  "niche_id": "niche-01-src_cache_rs"
}
```

---

## 核心字段语义

| 字段 | 说明 |
|---|---|
| `world_id` | 同一 evaluator、同一目标版本下的世界。跨世界不能直接比较绝对分数。 |
| `round` | 该候选在所属世界中出现的轮次。缺失轮不会被自动补 0。 |
| `day_index` | 可选连续自然日编号；允许没有尝试的日期被记录。 |
| `ordinal` | 同轮创建/报告顺序，用于确定性平局处理。 |
| `parent_id` | 父候选 ID；新路线为 `null`。 |
| `route_family_id` | 机制族；用于聚合结果和限制重复，不等同于候选名。 |
| `origin` | `new / refine / repair / combination / unknown`。 |
| `mechanism.*` | 结构化机制描述（`signature`、`description`、`intervention_point`、`causal_chain`、`core_operator`、`assumptions`、`target_bottleneck`、`tags`、`provenance`）。 |
| `artifact_hash` | 代码、补丁、配置或 manifest 的内容摘要（通常为 `sha256:<patch_sha256>`）；同世界精确相同自动拒绝。 |
| `evaluations[]` | 同一候选的重复评估序列。每个样本都有独立 `id` 和 `cost_units`。 |
| `submitted` / `rejected` | 是否真实进入提交/是否退出当前探索候选集。 |
| `fail_class` | 失败分类：`adopted_candidate`、`weak_underexplored`、`fixable`、`hard_unrecoverable`、`repeated_hopeless`、`no_gain`、`tampered_protected_path`、`unknown`。 |
| `seq / prev_hash / record_hash` | 可选 SHA-256 记录链；`import`、`append`、`eval` 写入，`validate` 校验。 |
| `actor / recorded_at` | 追加记录的执行者与 UTC ISO-8601 时间戳。 |

---

## v0.3.0 新增可选字段（均省略默认值以保持哈希链兼容）

### `LedgerRecord` 新增字段

| 字段 | 类型 | 序列化省略条件 | 说明 |
|---|---|---|---|
| `inspiration_ids` | `Vec<String>` | 空数组省略 | 交叉或跨生态位启发来源候选 ID 列表 |
| `diff_lines` | `Option<u32>` | `None` 省略 | 统一 diff 非头部的增删行数总计，用于奥卡姆简洁度描述符 |
| `diff_sketch` | `Option<DiffSketch>` | `None` 省略 | Baker p-string + MOSS Winnowing + SuperMinHash-64 结构补丁指纹 |
| `failure_genealogy` | `Option<FailureGenealogy>` | `None` 省略 | 结构化失败归因与 nogood 指纹 |
| `selection_propensity` | `Option<f64>` | `None` 省略 | 父母分配抽样概率 `p ∈ (0, 1]`，用于 1-step SNDR off-policy 诊断 |
| `niche_id` | `Option<String>` | `None` 省略 | 候选归属的 Voronoi 行为生态位 ID |

### `EvaluationRecord` 新增字段

| 字段 | 类型 | 序列化省略条件 | 说明 |
|---|---|---|---|
| `fidelity_rung` | `u8` | `0` 省略 | 多保真度阶梯编号（`0` 为全量评测，`>= 1` 为低保真微步） |
| `fidelity_fraction` | `Option<f64>` | `None` 省略 | 相对全量评测的保真度比例，范围 `(0, 1]`；`< 1.0` 视为 micro-rung |
| `case_deltas` | `Vec<f64>` | 空数组省略 | 逐测试样本配对增量；与 `abba_interleaved` 组合且 `len >= 4` 时提供探针内 CRN 自由度 |
| `regime_deltas` | `BTreeMap<String, f64>` | 空映射省略 | 按输入 regime 分组增益，用于行为描述符与 `G_splice` vs `G_dispatch` 交叉分类 |
| `pairing` | `PairingSchedule` | `"unpaired"` 省略 | 配对调度：`unpaired`、`paired_sequential`、`abba_interleaved` |
| `peak_memory_mb` | `Option<f64>` | `None` 省略 | 峰值内存消耗（MB，非负有限值），用于资源行为描述符 |

### 嵌套结构定义

- **`DiffSketch`**：
  - `base_artifact_hash: Option<String>`（`None` 省略）
  - `patch_sha256: String`（64 位小写 SHA-256 hex）
  - `added_tokens_count: u32`
  - `hunks: Vec<HunkLocus>`（每项 `{ file, base_start, base_len, add_len }`，空省略）
  - `winnow_skel: Vec<u64>`（排序骨架指纹，空省略）
  - `winnow_lit: Vec<u64>`（排序字面量指纹，空省略）
  - `smh64: Vec<u64>`（当 `winnow_skel.len() > 128` 时的 64 槽 SuperMinHash，空省略）
  - `global_defs: Vec<String>` / `global_uses: Vec<String>`（空省略）
- **`FailureGenealogy`**：
  - `kind: FailureConstraintKind`：`invariant_violated` | `regime_regression` | `resource_ceiling` | `negative_epistasis` | `noise_floor_saturated`
  - 可选字段（`None`/空省略）：`failing_case_id`、`worst_delta`、`resource_metric`、`resource_observed`、`resource_limit`、`paired_family`、`winnow_core: Vec<u64>`、`summary`。

---

## 评估增量解析优先级（`resolved_delta`）

1. 有显式 `delta` 时直接使用；
2. 否则同一评估内同时存在 `value` 与 `baseline_value` 时，取 `value - baseline_value`；
3. 否则若 `case_deltas` 非空，取其算术均值；
4. 否则视为缺失（`None`），不做推断。

---

## 最小可 `append` 记录与 `null` 容错

`dream-rsi template --profile minimal` 可生成最小可用记录。所有带默认值的非 `Option` 字段在显式传入 `null` 时等价于默认值：

- `schema_version` → `2`、`ordinal` → `0`、`origin` → `"unknown"`、`submitted` / `rejected` → `false`、`fail_class` → `"unknown"`；
- `evaluations[].metric_name` → `"gain_pct"`、`evaluations[].cost_units` → `1.0`、`evaluations[].fidelity_rung` → `0`、`evaluations[].pairing` → `"unpaired"`；
- `evaluations[].case_deltas` / `mechanism.tags` / `mechanism.assumptions` / `migration_notes` / `inspiration_ids` / `diff_sketch.hunks|winnow_*|smh64|global_*` / `failure_genealogy.winnow_core` → `[]`；`evaluations[].regime_deltas` → `{}`；`mechanism.provenance` → `"unknown"`。

---

## 校验不变量（`LedgerRecord::validate` & `validate_parent_links`）

- `candidate_id` 在账本中必须唯一，且 `candidate_id / task_id / world_id / name` 非空；
- `parent_id` 必须指向同一 `(task_id, world_id)` 内 `round` 严格更早的候选；
- 每个候选至少有一条 evaluation；
- 所有数值（`value`, `baseline_value`, `delta`, `cost_units`, `wall_seconds`, `gpu_seconds`, `case_deltas`, `regime_deltas`, `failure_genealogy.*`, `selection_propensity`, `fidelity_fraction`, `peak_memory_mb`）必须有限；
- `cost_units >= 0`、`wall_seconds >= 0`、`gpu_seconds >= 0`、`peak_memory_mb >= 0`；
- `cache_read_input_tokens <= input_tokens`（两者同时存在时）；
- `selection_propensity` 若存在必须落在 `(0.0, 1.0]`；`fidelity_fraction` 若存在必须落在 `(0.0, 1.0]`；
- `schema_version` 必须精确等于 `2`；
- `seq`、`prev_hash`、`record_hash` 必须同时存在或同时为空；存在时必须连续且可重算。
