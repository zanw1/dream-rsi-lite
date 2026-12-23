# dream-rsi-lite

面向“单题、跨多轮持续优化”的 Rust 工具：把尝试历史写成可审计账本，用噪声感知、prefix-only 的方式比较探索策略，并给 pi 生成有界状态包。

方法来源：*Dream-RSI: Recursive Self-Improvement through Evolving Worlds*（arXiv:2609.14858，官方代码 `google-research/dream-rsi`）。本项目是独立实现，不复用上游代码；它复用“历史作为回放世界 / 优化探索控制器”的思想，并补上旧版缺失的账本、去重和噪声语义。

## v2 改变了什么

旧版把 671 行平表按轮截断，存在几个会直接误导策略的问题：

- `unknown` 增益被当成 `0`，提取失败会被误判成平台期；
- 只把“整轮跳过”算漏检，`cap=2` 截掉已提交候选仍显示 0 漏检；
- 没有父节点、机制身份、重复测量和真实成本；
- `rounds.md` 全文仍进入 agent 上下文，重复路线与噪声复测无法被硬约束。

当前 Rust v2 的约束：

1. 缺失值保留为 `null` / 空样本，不伪造为 0。
2. 每个候选有稳定 `candidate_id`、可空的 `parent_id`、`route_family_id`、机制来源和结构化评估列表。
3. 漏检按候选级检查；任何已提交候选只要没被揭示就计漏检，部分截断也算。
4. 有重复评估时用平均值与 95% 区间判断 `gain` / `no_gain` / `inconclusive`；没有噪声模型时单次测量只标为 `point`。
5. 连续确认使用按计划查看次数做 Bonferroni 调整的临界值，避免反复查看后仍宣称固定样本 95% 区间。
6. 控制器只能读取已揭示前缀和动作结构，不能读取未揭示候选的分数、提交标记或失败结果。
7. `admit` 在任何真实运行前检查 schema、父节点、内容 hash、显式机制签名和近重复；只有确定性身份证据自动拒绝，模糊相似默认进入人工复核。
8. 导入和追加使用 SHA-256 记录链；完整评估必须通过 `append` 增加，不再靠原地改写历史行。
9. `brief` 命令把完整历史压成有界状态包；完整证据按 `candidate_id` 回查，不再要求 pi 每轮读完整摘要。

## 构建

需要 Rust 1.87 或更新版本。

```bash
cargo build --release
cargo test
```

二进制位于 `target/release/dream-rsi`。

## 快速使用

### 1. 导入旧版平表

```bash
dream-rsi import \
  /path/to/attempts.jsonl \
  --output ledger.v2.jsonl
```

导入保持以下事实不变：

- 数值增益写入 `evaluations[].delta`；
- `gain_pct: "unknown"` 变成没有数值 delta 的评估记录；
- 缺失父节点写成 `parent_id: null`，并在 `migration_notes` 里记录；
- 没有日期的记录不会被补造 `day_index`；
- 旧版 `probe` 名只作为低置信 `legacy_name` 机制签名，不冒充显式机制。

`import` 会在导出的每条记录上写入 `seq / prev_hash / record_hash`。`validate` 会检查连续序号和 SHA-256 链，`audit` 会报告 `Valid / Unhashed / Invalid`。

完整评估完成后，用 `append` 追加单条 canonical 记录；它会验证父关系、重复 ID 和链位置，并调用 `fsync`：

```bash
dream-rsi append ledger.v2.jsonl evaluated-record.json \
  --actor pi \
  --recorded-at 2026-12-23T09:00:00Z
```

`append` 不接受已损坏的 hash chain；旧版未加链文件应先 `import` 一次。

### 2. 审计数据质量

```bash
dream-rsi audit ledger.v2.jsonl
dream-rsi audit ledger.v2.jsonl --json
```

在现有 671 行回放账上，审计结果为：

```text
candidates:                671
tasks / worlds:            13 / 13
recorded / expected rounds: 212 / 403 (191 missing)
known / missing candidates: 262 / 409
submitted candidates:      3
candidate replicates:      0
linked parents:            0
```

这些警告会进入输出：409 个未知增益、191 个缺失轮、没有重复测量、没有父节点。

### 3. 运行严格回放

```bash
dream-rsi replay ledger.v2.jsonl
dream-rsi replay ledger.v2.jsonl --json
```

内置策略：

| 策略 | 用途 |
|---|---|
| `fixed` | 固定全宽，揭示每一轮全部候选 |
| `cap-2` | 每轮最多两个候选，用来检验部分截断漏检 |
| `adaptive-point` | 用单次数值点估计做自适应，仅用于兼容旧数据诊断 |
| `adaptive-cautious` | 仅在确认增益/确认无增益时改变平台状态；未确认和缺失都保持中性 |
| `early-stop` | 强早停基线，用来暴露高价值候选遗漏 |

回放同时在 5 个 beta 值上运行，按冻结世界的质量-成本前沿 AUC 减并行惩罚计算 `score`。没有正增益的可评分世界不会被硬塞成负分平均。详细口径见 `docs/METHOD.md`。

`guard` 列是提交级硬门：只有账本里存在 `submitted` 标签且策略没有漏掉任何已提交候选时才是 `pass`；没有提交标签时显示 `n/a`，不能据此宣称“零漏检”。

在现有 671 行账上，`cap-2` 会明确报告：

```text
submitted misses: cand94pread@r94[jsonl-groupby]
```

这正是旧实现因“只看整轮 skip”而漏报的部分截断案例。

### 4. 时序留出与置换负控制

```bash
dream-rsi backtest ledger.v2.jsonl \
  --train-fraction 0.7 \
  --permutations 200 \
  --seed 42
```

`backtest` 做两件事：

- 每个 task 按最早 `day_index → round → world_id` 排序，前面的 world 用于选择控制器，后面的 world 只做测试；
- 在每个 world 内打乱 `delta` 和 `submitted` 标签，重复运行全部策略，输出相对 `fixed` 的真实优势、零分布均值/95 分位、原始 p 值和 Holm 校正 p 值。

时序 holdout 不足两个 world 时不会伪造结论，而是明确报 `n/a` 与警告。只有一个 world 的旧 671 行账因此不能通过这项检查。

漂移检查：

```bash
dream-rsi drift ledger.v2.jsonl --noise-model noise.json
```

它按显式 `artifact_hash`（缺失时退回显式 mechanism signature）比较早期和后期重复测量。明确偏移会给出 `drift_detected` 并建议新建 `world_id/world_version`；只有一个时间点或样本不足时报 `insufficient`。

### 5. 标定噪声并启用确认策略

同一候选需要有至少两次配对评估。输入可以是 canonical ledger：

```bash
dream-rsi calibrate ledger.v2.jsonl \
  --candidate-id <same-code-repeated-id> \
  --output noise.json

dream-rsi replay ledger.v2.jsonl --noise-model noise.json
```

噪声模型保存：

- 样本数、均值、样本标准差；
- MAD 稳健标准差；
- 95% 区间半宽；
- 标定得到的噪声带。

`adaptive-cautious` 默认对每个候选最多追加 2 次 confirmation；达到上限后仍落在噪声带中的结果保持 `inconclusive`，不再继续消耗探针。可用 `replay --max-confirmations N` 调整。

重复评估应保存为同一候选的多个 `evaluations[]`，每个样本有唯一 `id`、自己的 `round`，最好有配对 `seed`、`value`、`baseline_value`。只给一个候选估噪声时，应重复运行同一份代码/基线，而不是重复抽取不同候选。

成本可以按真实 usage 重算，而不是只用固定的 `cost_units`：

```json
{
  "input_token_weight": 0.000003,
  "cache_read_input_weight": 0.0000003,
  "output_token_weight": 0.000015,
  "eval_call_weight": 0,
  "wall_second_weight": 0,
  "gpu_second_weight": 0.00002,
  "fallback_cost_unit_weight": 1,
  "unit_scale": 1,
  "price_table_id": "provider-2026-12",
  "as_of": "2026-12-23",
  "require_complete_usage": true
}
```

```bash
dream-rsi replay ledger.v2.jsonl --cost-config costs.json
dream-rsi backtest ledger.v2.jsonl --cost-config costs.json
```

有 usage 字段时按非缓存输入、缓存读取、输出、计费 evaluation call、GPU 秒和可选的墙钟影子价格计算；没有 usage 时回退到 `cost_units × fallback_cost_unit_weight`。`require_complete_usage=true` 会拒绝缺失任何已加权字段的账本，防止把缺失静默当成 0。墙钟时间通常更适合当延迟护栏；如与 GPU 时间重叠，不要把两者都当成实际账单重复相加。

### 6. 准入硬门与去重审查

真实评估前先运行：

```bash
dream-rsi admit ledger.v2.jsonl candidate.json \
  --near-threshold 0.85 \
  --output admission.json
```

退出码和状态：

- `0 / allow`：身份、父关系和签名检查通过；
- `3 / review`：存在同世界近重复，需要人工或独立裁决；
- `2 / reject`：schema、父关系、确定性内容 hash、显式签名或 `--strict-near` 硬门失败。

自动拒绝只接受确定性证据。token Jaccard 只用于召回和复核；`--strict-near` 只有在本地标注集证明零误杀后才应开启。`admission.json` 保存规则版本、阈值、匹配 ID 和原因。

离线审查已有历史：

```bash
dream-rsi dedup ledger.v2.jsonl --threshold 0.7
dream-rsi dedup ledger.v2.jsonl --threshold 0.7 --json
```

去重分两层：

- 规范化后的显式 `mechanism.signature` 完全相同：直接列组；
- 机制名称、描述、标签的 token Jaccard 相似度超过阈值：列为复核对。

相似度只用于审查，不会自动删除记录或永久禁止某方向。正式 ledger 应填真实机制签名，不要依赖旧版 `probe` 名。

### 7. 给 pi 的有界状态包

```bash
dream-rsi brief ledger.v2.jsonl --task my-task --max-families 12 --max-bytes 12000
dream-rsi brief ledger.v2.jsonl --task my-task --noise-model noise.json
```

状态包只包含：

- `schema_version`、`ledger_digest` 和是否发生路线族截断；
- 世界版本数、候选数、最新轮次；
- 最佳观测候选及其样本数/证据状态；
- 最多 N 个未退役路线族及稳定 `candidate_id`；
- 精确重复组数量；
- 缺失值与噪声模型警告。

完整历史保留在 ledger 中。需要查看具体证据时按需检索：

```bash
dream-rsi show ledger.v2.jsonl --candidate-id <candidate-id>
dream-rsi show ledger.v2.jsonl --candidate-id <candidate-id> --json
```

`show` 只返回该候选、父节点、直接子节点和全部 evaluation，不把整份历史重新塞回上下文。退役路线不逐条展开，只给计数；需要复活某条路线时，再由具体修复假设触发证据检索。

Markdown 状态包受 `--max-bytes` 硬字节上限约束，截断时写入显式 `[truncated by max_bytes]`；`--json` 保留完整结构化报告，适合程序处理，不应重新全文灌给模型。

## canonical 记录

最小数据契约见 `docs/SCHEMA.md`，仓库附带一份合成样例 `examples/sample_ledger.jsonl`。

核心约束：

- 所有数值必须有限；
- 每个候选至少有一条 evaluation 记录；
- 新世界必须使用新 `world_id`；同一世界内 `parent_id` 必须能解析到已有候选；
- 缺失增益使用 `delta: null`，不得写 0；
- `submitted: true` 表示该候选进入过正式提交，不是“看起来不错”。

## 验证

当前测试覆盖：

- legacy 缺失增益不会变成 0；
- 部分截断已提交候选会被计漏检；
- 缺失值不会触发平台/早停；
- 校准后的重复评估能够区分 gain、no-gain、inconclusive；
- 噪声带中的候选会在后续轮次进入确认动作；
- 状态包保持有界并隐藏退役族明细；
- 候选详情按需返回父节点、子节点和原始 evaluation；
- 严格 schema、父节点倒序和重复 candidate ID 会被拒绝；
- 导入/追加生成 SHA-256 记录链，篡改会被 `validate` 检出；
- 准入 gate 自动拒绝精确重复，fuzzy 近重复默认只进入 review；
- usage 权重成本、时序 holdout、置换/Holm 负控制和 champion 漂移；
- CLI 导入、审计、回放和噪声标定的端到端路径。

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
```

## 边界

- 回放只能覆盖账本里已经发生的候选；它不能预测新提示或新上下文会生成什么新路线。
- 改变 pi 的提示、工具或记忆形态会改变候选分布，必须做在线 A/B，不能仅靠旧 trace 回放判定收益。
- 当前策略是诊断基线，不是经过长期线上验证的生产控制器。上线前应使用时序留出世界、标签置换和时间序列对照。
- 旧数据没有重复评估、父节点和时间戳。`import` 会如实保留这些缺口，因此旧账上的任何“零漏检/省多少探针”结论都必须注明口径。
- hash chain 能发现意外损坏和局部改写，但不能防能重写整条链的本地恶意用户；更强威胁模型需要外部签名/检查点。
- `submitted` 仍是导入的证据标签，不是独立发布系统回执；高保证场景应由外部系统写入或签名。
- 当前权威存储仍是 JSONL 快照，`show` 会加载整账；规模很大时应迁移到索引化 SQLite/CAS 存储。

## 许可与归属

代码使用 MIT License。方法归属见 `LICENSE` 末尾和 `docs/METHOD.md`。官方 Dream-RSI 使用 Apache-2.0；从 SimpleTES 下载的部分官方任务文件另受 AGPL-3.0 约束，本项目没有引入这些任务文件。

调研来源和设计取舍见 `docs/RESEARCH.md`。
