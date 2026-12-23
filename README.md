# dream-rsi-lite

面向**单题、跨多天持续优化**场景的 Rust 命令行工具：将探索历史固化为可审计账本，用**事实状态包 + 准入去重硬门 + 序贯噪声带裁决 + prefix-only 离线回放与规划**协同 `pi` 等编程代理，避免每轮重读全量摘要、重复提相似路线与反复复测噪声带。

[![Rust 1.87+](https://img.shields.io/badge/rust-1.87%2B-orange.svg)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Schema v2](https://img.shields.io/badge/ledger-schema%20v2-green.svg)](docs/SCHEMA.md)

---

## 背景与解决的问题

在针对单一难题连续数天、上百轮迭代的优化流程中，把不断膨胀的 `rounds.md` 摘要和「已淘汰路线清单」每轮全量喂给编程代理（如 `pi`），通常会出现三类系统性效率损耗：

1. **上下文膨胀与反复重读**：每轮重新加载历史全文，关键实验事实淹没在长文本中，且容易把缺失测量值误判为 `0` 或平台期。
2. **相似路线重复探索**：换名或改写参数后再次提出相同机制；纯靠提示词嘱咐代理“别重复”缺乏硬约束。
3. **探针在噪声带反复空转**：单次测量难以区分真实改进与随机波动，缺少统一的标定噪声带与确认次数上限，也缺少漂移识别与按天 `world_id` 隔离。

`dream-rsi-lite` 将上述职责拆分为可复现的确定性组件：

| 痛点 | 工具中的职责边界 | 对应命令 |
|---|---|---|
| 每轮重读 `rounds.md` 全文 | 确定性、有硬字节上限、零处方偏置的四区状态包（含全量紧凑淘汰签名）+ 按需证据回查 | `brief` / `show` |
| 重复提出相同或近重复路线 | 显式/`legacy_name` 精确碰撞拦截 + 多通道相似度（词法、描述重叠、驼峰改名、CJK 2-gram）与 Top-3 可解释输出 | `admit` / `dedup` |
| 探针反复复测噪声带 | 配对噪声标定（含低置信代理降级）+ 精确 Student-t Bonferroni 序贯裁决（到上限强制 `park`） | `calibrate` / `triage` |
| 盲目早停漏掉高价值候选 | 候选级严格漏检守门 + prefix-only 回放 + 参数化策略寻优、协议差异提示与 `[ADVISORY]` 水印 | `replay` / `dream` / `backtest` |
| 断账、漂移与记账摩擦 | 分场新鲜度审计、`REPORT.md` 草案补录、最小模板、`null` 容错、字段路径报错与 SHA-256 记录链 | `audit` / `backfill` / `template` / `append` / `drift` |

---

## 方法论与官方 Dream-RSI 的关系

本项目受 [*Dream-RSI: Recursive Self-Improvement through Evolving Worlds*](https://arxiv.org/abs/2609.14858)（ICLR 2027，官方仓库 [`google-research/dream-rsi`](https://github.com/google-research/dream-rsi)，官网 [dream-rsi.com](https://www.dream-rsi.com)）启发，为**独立 Rust 实现**，未复制上游代码，亦未引入受 AGPL-3.0 约束的 SimpleTES 任务文件。

| 维度 | 官方 `google-research/dream-rsi` | `dream-rsi-lite` |
|---|---|---|
| **核心定位** | 跨轮迭代重写探索策略代码（`TraceEnv` + `heuristic_search` + `plan_grid`），优化预算分配与并行度 | 面向单题多日迭代的轻量 CLI 闭环：账本、去重、噪声裁决、prefix-only 回放与有界上下文 |
| **历史注入策略** | 论文 §5.1 / Fig. 5 消融显示：将历史总结为语义方向指导（`GUIDANCE=1`）在 Fixed 与 Dream-RSI 下**均一致跑输**无指导基线（过约束多线程多样性） | **`brief` 只输出纯事实索引**（无未来方向处方），完整证据由 `show --candidate-id` 按需读取 |
| **重复路线控制** | 依赖探索 prompt 与语义提取器事后汇总 | 跑前 `admit` 硬门：确定性 `artifact_hash` / 显式签名自动 `reject`；中英文近重复默认 `review`（防误杀） |
| **噪声与复测控制** | 假设任务评测单次可得标量分（无方差/CI 建模） | `calibrate` 估计噪声；`triage` 使用精确 Student-t Bonferroni 序贯区间，超上限强制 `park` |
| **离线做梦与验证** | `AUC - λ * parallel_penalty` 评分，在线部署新策略 | 同精神目标函数 + 候选级提交漏检硬门 + 严格 prefix-only（禁止读取 `submitted`）+ 时序留出与置换/Holm 负控制 |
| **代理与成本适配** | 内置 Gemini / Claude / Codex 适配器，以尝试数计费 | 代理无关 CLI（可直接挂接 `pi`）；记录原始 token/cache/output/eval/GPU/墙钟向量与版本化价格表 |

---

## 工作流与架构

```mermaid
flowchart LR
    L[("hash-chained\nledger.v2.jsonl")] --> B["brief\n(四区有界状态包)"]
    B --> PI["pi / 编程代理\n提出候选"]
    B -.按需回查.-> SH["show\n(单候选父/子/评估)"]
    L --> SH
    PI --> AD["admit\n(allow=0 / review=3 / reject=2)"]
    AD -->|allow| EV["固定 evaluator 评测\n(+ 配对重复/usage)"]
    EV --> AP["append\n(fsync + SHA-256 链)"]
    AP --> L
    L --> TR["triage\n(promote/confirm/park/reject/repair)"]
    L --> DR["drift\n(偏移则新开 world_id)"]
    L --> DM["dream / replay / backtest\n(时序留出 + 置换检验 + 下轮规划)"]
    DM --> B
```

关键工程不变量：

- **缺失值保持缺失**：`unknown` / `null` 增益保留为 `null`，不伪造为 `0`，不触发平台或早停。
- **严格 prefix-only**：回放控制器只能看到已揭示节点的数值结果与合法动作的结构元数据，不能读取未揭示分数、失败结果或事后 `submitted` 标签。
- **精确小样本序贯统计**：双侧 Student-t 临界值使用闭式解（`df=1, 2`）与正则化不完全 Beta 函数（`df>=3`）计算，并按计划查看次数 `max_confirmations + 1` 做 Bonferroni 调整。
- **候选级提交漏检硬门**：只要任一 `submitted: true` 候选未被揭示（含部分截断如 `cap=2`），即判定 `guard=fail`。
- **确定性身份优先**：只有 `artifact_hash` 或显式 `mechanism.signature` 精确碰撞触发自动 `reject`；词法 Jaccard（英文词 + CJK 相邻 2-gram）仅召回 `review`。

---

## 安装与构建

环境要求：Rust **1.87** 或更新版本。

```bash
git clone https://github.com/zanw1/dream-rsi-lite.git
cd dream-rsi-lite
cargo build --release
cargo test
```

编译产物位于 `target/release/dream-rsi`。如需检查代码规范：

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
```

---

## 快速开始

### 路线 A：直接体验自带的多世界噪声基准

仓库附带 3 天连续世界、27 条完整 usage 与 SHA-256 链的合成基准 `examples/multi_world_noisy_ledger.jsonl`（含中文机制描述、噪声带确认/挂起、修复位与第 3 天基线漂移）及配套价格表 `examples/sample_cost_config.json`：

```bash
BIN=./target/release/dream-rsi
LEDGER=examples/multi_world_noisy_ledger.jsonl
COSTS=examples/sample_cost_config.json

# 1. 校验记录链与数据完整性
$BIN validate "$LEDGER"
$BIN audit "$LEDGER"

# 2. 用冻结基线标定重复测量噪声
$BIN calibrate "$LEDGER" --candidate-id kv-d1-champ --output /tmp/noise.json

# 3. 跑后裁决（promote / confirm / repair / park / reject）
$BIN triage "$LEDGER" --noise-model /tmp/noise.json

# 4. 生成给 pi 的四区有界状态包（默认硬上限 12000 字节）
$BIN brief "$LEDGER" --noise-model /tmp/noise.json --max-families 12 --max-retired 8

# 5. 按需回查单个候选及其父子与原始评估
$BIN show "$LEDGER" --candidate-id kv-d1-paged

# 6. 带噪声模型与真实 usage 成本的严格回放、离线寻优、回测与漂移检测
$BIN replay "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS"
$BIN dream "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS" --permutations 200 --seed 42
$BIN backtest "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS" --permutations 200 --seed 42
$BIN drift "$LEDGER" --noise-model /tmp/noise.json
```

### 路线 B：导入旧版平表账本并接入日常 `pi` 循环

```bash
# 一次性导入旧版平表（自动保留 unknown->null、parent->null 并盖 SHA-256 链）
$BIN import /path/to/attempts.jsonl --output ledger.v2.jsonl
$BIN audit ledger.v2.jsonl

# 每轮开始：仅将有界 brief 喂给 pi（含全量紧凑淘汰签名与 best 新鲜度）
$BIN brief ledger.v2.jsonl --task my-task --max-families 12 --max-retired 8 --max-retired-signatures 120 --max-bytes 12000 --noise-model noise.json

# 生成最小 / 推荐 / admit 准入 JSON 模板
$BIN template --profile minimal --task my-task --world-id world-day-1 --round 1 > candidate.json

# 跑前准入：默认 near_threshold=0.65；exit 0=allow, exit 3=review, exit 2=reject
$BIN admit ledger.v2.jsonl candidate.json --quiet --output admission.json

# 评测完成后追加（容忍缺省字段与 null，错误带精确字段路径，校验 hash 链并 fsync）
$BIN append ledger.v2.jsonl evaluated-record.json --actor pi --recorded-at 2026-12-23T09:00:00Z

# 断账时从历史 REPORT.md 生成待审阅的 v2 草案记录（自动跳过已入账轮次）
$BIN backfill /path/to/variants --task my-task --ledger ledger.v2.jsonl --output drafts.jsonl
```

---

## 最小可 `append` 记录与 `null` 容错

`append` 与 `admit` 共用同一套带字段路径诊断的反序列化与 `null` 容错逻辑：缺省或显式为 `null` 的非空默认字段（如 `fail_class`、`origin`、`ordinal`、`submitted`、`rejected`、`cost_units`、`metric_name`、`tags`、`assumptions`、`migration_notes`）会自动回落到默认值；类型不匹配时报错直接给出字段路径（例如 `field 'evaluations[0].delta': expected number or null, got string`）。

最小可用记录示例（亦可直接运行 `dream-rsi template --profile minimal` 生成）：

```json
{
  "schema_version": 2,
  "candidate_id": "my-task-r1-cand1",
  "task_id": "my-task",
  "world_id": "world-day-1",
  "round": 1,
  "name": "replace-with-mechanism-name",
  "evaluations": [{ "id": "my-task-r1-cand1:e0", "delta": null }],
  "fail_class": null
}
```

推荐 `fail_class` 取值：`adopted_candidate`、`weak_underexplored`、`fixable`、`hard_unrecoverable`、`repeated_hopeless`、`unknown`。

---

## CLI 命令参考

| 子命令 | 作用 | 关键选项 |
|---|---|---|
| `import <in> -o <out>` | 将旧版平表或未加链 JSONL 转换为带 SHA-256 链的 v2 账本 | `-o/--output` |
| `append <ledger> <record>` | 校验不变量并原子追加单条记录（容忍 `null` 默认字段，错报字段路径，`fsync`） | `--actor`、`--recorded-at` |
| `template` | 输出 `minimal` / `recommended` / `intake` JSON 模板 | `--profile`、`--task`、`--world-id`、`--round` |
| `backfill <dir>` | 扫描 `round*/REPORT.md` 生成未入账轮次的 v2 草案 JSONL | `--task`、`--world-id`、`--ledger`、`--from-round`、`-o/--output`、`--json` |
| `validate <ledger>` | 校验 schema v2、父子血缘与 SHA-256 连续链 | — |
| `audit <ledger>` | 审计缺失增益、缺轮、分场新鲜度、重复度、复测与血缘覆盖率 | `--min-gain`、`--expected-latest-round`、`--json` |
| `brief <ledger>` | 渲染四区纯事实有界状态包（含全量紧凑淘汰签名与 `best` 新鲜度） | `--task`、`--max-families`、`--max-retired`、`--max-retired-signatures`、`--max-confirmations`、`--max-bytes`、`--noise-model`、`--json` |
| `show <ledger>` | 返回指定候选的父节点、直接子节点与全部原始 evaluation | `--candidate-id`、`--json` |
| `admit <ledger> <cand>` | 跑前硬门：显式/`legacy_name` 精确碰撞、多通道改名/描述/CJK 近重复与 Top-3 展示 | `--near-threshold`（默认 `0.65`）、`--strict-near`、`--quiet`、`--output`、`--json` |
| `dedup <ledger>` | 离线检查精确签名组（区分有意义机制与占位名）及近重复复核对 | `--threshold`、`--json` |
| `calibrate <ledger>` | 由配对重复评估标定噪声模型，或显式降级为低置信代理估计 | `--candidate-id`、`--task`、`--fallback-repeated-probes`、`--fallback-task-band`、`-o/--output` |
| `triage <ledger>` | 序贯噪声带裁决（高增益不误标 `repair`，带触发字段与锚点 ID） | `--task`、`--candidate-id`、`--min-gain`、`--max-confirmations`、`--noise-model`、`--json` |
| `replay <ledger>` | 运行 5 个内置 prefix-only 策略基线并检查候选级漏检 | `--min-gain`、`--workers`、`--parallelism-penalty`、`--max-confirmations`、`--cost-config`、`--noise-model`、`--json` |
| `dream <ledger>` | 12 组参数化策略网格寻优（含参数图例、`[ADVISORY]` 水印与协议差异提示） | `--task`、`--train-fraction`、`--permutations`、`--seed`、`--fallback-width`、`--hard-max-width`、`--protocol-widen-min`、`--cost-config`、`--noise-model`、`-o/--output`、`--json` |
| `backtest <ledger>` | 时序留出选优 + world 内标签置换与 Holm 多重校正负控制（同类警告聚合） | `--train-fraction`、`--permutations`、`--seed`、`--cost-config`、`--noise-model`、`--json` |
| `drift <ledger>` | 比较同一 `artifact_hash`/显式机制早晚测量，检测环境漂移 | `--noise-model`、`--strict`、`--json` |

### 退出码约定

| 退出码 | 含义 |
|---:|---|
| `0` | 正常完成；`admit` 为 `allow` |
| `1` | 参数/文件/schema/hash 链校验错误；`show` 未找到候选；`calibrate` 无可标定数据；`drift --strict` 无任何可判组（`Stable` / `DriftDetected`） |
| `2` | `admit` 判定为 `reject`（确定性冲突，或 `--strict-near` 下命中近重复 / `legacy_name` 精确碰撞） |
| `3` | `admit` 判定为 `review`（命中 `legacy_name` 精确碰撞或多通道近重复，需人工/独立裁决） |

---

## 回放实验与基准结果

### 实验 A：671 行真实历史平表（只读导入，13 场 / 212 记录轮 / 403 期望轮）

`audit` 实测数据质量缺口：`409/671` 条缺失数值增益（保持 `null`）、`191` 个整数轮缺失、`0` 条重复测量、`0` 条父子链接、`0` 条显式机制、`3` 条 `submitted` 标签。

`replay` 结果（无噪声模型、默认单位成本、`default_beta=0.5`）：

| 策略 | score | worlds | probes | cost | guard | miss-submit | miss-high |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | -0.0183 | 9 | 671 | 671.0 | `pass` | 0 | 0 |
| `cap-2` | 0.3492 | 9 | 370 | 370.0 | **`fail`** | **1** | 5 |
| `adaptive-point` | 0.2136 | 9 | 577 | 577.0 | `pass` | 0 | 0 |
| `adaptive-cautious` | -0.0183 | 9 | 671 | 671.0 | `pass` | 0 | 0 |
| `early-stop` | 0.2556 | 9 | 428 | 428.0 | **`fail`** | **1** | 2 |

- `cap-2` 与 `early-stop` 均漏掉被部分截断的已提交候选 `cand94pread@r94[jsonl-groupby]`；旧版仅统计整轮跳过，因而误报“零漏检”。
- `backtest`（`permutations=200, seed=42`）：因每场仅 1 个未版本化 world，`train=13 / test=0`，时序 holdout 不可用；各非 `fixed` 策略相对 `fixed` 的置换检验 Holm 校正均不显著（`cap-2`: `p_raw=0.0597, p_holm=0.2388`；`adaptive-point`: `p_raw=0.3383, p_holm=0.6766`；`early-stop`: `p_raw=0.0647, p_holm=0.2388`）。
- `dream`（`permutations=200, seed=42`）：明确降级为 `in_sample_only`，按提交守门淘汰了得分更高但漏检的 `n2-rn-c2-cd0`（`0.2273, fail`），选中 `n2-rn-c3-cd0`（`train=0.2136, 564 probes, pass`；展开参数与图例直接打印在输出中），并对所有未达 `chronological_holdout + p<=0.05` 的下轮计划打上 `[ADVISORY / 仅供参考]` 水印与默认协议差异提示。
- `admit` 对抗复测：精确碰撞旧版 `legacy_name` 签名 `holdout77` 默认返回 `Review`（`exit 3`）、`--strict-near` 下返回 `Reject`（`exit 2`）；改名 `seenBACache` 命中 `0.833 [identifier_rename] seenBA [rejected]` 返回 `Review`（`exit 3`）；放行候选（如 `bit2-expansion-v2`）仍输出 Top-3 最相似候选与分数，并将常态的 `artifact_hash_missing` 降为 `info`（可用 `--quiet` 隐藏）。
- `calibrate` 降级实测：无参数跑在无复测旧账上明确提示 `candidates_with_replicates=0` 并给出补数据与降级指令；启用 `--fallback-repeated-probes --task grid-path` 估算得 `low_confidence_proxy` 噪声（`n=4, stdev=0.1732, noise_band=0.5512`），可驱动 `adaptive-cautious`（`score=0.1495, probes=591, pass`）并全程携带低置信告警。
- `dedup`：25 组精确组被拆分为 **3 组有意义机制**（`rbitphase`、`seenba`、`get`）与 **22 组低置信占位名**（`cand1..5`、`bench1..3`、`bench41/81`、`gradelocal`、`nogo`）。
- `triage --task maze-path`：高增益 `bench81c`（`+23.4`）不再被误标为 `repair`（改为 `needs_calibration`，附注 `fail_class=fixable`）；真正低增益的 `bench81b`（`-6.4`）标为 `repair` 并指出触发字段与锚点 ID。
- `audit --expected-latest-round 120`：逐场列出新鲜度与滞后轮数，准确 flags `jsonl-groupby` 断账在 r116（缺 4 轮）。
- `brief --task grid-path`：输出 `retired signatures (97/97)` 全量紧凑封口签名、标注 `holdout77` 为 `r77 (43 rounds behind latest r120)`，并明示 `0 submitted labels` 导致守门不可评估。

### 实验 B：自带多世界噪声合成基准（`examples/multi_world_noisy_ledger.jsonl`）

1 个任务 `kv-cache-opt`、3 个连续天世界（`world-day-1/2/3`）、27 条带 SHA-256 链记录（24 条含配对重复、4 条父子链、5 条 `submitted`、27 条显式机制与完整 usage 成本）。

- `calibrate --candidate-id kv-d1-champ`：`n=4, stdev=0.2449, robust_sigma=0.2224, ci95_halfwidth=0.3898, noise_band=0.7795`。
- `triage` 裁决分布：`promote=1`（`paged-arena-v2`）、`confirm=2`（`chunk-hash-index` 剩 1 次、`hybrid-lru-sink` 剩 2 次）、`repair=1`（`paged-table-guard-fix`）、`park=3`（`swap-overlap-window`、`int8-kv-quant` 与第 3 天漂移的 `champ-baseline`）、`reject=14`、`unknown=1`、`already_submitted=5`。
- `replay`（含噪声模型与 `sample_cost_config.json`）：

| 策略 | score | worlds | probes | cost | guard | miss-submit | miss-high |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fixed` | -0.0224 | 3 | 27 | 1.2 | `pass` | 0 | 0 |
| `cap-2` | 0.1421 | 3 | 21 | 0.9 | **`fail`** | **2** | 4 |
| `adaptive-point` | -0.0224 | 3 | 27 | 1.2 | `pass` | 0 | 0 |
| `adaptive-cautious` | -0.0190 | 3 | 32 | 1.4 | `pass` | 0 | 0 |
| `early-stop` | -0.0224 | 3 | 27 | 1.2 | `pass` | 0 | 0 |

- `dream`（`chronological_holdout`: `train=2, test=1, perms=200`）：选中 `n2-r4-c2-cd0`（`train=-0.0194, test=-0.0182, vs_fixed=+0.0068, tr_grd=pass, te_grd=pass, p_val=0.6766`），同时诚实警告小样本尚未击败置换零分布。
- `backtest`（`perms=200`）：训练集选中 `adaptive-cautious`，测试集 `test_delta_vs_fixed=+0.0068, submission_guard_on_test=pass`（`p_raw=0.6716, p_holm=1.0000`）。
- `drift`：检出冻结基线 `artifact:sha256:champ-v0`（`n=12, times=3`）从早期均值 `-0.017` 偏移至后期 `1.683`（`DriftDetected`），建议新开 `world_id`。
- `admit` 中文近重复实测：对描述为 `分块哈希前缀索引缓存优化重复上下文命中` 的新候选，与 `kv-d2-chunk-hash` 算出 CJK 2-gram Jaccard `0.500`，在 `--near-threshold 0.4` 下返回 `Review`（退出码 `3`）。

> [!NOTE]
> 以上实验 A 与实验 B 的数值均由本仓库 `target/release/dream-rsi` 实测产出；由于实验 A 每场仅 1 个 world 且无复测、实验 B 为 27 条合成基准，**两者均未证明跨天在线泛化优势**，线上策略切换前应继续积累多日真实世界并执行在线 A/B 或 switchback 对照。

---

## 文档与规范

- [docs/SCHEMA.md](docs/SCHEMA.md)：Ledger v2 JSONL 字段语义、成本向量与校验不变量。
- [docs/METHOD.md](docs/METHOD.md)：精确 Student-t 序贯区间、prefix-only 回放、参数化 `dream` 规划、`triage` 状态机与评分口径。
- [docs/RESEARCH.md](docs/RESEARCH.md)：官方 Dream-RSI 一手核查、去重/统计/漂移/成本/记忆架构文献依据与取舍。
- [SCENARIOS.md](SCENARIOS.md)：适用场景、不适用边界与日常操作闭环。

---

## 局限与非声明边界

- **历史回放是诊断性的，不是因果证明**：改变喂给 `pi` 的提示词或上下文形态会改变候选生成分布，旧账无法预测新分布，必须通过在线 A/B 或 switchback 验证。
- **JSONL hash chain 的威胁模型**：可检测意外损坏与局部改写，但无法防御能重写整条链的本地恶意篡改；更高保证场景需外部签名检查点。
- **权威存储规模**：当前为全量加载 JSONL 快照，尚未迁移到索引化 SQLite/CAS 事件库；大规模长期账本建议分片或后续引入 SQLite。
- **词法去重边界**：CJK 2-gram + 英文词 Jaccard 用于召回复核，不是 embedding 或 AST 级的 Type-4 功能等价检测器；`--strict-near` 仅应在本地标注集验证误杀率后启用。
- **`submitted` 标签来源**：目前由账本记录声明，而非独立发布系统的签名回执。

---

## 许可证与归属

本项目代码采用 [MIT License](LICENSE)。方法灵感来自 *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*（arXiv:2609.14858，官方代码 `google-research/dream-rsi`，Apache-2.0）。本项目未包含任何来自 SimpleTES（AGPL-3.0）的任务文件。
