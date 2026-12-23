# dream-rsi-lite

面向**单题、跨多天持续优化**场景的 Rust 命令行工具与独立评测/协同框架（**v0.3.0**）：**独立使用优先**（零外部代理依赖、零新增 Crate），将探索历史固化为并发安全的可审计账本，并通过**密封防篡改评测、Baker-Winnowing 结构代码去重、VA-t-SPRT 序贯裁决、CUSUM+EWMA 漂移检测、双模式正交交叉与 Niche-Elites 父母分配**闭环协同人类开发者、脚本、或任意编程代理（Claude Code / Codex / Gemini CLI / Antigravity / Pi / OpenCode）。

[![Rust 1.89+](https://img.shields.io/badge/rust-1.89%2B-orange.svg)](https://www.rust-lang.org/)
[![Version 0.3.0](https://img.shields.io/badge/version-0.3.0-blue.svg)](Cargo.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Schema v2](https://img.shields.io/badge/ledger-schema%20v2-green.svg)](docs/SCHEMA.md)

---

## 核心特性（v0.3.0）

- **零新增 Crate、Rust 1.89+ MSRV**：核心库仅依赖 `anyhow`、`clap`、`serde`、`serde_json`、`sha2`、`thiserror` 6 个基础 crate；使用 Rust 1.89 标准库 `File::lock()` 实现双 OS 级文件锁（`ledger.lock` / `bench.lock`），同步 `stdio` MCP 服务器零 `tokio` / `rmcp` 依赖。
- **独立优先（Standalone-First，Modes S1–S3）**：
  - 默认 `dream-rsi init`（`--targets standalone`）**不在工作区写入任何代理 dotfile**（无 `.pi`/`.claude`/`.agents`/`.mcp.json`），Git 仓库下全部状态隐式存放在 `<git-common-dir>/dream-rsi`。
  - 支持 **3 命令人类/脚本闭环**（`init` → `next` → `eval`）、**无 Git 目录模式**（`--no-git` 纯 Rust Myers 统一 diff 快照）与 **多 Worker 并行工作树监管**（`run-round --workers N --cmd` + 双提交契约）。
- **密封防篡改评测（Sealed Anti-Tamper）**：`init` 对 `protected_paths` 与 `evaluator_entrypoint` 计算 SHA-256 清单并拷贝密封副本到 `<state_dir>/sealed/`；`eval` 在跑前与跑后双向验签，一旦篡改立即中止（退出码 `2`）、写 `tampered_protected_path` 链上审计记录并自动恢复干净副本。
- **结构级代码去重 + 失败 Nogood**：除词法/改名/CJK 2-gram 外，`admit --diff` 与 `eval` 对统一 diff 提取 **Baker p-string + MOSS 稳健 Winnowing + Ertl SuperMinHash-64** 结构指纹（`DiffSketch`）：自动拦截改变量名/加注释的 Type-2 代码克隆（`exit 2`），同时放行修改同一热点行的不同算法；并支持按历史失败派生 `NoiseFloorSaturated` 与显式 `FailureGenealogy` nogood。
- **统计与演化闭环升级**：
  - **VA-t-SPRT + 随时有效 NIG 置信序列**：确定性 `d0` 锚点 + 方差膨胀防线 + 合取晋升门限，支持 AB-BA 交错 CRN 评测与单次早停；`triage` 按 `llr` 排序并支持跨保真度微步 LCB 剪枝。
  - **CUSUM + EWMA 漂移检测**：前缀基准 `mu_0` + 双边 CUSUM + 时变 EWMA，精准区分持续漂移（`drift_detected` → 建议新开 `world_id`）与已恢复的瞬态抖动（`transient_spike`）。
  - **双模式正交交叉（`crossover`）**：基于 diff3 严格间隔与全局 Def/Use 不交性，自动区分可机械拼接的正交补丁（`mechanical_splice` + 自动合成组合补丁）与互毁型专精候选（`conditional_dispatch`）。
  - **零嵌入 Niche-Elites 档案 + 反锚定简报（`select-parents` / `brief --anti-anchor`）**：4D 行为描述符 Voronoi 生态位 + Empirical-Bayes 收缩 + Pareto 垫脚石 + 腐烂衰减风险 + 虚拟 `GEN` 探索臂与 `epsilon=0.10` 保底 propensity，配合 `< 4 KB` 角色隔离简报防止全局失败墓地锚定多样性。
  - **多代理兼容（可选启用）**：按需 `--targets skill,mcp,claude,codex,gemini,antigravity,pi` 一键脚手架；内置 `< 1.5 ms` 编译型多方言钩子守门（`dream-rsi hook`）与同步 `stdio` MCP 服务（`dream-rsi mcp`）。

---

## 独立工作流（Standalone-First：Modes S1–S3）

### Mode S2：Git 仓库 3 命令闭环（人类或自定义脚本）

```bash
# 1. 初始化并密封受保护的评测脚本（默认 --targets standalone，零代理 dotfile）
dream-rsi init \
  --task kv-cache-opt \
  --world-id world-day-1 \
  --evaluator-cmd "sh ./scripts/eval.sh --seed {seed}" \
  --evaluator-entrypoint scripts/eval.sh \
  --protected scripts/eval.sh \
  --seeds s0,s1,s2,s3

# 2. 分配下一轮父节点/角色并打印 < 4 KB 反锚定简报（可加 --checkout 自动切出父状态）
dream-rsi next --checkout

# （修改你的源码实现新机制）

# 3. 事务性评测：防篡改验签 -> DiffSketch 准入硬门 -> 可选 build -> bench.lock 串行 AB-BA 评测 -> VA-SPRT 早停 -> 原子哈希链入账
dream-rsi eval \
  --name paged-arena-v2 \
  --sig paged-arena-allocator-v2 \
  --op "paged arena allocator" \
  --point "src/allocator.rs::alloc_block" \
  --desc "arena-backed paged block table reducing malloc overhead"

# 随时基于 CAS 补丁在历史候选与 baseline 之间切换
dream-rsi checkout baseline --force
dream-rsi checkout <candidate_id>
```

### Mode S1：非 Git 目录（`--no-git` 纯 Rust Myers 快照）

无需初始化 Git 仓库，所有状态保存在 `.dream-rsi/`，通过纯 Rust Myers diff 与 `.dream-rsi/snapshots/` 自动追踪改动、去重与回滚：

```bash
dream-rsi init --no-git --task my-kernel --evaluator-cmd "sh ./eval.sh" --evaluator-entrypoint eval.sh
# 修改文件后直接 eval，重复或改变量名克隆在运行 evaluator 前即以 exit 2 拦截
dream-rsi eval --name dual-lane-rotate --sig dual-lane-rotate-v1
```

### Mode S3：多 Worker 并行工作树 + 预分工避重与双提交契约（`run-round`）

`run-round` 在拉起并行 Worker 前会先做两层结构分工避重，并在落账阶段执行明确的去重契约：

1. **预先分工避重**：
   - 有历史档案时，`allocate_parents` 无放回优先分配不同的 Niche-Elite / Repair / Combination 父节点，避免重复分派无条件 `GEN`；
   - 冷启动或多 `GEN` 槽位时，自动扫描非受保护源码符号/文件并按历史触达次数升序分配互不重叠的 `focus_locus`，向每个 Worker 注入环境变量 `DREAM_RSI_SLOT`、`DREAM_RSI_WORKERS`、`DREAM_RSI_FOCUS_LOCUS`、`DREAM_RSI_PEER_LOCI`，并在 `brief.md` 写入客观的 `Parallel Slot Partition` 区块。
2. **双提交与同补丁去重契约**：
   - 每个 Worker 既可主动调 `dream-rsi eval` / MCP `dream_eval`，也可改完文件直接 `exit 0` 由监管器自动接管 `eval`；
   - 若两个 Worker 产出**不同补丁**：两者均进入 `Committed`（`committed_count=2, deduplicated_count=0`）；
   - 若两个 Worker 仍产出**完全相同补丁**：首个抢到锁的 Worker 正常 `Committed`，第二个在跑基准前即被去重硬门拦截（`eval_status=AdmissionRejected`, `deduplicated=true`, `failed_count=0`, `seeds_run=0`），省下 100% 重复基准算力且账本哈希链严格保持 1 条有效记录。

```bash
# 2 个隔离 scratch worktree 并行运行自定义突变脚本（可直接读取 $DREAM_RSI_SLOT / $DREAM_RSI_FOCUS_LOCUS）
dream-rsi run-round --workers 2 --cmd "./scripts/my_mutator.sh" --driver standalone --json

# 校验并发写入后的 SHA-256 哈希链
dream-rsi validate .git/dream-rsi/ledger.v2.jsonl
```

### 新任务冷启动速查（零历史空账起步）

- **自动工作区一步冷启动（推荐）**：`dream-rsi init --task my-task --evaluator-cmd "sh ./scripts/eval.sh --seed {seed}" --evaluator-entrypoint scripts/eval.sh --calibrate-baseline 4` 一次性建账、密封评测脚本、跑 4 次基线复测并生成 `noise.json`。
- **纯手工账本起步（无需配置评测命令）**：
  ```bash
  dream-rsi init --ledger ledger.jsonl --task my-task --world-id world-day-1
  dream-rsi template --profile minimal --task my-task --round 1 --name radix-pass > c1.json
  dream-rsi admit ledger.jsonl c1.json   # minimal 模板自带显式机制签名，可直接过 admit
  dream-rsi append ledger.jsonl c1.json
  # 冷启动期（<2 轮或 <=3 条数值记录）运行 dream 会自动进入 cold_start 模式，保持 fixed 策略并给出宽探针+标定建议
  ```

---

## 多代理兼容（按需 Opt-In）

无需修改核心工作流，随时可通过 `--targets` 为目标代理生成配置，或直接运行 `mcp` / `hook` / `run-round --driver`：

```bash
# 按需生成指定代理适配器（支持逗号分隔：standalone,skill,mcp,pi,claude,codex,gemini,antigravity,all）
dream-rsi init --task my-task --evaluator-cmd "python3 scripts/bench.py" --protected scripts/bench.py --targets skill,mcp,claude,codex,gemini,antigravity,pi

# 启动零依赖同步 stdio MCP 服务器（提供 dream_next / dream_show / dream_admit / dream_eval / dream_crossover）
# 支持独立 reader 线程即时响应 notifications/cancelled，并在提供 _meta.progressToken 时逐 seed 推送 notifications/progress
dream-rsi mcp --dir .

# 编译型多方言 pre-tool 钩子守门（< 1.5 ms，零 jq/node/python 依赖，拦截直调 evaluator_cmd 与修改 protected_paths/.dream-rsi/）
dream-rsi hook --dialect auto   # 支持 auto | claude (PreToolUse) | gemini (BeforeTool) | antigravity (toolCall)

# 无头并行调度外部编程代理（自动解析标准化 token usage，含 Anthropic cache 求和修正）
dream-rsi run-round --workers 4 --driver claude   # 支持 standalone | claude | codex | gemini | opencode | pi
```

---

## 安装与构建

环境要求：Rust **1.89** 或更新版本。

```bash
git clone https://github.com/zanw1/dream-rsi-lite.git
cd dream-rsi-lite
cargo build --release
cargo test
```

检查代码格式与静态 lint：

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
```

---

## 离线分析快速开始（自带多世界噪声基准）

仓库附带 3 天连续世界、27 条完整 usage 与 SHA-256 链的合成基准 `examples/multi_world_noisy_ledger.jsonl` 及配套价格表 `examples/sample_cost_config.json`：

```bash
BIN=./target/release/dream-rsi
LEDGER=examples/multi_world_noisy_ledger.jsonl
COSTS=examples/sample_cost_config.json

$BIN validate "$LEDGER"
$BIN audit "$LEDGER"
$BIN calibrate "$LEDGER" --candidate-id kv-d1-champ --output /tmp/noise.json
$BIN triage "$LEDGER" --noise-model /tmp/noise.json
$BIN drift "$LEDGER" --noise-model /tmp/noise.json
$BIN select-parents "$LEDGER" --task kv-cache-opt --workers 4 --noise-model /tmp/noise.json
$BIN brief "$LEDGER" --task kv-cache-opt --anti-anchor --role explore --noise-model /tmp/noise.json
$BIN replay "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS"
$BIN dream "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS" --permutations 200 --seed 42
$BIN backtest "$LEDGER" --noise-model /tmp/noise.json --cost-config "$COSTS" --permutations 200 --seed 42
```

---

## CLI 命令参考

### 工作区闭环与多代理协同命令（v0.3.0 新增）

| 子命令 | 作用 | 关键选项 |
|---|---|---|
| `init` | 初始化工作区、密封 `protected_paths`、`--no-git` 基线快照及可选代理脚手架 | `--dir`、`--task`、`--world-id`、`--evaluator-cmd`、`--evaluator-entrypoint`、`--build-cmd`、`--seeds`、`--protected`、`--min-gain`、`--max-confirmations`、`--direction`、`--no-git`、`--targets`（默认 `standalone`）、`--json` |
| `next` | 通过 `NicheArchive + allocate_parents` 分配下一槽位并输出 `< 4 KB` 反锚定简报 | `--dir`、`--round`、`--checkout`、`--seed`、`--json` |
| `checkout <id>` | 将工作区还原至 `baseline` 或任意历史候选的 CAS 补丁/快照 | `--dir`、`--force`、`--json` |
| `eval` | 执行完整事务评测（防篡改 → DiffSketch 准入 → 构建 → `bench.lock` AB-BA 评测 → VA-SPRT 早停 → 锁保护哈希链入账） | `--dir`、`--name`、`--sig`、`--op`、`--point`、`--desc`、`--origin`、`--parent`、`--family`、`--round`、`--near-threshold`、`--strict-near`、`--allow-review`、`--lease-token`、`--usage-tokens`、`--actor`、`--json` |
| `run-round` | 并行监管多隔离工作树，支持 `--cmd` 独立脚本与外部无头代理及双提交契约 | `--dir`、`--workers`、`--cmd`、`--driver`（`standalone\|claude\|codex\|gemini\|opencode\|pi`）、`--round`、`--seed`、`--json` |
| `crossover <in>` | 发现正交可拼接（`mechanical_splice`）与条件分派（`conditional_dispatch`）组合对 | `--task`、`--min-gain`、`--top`、`--patches-dir`、`--noise-model`、`--json` |
| `select-parents <in>` | 构建零嵌入 Niche-Elites 档案并输出带 propensity 的并行父节点分配 | `--task`、`--world-id`、`--workers`、`--niches`、`--min-gain`、`--round`、`--seed`、`--noise-model`、`--json` |
| `mcp` | 启动零依赖同步换行分隔 JSON-RPC 2.0 `stdio` MCP 服务器 | `--dir` |
| `hook` | 读取 `stdin` pre-tool 载荷并输出方言原生 JSON 拒绝决策 | `--dialect`（`auto\|claude\|gemini\|antigravity`） |

### 账本审计、统计与离线回放命令（v0.3.0 升级）

| 子命令 | 作用 | 关键选项 |
|---|---|---|
| `import <in> -o <out>` | 将旧版平表或未加链 JSONL 转换为带 SHA-256 链的 v2 账本 | `-o/--output` |
| `append <ledger> <rec>` | 通过 OS 文件锁与单缓冲区写入原子追加单条记录（并发哈希链安全，容忍 `null` 默认字段） | `--actor`、`--recorded-at` |
| `template` | 输出 `minimal` / `recommended` / `intake` JSON 模板 | `--profile`、`--task`、`--world-id`、`--round` |
| `backfill <dir>` | 扫描 `round*/REPORT.md` 生成未入账轮次的 v2 草案 JSONL | `--task`、`--world-id`、`--ledger`、`--from-round`、`-o/--output`、`--json` |
| `validate <ledger>` | 校验 schema v2、父子血缘与 SHA-256 连续链 | — |
| `audit <ledger>` | 审计缺失增益、缺轮、分场新鲜度、重复度、复测与血缘覆盖率 | `--min-gain`、`--expected-latest-round`、`--json` |
| `brief <ledger>` | 渲染传统四区状态包，或加 `--anti-anchor/--role/--parent/--inspiration` 渲染角色隔离反锚定简报 | `--task`、`--parent`、`--role`（`new\|explore\|refine\|repair\|combination\|crossover`）、`--inspiration`、`--anti-anchor`、`--max-families`、`--max-retired`、`--max-retired-signatures`、`--max-bytes`、`--noise-model`、`--json` |
| `show <ledger>` | 返回指定候选的父节点、直接子节点与全部原始 evaluation | `--candidate-id`、`--json` |
| `admit <ledger> <cand>` | 跑前硬门：词法/改名/CJK + 可选 `--diff` Baker-Winnowing 结构克隆与 nogood 拦截 | `--diff`、`--near-threshold`（默认 `0.65`）、`--strict-near`、`--quiet`、`--output`、`--json` |
| `dedup <ledger>` | 离线检查精确签名组（区分有意义机制与占位名）及近重复复核对 | `--threshold`、`--json` |
| `calibrate <ledger>` | 由配对重复评估标定噪声模型，或显式降级为低置信代理估计 | `--candidate-id`、`--task`、`--fallback-repeated-probes`、`--fallback-task-band`、`-o/--output` |
| `triage <ledger>` | VA-t-SPRT + NIG CS 序贯裁决（输出 `llr`，支持跨保真度微步剪枝） | `--task`、`--candidate-id`、`--min-gain`、`--max-confirmations`、`--noise-model`、`--json` |
| `replay <ledger>` | 运行 5 个内置 prefix-only 策略基线（含确认感知参考预算与候选级漏检守门） | `--min-gain`、`--workers`、`--parallelism-penalty`、`--max-confirmations`、`--cost-config`、`--noise-model`、`--json` |
| `dream <ledger>` | 12 组参数化策略网格寻优（含 `prequential_z`、`permutation_mode` 与可选 `sndr_diagnostic`） | `--task`、`--train-fraction`、`--permutations`、`--seed`、`--fallback-width`、`--hard-max-width`、`--protocol-widen-min`、`--cost-config`、`--noise-model`、`-o/--output`、`--json` |
| `backtest <ledger>` | 时序留出选优 + 轮内/滚动 4 块置换负控制、Holm 校正、`prequential_z` 与 1-step SNDR | `--train-fraction`、`--permutations`、`--seed`、`--cost-config`、`--noise-model`、`--json` |
| `drift <ledger>` | 前缀锚定 CUSUM + EWMA 漂移检测（区分 `DriftDetected` 与 `TransientSpike`，输出 `cusum_peak`/`ewma_z`/`onset`） | `--noise-model`、`--strict`、`--json` |

### 退出码约定

| 退出码 | 含义 |
|---:|---|
| `0` | 正常完成；`admit` 为 `allow`；`eval` 成功入账；`hook` 始终返回 `0`（拒绝决策通过 stdout JSON 传递）；`drift --strict` 至少存在一个可判组（`Stable` / `DriftDetected` / `TransientSpike`） |
| `1` | 参数/文件/schema/hash 链校验错误；`eval` 构建或评测执行失败；`show` 未找到候选；`calibrate` 无可标定数据；`drift --strict` 所有组均为 `Insufficient` |
| `2` | `admit` 判定为 `reject`（确定性碰撞、Type-2 结构代码克隆或 `--strict-near` 拦截）；`eval` 准入拒绝或检测到 `protected_paths` 篡改并中止恢复 |
| `3` | `admit` 判定为 `review`；`eval` 触发 `review` 且未传 `--allow-review` |

---

## 文档与规范

- [docs/SCHEMA.md](docs/SCHEMA.md)：Ledger v2 JSONL 字段语义、v0.3.0 向后兼容可选字段、成本向量与校验不变量。
- [docs/METHOD.md](docs/METHOD.md)：VA-t-SPRT + NIG 置信序列、AB-BA CRN、CUSUM+EWMA 漂移、Baker-Winnowing 结构指纹、双模式正交交叉、Niche-Elites 与 anytime EB 回放方法论。
- [docs/RESEARCH.md](docs/RESEARCH.md)：官方 Dream-RSI 一手核查、去重/统计/漂移/成本/记忆架构文献依据与取舍。
- [SCENARIOS.md](SCENARIOS.md)：适用场景、不适用边界与日常操作闭环。

---

## 局限与非声明边界

- **历史回放是诊断性的，不是因果证明**：改变代理提示词或上下文形态会改变候选生成分布，旧账无法预测新分布；1-step SNDR 仅作为单步短视 off-policy 分配诊断，不声称多代 rollout 因果最优，在线策略切换仍须随机 A/B 或 switchback 验证。
- **本地防篡改与锁边界**：双文件锁与 `<state_dir>/sealed/` 可防止常规并发写坏链及代理意外/越界篡改评测脚本，但本地拥有相同用户权限的恶意进程仍可重写整条链与密封目录；更高保证场景需隔离沙箱或外部签名检查点。
- **结构去重边界**：Baker p-string + MOSS Winnowing 擅长识别 Type-1/Type-2 改名克隆与近距局部重写，不是形式化语义等价证明器（Type-4）；`--strict-near` 仅应在验证误杀率后启用。
- **`submitted` 标签来源**：由账本记录声明，而非独立发布系统的签名回执。

---

## 许可证与归属

本项目代码采用 [MIT License](LICENSE)。方法灵感来自 *Dream-RSI: Recursive Self-Improvement through Evolving Worlds*（arXiv:2609.14858，官方代码 `google-research/dream-rsi`，Apache-2.0）。本项目未包含任何来自 SimpleTES（AGPL-3.0）的任务文件。
