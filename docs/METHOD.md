# Method Specification (v0.3.0)

本文档记录 `dream-rsi-lite` v0.3.0 的统计决策、防篡改评测、结构代码去重、正交交叉、行为生态位归档与离线回放方法。

---

## 1. 候选级账本与合法动作边界

每个候选在账本中是一个带血缘与评估序列的节点：

- **缺失值保持缺失**：`unknown` / `null` 增益永远保留为 `null`，不伪造为 `0`，不增加平台计数，也不触发早停。
- **严格 prefix-only 信息边界**：重放一个世界时，新候选（`New`）仅在其所属 `round` 可揭示；有父节点的候选仅在父节点揭示后合法；已有候选的额外评估在对应 `evaluations[].round` 到达后可被 `Confirm`。控制器只能看到已揭示节点的数值证据、当前合法动作的结构元数据（`name`、`route_family_id`、`origin`、机制签名）以及历史平台状态与累计成本，禁止读取未揭示分数或事后 `submitted` 标签。
- **并发哈希链安全**：`append` 与 `eval` 均通过 `cas::append_record_locked` 获取 OS 级独占锁（`ledger.lock`），在单次内存缓冲序列化后原子 `write_all` + `sync_data`，确保多进程并发提交不破坏连续 `seq / prev_hash / record_hash`。

---

## 2. VA-t-SPRT 与随时有效 NIG 置信序列（`stats` / `triage`）

为支持随时偷看（anytime peeking）与小样本配对实验的严格误差控制，v0.3.0 在保留传统 Bonferroni Student-t 接口的同时，在 `triage` 与 `eval` 早停中使用 **Variance-Adaptive t-SPRT（VA-t-SPRT）** 联合 **Normal-Inverse-Gamma（NIG）随时有效置信序列（Confidence Sequence）**：

1. **确定性零假设锚点 `d0`**：
   - 若显式配置 `reject_below`，取 `d0 = reject_below`；
   - 否则若存在噪声模型，取 `d0 = min_gain - 1.5 * max(stdev, robust_sigma)`；
   - 无噪声模型时取 `d0 = min(0.0, min_gain - 1e-6)`；备择假设锚点为 `d1 = min_gain`。
2. **方差膨胀防线（Variance-Inflation Guard）**：
   - 噪声模型提供保守先验 `(cal_sigma = max(stdev, robust_sigma), cal_df = max(n_cal - 1, 1))`；
   - 当样本数 `n >= 2` 且观测样本方差 `s^2 = SSE / (n - 1) > 2.25 * cal_sigma^2`（即超过 `1.5×` 标定标准差的真实方差膨胀）时，丢弃先验（`nu_eff = 0, sig0 = 0`）回退至无偏经验方差；未触发膨胀时取保守尺度 `eff_cs = max(cal_sigma, s)`，防止正常小样本波动误触发先验崩塌。
3. **单边复合剖面似然比（LLR）与 NIG 置信序列半宽**：
   - 针对复合单边假设 `H_0: μ <= d0` vs `H_1: μ >= d1`，使用单边截断距离 `d0_pos = max(mean - d0, 0)`、`d1_neg = max(d1 - mean, 0)`，`SS_0 = SSE + n * d0_pos^2`、`SS_1 = SSE + n * d1_neg^2`（在 `[d0, d1]` 内与点对点一致，并在 `(-∞, +∞)` 上严格单调递增），自由度 `dof = nu_eff + n`（先验丢弃时取 `max(n - 1, 1)`），`prior_ss = nu_eff * eff_cs^2`：
     `LLR = 0.5 * dof * ln((prior_ss + SS_0) / (prior_ss + SS_1))`。
   - NIG 置信序列（默认 `c = 1.2, alpha = 0.05`）：令 `r_n = 1 + n * c^2`，`q_n = (sqrt(r_n) / alpha)^(2 / (nu_eff + n))`，半宽：
     `hw = sqrt(((nu_eff * sig0^2 + SSE) / n) * (q_n - 1) / (1 - q_n / r_n))`；极小自由度下若 NIG 半宽发散，`triage` 回落至序贯 Student-t 有限区间用于展示，避免输出 `[-inf, inf]`。
4. **合取晋升门限与决策**：
   - `B_hi = ln((1 - beta) / alpha)`，`B_lo = ln(beta / (1 - alpha))`（默认 `alpha = beta = 0.05`）。
   - `can_promote = (n >= min_promote_probes || has_intraprobe_crn_df)`，其中 `min_promote_probes = 2`，而单次评估若采用 `abba_interleaved` 且包含 `>= 4` 个 `case_deltas` 则获得探针内 CRN 自由度。
   - **Promote (`Gain`)**：要求同时满足 `can_promote && LLR >= B_hi && (mean - hw) > d0`；
   - **Reject (`NoGain`)**：`(n >= 2 || noise.is_some()) && (LLR <= B_lo || (mean + hw) < min_gain)`；
   - **Inconclusive**：否则保持不确定；在 `triage` 中按 `LLR` 降序排入 `confirm` 队列，达到 `max_confirmations + 1` 查看上限后强制 `park`。
5. **跨保真度微步 LCB 剪枝（Micro-Rung Futility Pruning）**：
   - 当评估携带 `fidelity_fraction < 1.0` 时，`triage` 按任务统计同时拥有 micro-rung 与 full-rung 数值样本的候选对，计算经验 Pearson 相关系数 `rho_rung` 与残差 `rmse`；
   - 仅当 `pairs >= 8 && rho_rung >= 0.75` 时才启用 LCB 无效剪枝（`micro_mean < d0 - 2 * sigma_micro` → `reject` 且 `micro_pruned = true`），否则保守放行进入完整 AB-BA 评测。

---

## 3. AB-BA 交错 CRN 评测与密封防篡改（`harness` / `cas`）

- **构建与评测锁分离**：并行工作树中 `build_cmd` 在锁外并发执行；实际硬件计时评测统一获取独占 `bench.lock` 串行化，避免多 worker 互抢 CPU/GPU 带宽污染延迟测量。
- **AB-BA 交错配对**：按 seed 索引交替执行 `AB`（偶数）与 `BA`（奇数）顺序（两阶段 `{phase}` 模式下显式交替 `baseline`/`candidate`），抵消单调温控降频或后台漂移，写入 `pairing: "abba_interleaved"`。
- **密封防篡改**：`init` 将 `protected_paths` 与 `evaluator_entrypoint` 哈希并复制到 `<state_dir>/sealed/`；`eval` 始终运行密封副本（解析 `{sealed_evaluator}` 或重写入口路径），并在跑前、跑后双向校验工作区文件 SHA-256。发现篡改时立即恢复干净副本、写入 `fail_class = "tampered_protected_path"` 链上记录并以退出码 `2` 中止。

---

## 4. 前缀锚定 CUSUM + EWMA 漂移检测（`drift`）

对每个具备 `artifact_hash` 或显式 `mechanism.signature` 且拥有 `>= 4` 条跨 `>= 2` 时间位点观测的分组：

1. **前缀基准估计**：取前 `m0 = clamp(ceil(N / 3), 2, 8)` 个观测，`mu_0 = median(prefix)`；确保正增益冻结冠军（如均值 `+5.0`）不会因对照 `noise.mean = 0` 而误报。
2. **尺度估计**：有噪声模型时取 `sigma_0 = max(stdev, robust_sigma)`；无噪声模型时取 `max(prefix_stdev, 1.4826 * MAD(prefix))`（不再使用过粗的单点 `noise_band` 截断导致 `+2σ` 持续偏移漏报）。
3. **双边表格 CUSUM + 时变 EWMA**：
   - 标准化残差 `z_t = (x_t - mu_0) / sigma_0`，递推 `C_t^+ = max(0, C_{t-1}^+ + z_t - k)`、`C_t^- = max(0, C_{t-1}^- - z_t - k)`（`k = 0.5, h = 4.6`），记录 `cusum_peak`；
   - EWMA `Z_t = λ x_t + (1 - λ) Z_{t-1}`（`λ = 0.25, L = 2.90`），精确时变标准差 `σ_{Z_t} = σ_0 * sqrt((λ / (2 - λ)) * (1 - (1 - λ)^{2t}))`，记录末态 `ewma_z = |Z_T - mu_0| / σ_{Z_T}` 与首次越界索引 `onset_index`。
4. **持久性分离**：
   - 若 `cusum_peak > 4.6` 或 `max_ewma_ratio > 2.90`：
     - `ewma_z > 1.5` → `DriftDetected`（`suggest_new_world = true`，建议新开 `world_id`）；
     - `ewma_z <= 1.5` → `TransientSpike`（`suggest_new_world = false`，说明中段瞬态突发已恢复，无需切割世界）；
   - 否则 → `Stable`。

---

## 5. Baker-Winnowing 结构 Diff 指纹与失败 Nogood（`diff_sketch` / `intake`）

除词法 Jaccard、描述 Dice、驼峰/前缀改名及 CJK 相邻 2-gram 通道外，`admit --diff` 与 `eval` 对统一 diff 提取 `DiffSketch`：

1. **Hunk 坐标与语言感知词法化**：解析每个 `@@ -base_start,base_len +new_start,new_len @@` 为 `HunkLocus`；仅对新增行（`+`）按文件扩展名剥离注释（`#` 或 `//` + `/* ... */`），区分常量字母表 `Σ`（关键字、运算符、基础类型、标准库/SIMD 内建及 `.` 后方法名）、参数字母表 `Π`（局部标识符）、数值字面量与字符串字面量，并提取全局 `global_defs` / `global_uses`。
2. **窗口局部 Baker p-string + MOSS 稳健 Winnowing**：
   - 滑窗提取 `k = 5`-gram（不足 8 token 的微补丁降级为 `k = 3`），在每个 k-gram 窗口内对 `Π` 参数按首次出现次序重编号为 `$P0, $P1, ...`，同时将数字/字符串归一化为 `$NUM/$STR` 得到结构骨架流 `winnow_skel`，保留字面量得到 `winnow_lit`；
   - 以窗口 `w = 4` 执行 MOSS 稳健 winnowing（平局取最右最小哈希）；当 `winnow_skel.len() > 128` 时额外计算 64 槽确定性 Ertl SuperMinHash (`smh64`)。
3. **IDF 样板降权**：当同任务已有 `>= 8` 个历史 sketch 时，对文档频率 `df/N > 0.25` 的常见样板指纹平滑降权至 `[0.05, 1.0]`。
4. **结构判定规则**：
   - 精确相同 `patch_sha256`（同 world）→ `Reject`；
   - **Type-2 改名代码克隆**：`new/combination/unknown` 起源且 `locus_overlap >= 0.50 && weighted_jaccard(skel) >= 0.88 && jaccard(lit) >= 0.88` → 硬拒绝 `Reject`（`diff_winnow_clone`）；
   - **未归因参数微调**：无 `parent_id` 且 `locus_overlap >= 0.50 && skel >= 0.85 && lit < 0.85` → 默认 `Review`（`diff_param_sweep`），提示以 `refine` 挂载父节点；
   - **同热点行不同算法**：即使 `locus_overlap == 1.0`，只要骨架不相似即放行 `Allow`；
   - **失败 Nogood**：收集显式 `failure_genealogy` 并对同族 `>= 3` 次失败且无确认高增益的路线族求 `winnow_skel` 交集派生 `NoiseFloorSaturated` nogood；非 `repair` 候选若包含率 `>= 0.80` 触发 `Review`（`--strict-near` 下 `Reject`）。

---

## 6. 双模式正交交叉发现（`crossover`）

为避免盲目拼接在互补输入分布上互斥的特化补丁，`discover_crossovers` 对同一 `(task_id, world_id)` 内未损坏且含 `diff_sketch` 的候选对执行四重结构滤波与双模式增益拆分：

1. **结构正交滤波**：
   - 若两者均声明 `base_artifact_hash`，必须一致；
   - **Khanna-Kunal-Pierce `diff3` 严格分离**：同文件任意两个 hunk 在基线行号上至少相隔 2 行未修改基线；
   - **Horwitz-Prins-Reps 全局 Def/Use 不交**：`(defs_A ∩ (defs_B ∪ uses_B)) ∪ (defs_B ∩ uses_A) == ∅`；
   - **骨架正交**：`sorted_jaccard(winnow_skel_A, winnow_skel_B) < 0.25`；
   - **负上位性排除**：跳过曾记录 `NegativeEpistasis` 的路线族对。
2. **`G_splice` vs `G_dispatch` 双模式判别**（优先使用 `>= 2` 共享 `regime_deltas`，次选等长 `case_deltas`，无向量时退回正标量均值）：
   - `G_splice = mean(d_A + d_B) - max(mean(d_A), mean(d_B))`（盲目机械拼接期望净增益）；
   - `G_dispatch = mean(max(d_A, d_B)) - max(mean(d_A), mean(d_B))`（按输入 regime 条件分派期望净增益）；
   - 阈值 `bar = max(noise_band, 0.25 * min_gain)`：
     - `G_splice >= bar && G_splice >= G_dispatch - 0.1` → `MechanicalSplice`，若提供 CAS 补丁则按基线行号排序并累计偏移量合成可直接应用的组合统一 diff；
     - 否则若 `G_dispatch >= bar` → `ConditionalDispatch`，**绝不合成盲目拼接补丁**，仅输出条件分派指导（例如 `(+8, -10)` 与 `(-10, +8)` 专精对的 `G_splice < 0` 而 `G_dispatch > 0`）。

---

## 7. 零嵌入 Niche-Elites 档案与反锚定简报（`archive` / `brief`）

- **4D 零嵌入行为描述符**：对每个数值候选计算 `[b1_locus, b2_regime_skew, b3_resource_rank, b4_occam_simplicity]`（分别对应代码位置秩、最差/最佳 regime 偏斜、资源消耗分位秩与 `diff_lines` 奥卡姆简洁度）。
- **Voronoi 生态位与 EB 收缩**：以 Empirical-Bayes 收缩均值 `mu_eb = (m * raw_mean + s * prior_mean) / (m + s)` 排序后，通过确定性最远点采样（最小半径 `0.15`）建立 `K = clamp(n / 6, 6, 12)` 个 Voronoi 生态位，每格保留 1 个 EB 冠军，同时维护最多 6 个非支配 **Pareto 垫脚石**（跨 `mu_eb`、`best_regime_delta`、`-diff_lines`、`-resource_cost`）及独立的锚定 `repair_pool`。
- **父母分配与 Propensity 记录**：
  - 生态位精英基础分采用稳健 `sigmoid(2 * (mu_eb - median) / max(MAD, sigma_noise))`，乘以腐烂生存风险衰减 `exp(-0.55 * consec_non_improving_children) / sqrt(1 + 0.35 * total_children)`；
  - 同步竞争虚拟 AB-MCTS `GEN` 探索臂（带未占据生态位奖励），多 worker 槽位**不放回**抽样父精英以保障并行多样性，并对所有臂施加 `epsilon = 0.10` 均匀保底，输出精确 `selection_propensity` 供下游 off-policy 诊断。
- **反锚定角色隔离简报（`brief --anti-anchor`）**：遵循官方 Dream-RSI §5.1 / Fig. 5 发现（处方性语义指导与全局失败墓地会压制多线程探索多样性），`explore` 角色仅暴露目标数值标杆与客观 `Intervention Touch Counts`，彻底隐藏全局淘汰签名表；`refine`/`repair`/`combination` 角色仅展示分配到的父节点、跨生态位灵感及最多 3 条直接失败兄弟节点，严格限制在 `< 4 KB`。

---

## 8. Anytime EB 回放、轮内/块置换负控制与 1-Step SNDR（`replay` / `backtest` / `dream`）

- **确认感知参考预算与并行惩罚**：`world_score = AUC - lambda * parallel_penalty`，参考预算纳入确认复测成本，并行惩罚按实际波次与轮次归一化；候选级提交漏检守门（`missed_submitted`）保持零容忍。
- **分层置换负控制（`permutation_mode`）**：
  - 当世界内包含 `>= 5` 个多候选轮次时，执行**轮内原子结果包置换**（`within_round`），整包置换 `(evaluations, submitted, rejected, fail_class)` 并保持轮次相对滞后，避免跨轮泄露时间趋势；
  - 对单 worker（`W = 1`）或低宽度轨迹自动切换为**滚动连续 4 尝试块置换**（`rolling_block_4`），避免单候选轮次退化为恒等置换导致恒得 `p = 1.0`。
- **Prequential 增益/成本 Z 统计量（`prequential_z`）**：对测试世界（或单世界全量轨迹）计算序贯增益/成本差异的标准化 `z` 值。
- **1-Step 短视 SNDR Off-Policy 诊断（`sndr_diagnostic`）**：当账本包含真实记录的 `selection_propensity` 时，结合留一法直接法（DM）与自归一化重要性采样（SNIPS）计算 1-step Self-Normalized Doubly Robust 估计，并强制检核有效样本量 `n_eff = (sum w)^2 / sum(w^2) >= max(15, 0.25 * n)` 才标记 `promotable = true`，同时固定附带 `"1-step myopic off-policy allocation diagnostic (not multi-generation rollout)"` 范围声明。

---

## 9. 成本口径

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

无头多代理驱动器会自动规范化不同提供商的缓存计费口径（例如 Claude/Anthropic 将 `input_tokens + cache_creation_input_tokens + cache_read_input_tokens` 求和写入 `input_tokens`，保证 `cache_read_input_tokens <= input_tokens` 恒成立）。
