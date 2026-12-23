use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::archive::SndrDiagnostic;
use crate::backtest::{
    compute_sndr_diagnostic, permutation_mode_for_records, permute_outcomes_within_round,
    split_worlds_chronologically,
};
use crate::chain::ledger_digest;
use crate::model::{stable_id, LedgerRecord};
use crate::replay::{
    evaluate_parametric_worlds, group_worlds, prequential_gain_per_cost_z_parametric,
    ParametricPolicy, ReplayConfig,
};
use crate::stats::{classify_evidence_sequential, NoiseModel};
use crate::triage::analyze_triage;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DreamConfig {
    pub train_fraction: f64,
    pub permutations: usize,
    pub seed: u64,
    pub fallback_width: usize,
    pub hard_max_width: usize,
    pub protocol_widen_min: usize,
}

impl Default for DreamConfig {
    fn default() -> Self {
        Self {
            train_fraction: 0.7,
            permutations: 100,
            seed: 42,
            fallback_width: 5,
            hard_max_width: 8,
            protocol_widen_min: 5,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DreamCandidateResult {
    pub policy: ParametricPolicy,
    pub train_score: Option<f64>,
    pub test_score: Option<f64>,
    pub test_delta_vs_fixed: Option<f64>,
    pub train_probes: usize,
    pub test_probes: usize,
    pub train_guard: Option<bool>,
    pub test_guard: Option<bool>,
    pub p_value: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NextRoundPlan {
    pub task_id: String,
    pub mode: String,
    pub confidence_tier: String,
    pub recommended_new_probes: usize,
    pub recommended_confirmations: usize,
    pub recommended_repair_slots: usize,
    pub recommended_beta: f64,
    pub plateau_rounds: usize,
    pub pending_confirmations: usize,
    pub recent_duplicate_rate: f64,
    pub protocol_diff: Option<String>,
    pub reason: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DreamReport {
    pub analysis_id: String,
    pub ledger_digest: String,
    pub validation_mode: String,
    pub train_worlds: usize,
    pub test_worlds: usize,
    pub fixed_baseline_train: Option<f64>,
    pub fixed_baseline_test: Option<f64>,
    pub selected_policy: ParametricPolicy,
    pub candidates: Vec<DreamCandidateResult>,
    pub next_round_plans: Vec<NextRoundPlan>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prequential_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub permutation_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sndr_diagnostic: Option<SndrDiagnostic>,
    pub warnings: Vec<String>,
}

/// Deterministic fixed full-width baseline policy used as the dream reference.
pub fn fixed_baseline_policy() -> ParametricPolicy {
    ParametricPolicy {
        name: "fixed".to_string(),
        plateau_narrow_after: usize::MAX,
        plateau_rest_after: None,
        narrow_cap: 1,
        max_confirmations: 0,
        max_confirm_per_batch: 0,
        use_confirmed_evidence: false,
        stop_after_plateau: None,
        protect_repair_slot: false,
        dedup_family_cooldown: false,
    }
}

/// Deterministic 12-policy search grid over plateau narrowing, optional rest,
/// narrow cap, and confirmed-no-gain family cooldown.
pub fn default_search_grid(max_confirmations: usize, has_noise: bool) -> Vec<ParametricPolicy> {
    let confirm_cap = if has_noise {
        max_confirmations.max(1)
    } else {
        0
    };
    let confirm_batch = if confirm_cap > 0 { 2 } else { 0 };
    let specs: [(usize, Option<usize>, usize, bool); 12] = [
        (2, None, 2, false),
        (2, None, 2, true),
        (2, Some(4), 2, false),
        (2, Some(4), 2, true),
        (2, None, 3, false),
        (2, Some(4), 3, false),
        (3, None, 2, false),
        (3, None, 2, true),
        (3, Some(4), 2, false),
        (3, Some(4), 2, true),
        (3, Some(5), 3, false),
        (3, Some(5), 3, true),
    ];
    specs
        .into_iter()
        .map(|(narrow_after, rest_after, narrow_cap, cooldown)| {
            let rest_label = rest_after
                .map(|value| format!("r{value}"))
                .unwrap_or_else(|| "rn".to_string());
            let cd_label = if cooldown { "cd1" } else { "cd0" };
            ParametricPolicy {
                name: format!("n{narrow_after}-{rest_label}-c{narrow_cap}-{cd_label}"),
                plateau_narrow_after: narrow_after,
                plateau_rest_after: rest_after,
                narrow_cap,
                max_confirmations: confirm_cap,
                max_confirm_per_batch: confirm_batch,
                use_confirmed_evidence: has_noise,
                stop_after_plateau: None,
                protect_repair_slot: true,
                dedup_family_cooldown: cooldown,
            }
        })
        .collect()
}

/// Offline dreaming over parametric exploration policies with chronological
/// holdout selection, within-world permutation control, and prefix-safe next
/// round planning.
pub fn run_dream(
    records: &[LedgerRecord],
    task_filter: Option<&str>,
    replay: &ReplayConfig,
    config: &DreamConfig,
) -> DreamReport {
    let filtered: Vec<LedgerRecord> = records
        .iter()
        .filter(|record| task_filter.is_none_or(|task| record.task_id == task))
        .cloned()
        .collect();
    let digest = ledger_digest(&filtered).unwrap_or_default();
    let mut warnings = Vec::new();
    let has_noise = replay.noise.is_some();
    match replay.noise.as_ref() {
        None => warnings.push(
            "no noise model supplied: dreaming runs without confirmation probes or confirmed-gain gating"
                .to_string(),
        ),
        Some(model) if model.confidence_tier == "low_confidence_proxy" => warnings.push(format!(
            "using low-confidence proxy noise model (method={}); treat confirmation decisions as provisional",
            model.calibration_method
        )),
        Some(_) => {}
    }

    let (train, test, train_worlds, test_worlds, split_warnings) =
        split_worlds_chronologically(&filtered, config.train_fraction);
    warnings.extend(split_warnings);

    let numeric_records = filtered
        .iter()
        .filter(|record| !record.deltas().is_empty())
        .count();
    let max_distinct_rounds = {
        let mut rounds_by_task: BTreeMap<&str, BTreeSet<u32>> = BTreeMap::new();
        for record in &filtered {
            rounds_by_task
                .entry(record.task_id.as_str())
                .or_default()
                .insert(record.round);
        }
        rounds_by_task
            .values()
            .map(BTreeSet::len)
            .max()
            .unwrap_or(0)
    };
    let is_cold_start = test_worlds == 0 && (max_distinct_rounds < 2 || numeric_records <= 3);

    let validation_mode = if test_worlds > 0 && !test.is_empty() {
        "chronological_holdout"
    } else if is_cold_start {
        warnings.push(format!(
            "cold start (records={}, numeric={}, rounds={}): policy grid search bypassed until >= 4 numeric records across >= 2 rounds exist; using safe cold-start exploration protocol",
            filtered.len(),
            numeric_records,
            max_distinct_rounds
        ));
        "cold_start"
    } else {
        warnings.push(
            "single world per task: selection is in-sample diagnostic only and cannot prove cross-day generalization"
                .to_string(),
        );
        "in_sample_only"
    };

    let train_grouped = group_worlds(&train);
    let test_grouped = group_worlds(&test);
    let full_grouped = group_worlds(&filtered);

    let fixed = fixed_baseline_policy();
    let fixed_train = evaluate_parametric_worlds(&fixed, &train_grouped, replay);
    let fixed_test = if validation_mode == "chronological_holdout" {
        Some(evaluate_parametric_worlds(&fixed, &test_grouped, replay))
    } else {
        None
    };

    let grid = default_search_grid(replay.max_confirmations_per_candidate, has_noise);
    let mut candidates = Vec::with_capacity(grid.len());
    for policy in &grid {
        let tr = evaluate_parametric_worlds(policy, &train_grouped, replay);
        let (test_score, test_delta_vs_fixed, test_probes, test_guard) =
            if let Some(ref fx_te) = fixed_test {
                let te = evaluate_parametric_worlds(policy, &test_grouped, replay);
                let delta = te.score.zip(fx_te.score).map(|(score, base)| score - base);
                (te.score, delta, te.probes, te.eligible_by_submission)
            } else {
                (None, None, 0, None)
            };
        candidates.push(DreamCandidateResult {
            policy: policy.clone(),
            train_score: tr.score,
            test_score,
            test_delta_vs_fixed,
            train_probes: tr.probes,
            test_probes,
            train_guard: tr.eligible_by_submission,
            test_guard,
            p_value: None,
        });
    }

    // Rank strictly on train worlds (passing submission guard, highest score,
    // tie-broken by fewer probes). Never peek at test worlds to select.
    // During cold start, bypass grid selection completely so tiny 1-round / <=3-record
    // histories do not fabricate a p=1.0 policy. Outside cold start, only override `fixed`
    // when the best grid policy strictly beats `fixed` on score or saves probes at equal score.
    let mut selected_idx = None;
    if !is_cold_start {
        let mut eligible_indices: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|(_, item)| item.train_guard != Some(false) && item.train_score.is_some())
            .map(|(index, _)| index)
            .collect();
        eligible_indices.sort_by(|left, right| {
            let a = &candidates[*left];
            let b = &candidates[*right];
            b.train_guard
                .cmp(&a.train_guard)
                .then_with(|| {
                    b.train_score
                        .unwrap_or(f64::NEG_INFINITY)
                        .total_cmp(&a.train_score.unwrap_or(f64::NEG_INFINITY))
                })
                .then_with(|| a.train_probes.cmp(&b.train_probes))
                .then_with(|| a.policy.name.cmp(&b.policy.name))
        });
        if let Some(best) = eligible_indices.first().copied() {
            let best_item = &candidates[best];
            let improves_over_fixed = match (best_item.train_score, fixed_train.score) {
                (Some(bs), Some(fs)) => {
                    bs > fs + 1e-9
                        || ((bs - fs).abs() <= 1e-9 && best_item.train_probes < fixed_train.probes)
                }
                (Some(_), None) => true,
                _ => false,
            };
            if improves_over_fixed {
                selected_idx = Some(best);
            } else {
                warnings.push(
                    "no parametric policy improved over fixed baseline on train; keeping fixed baseline"
                        .to_string(),
                );
            }
        } else {
            warnings.push(
                "no candidate policy passed submission guard with a finite score on train; falling back to fixed baseline"
                    .to_string(),
            );
        }
    }

    let selected_policy = selected_idx
        .map(|index| candidates[index].policy.clone())
        .unwrap_or_else(fixed_baseline_policy);

    // Within-world label permutation negative control for the selected policy.
    let mut selected_p_value = None;
    if let Some(best_index) = selected_idx {
        let perms = config.permutations.max(1);
        let p_value = selected_permutation_pvalue(
            &filtered,
            &full_grouped,
            &selected_policy,
            &fixed,
            replay,
            perms,
            config.seed,
        );
        selected_p_value = p_value;
        candidates[best_index].p_value = p_value;
        if let Some(p) = p_value {
            if p > 0.05 {
                warnings.push(format!(
                    "selected policy does not beat within-world permutation null at alpha=0.05 (p={p:.4})"
                ));
            }
        }
    }
    let plan_is_validated =
        validation_mode == "chronological_holdout" && selected_p_value.is_some_and(|p| p <= 0.05);

    // Sort output table by train_score descending for readability (keep track of
    // selected_policy separately so callers always know which won).
    candidates.sort_by(|left, right| {
        (right.train_guard != Some(false))
            .cmp(&(left.train_guard != Some(false)))
            .then_with(|| {
                right
                    .train_score
                    .unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&left.train_score.unwrap_or(f64::NEG_INFINITY))
            })
            .then_with(|| left.train_probes.cmp(&right.train_probes))
    });

    let mut tasks: BTreeSet<&str> = filtered
        .iter()
        .map(|record| record.task_id.as_str())
        .collect();
    if let Some(task) = task_filter {
        tasks.retain(|item| *item == task);
    }
    let next_round_plans = tasks
        .into_iter()
        .map(|task_id| {
            let mut plan = plan_next_round_for_task(
                &filtered,
                task_id,
                &selected_policy,
                replay.min_gain,
                replay.max_confirmations_per_candidate,
                replay.noise.as_ref(),
                config,
                is_cold_start,
            );
            if plan_is_validated {
                plan.confidence_tier = "validated".to_string();
                plan.protocol_diff = None;
            }
            plan
        })
        .collect();

    let permutation_mode = permutation_mode_for_records(&filtered);
    let prequential_z = if validation_mode == "chronological_holdout" {
        prequential_gain_per_cost_z_parametric(&test_grouped, &selected_policy, replay)
    } else {
        prequential_gain_per_cost_z_parametric(&full_grouped, &selected_policy, replay)
    };
    let sndr_diagnostic = compute_sndr_diagnostic(&filtered, replay, config.seed);

    let analysis_id = stable_id(
        "dream",
        &[
            &digest,
            &config.train_fraction.to_string(),
            &config.permutations.to_string(),
            &config.seed.to_string(),
        ],
    );

    DreamReport {
        analysis_id,
        ledger_digest: digest,
        validation_mode: validation_mode.to_string(),
        train_worlds,
        test_worlds,
        fixed_baseline_train: fixed_train.score,
        fixed_baseline_test: fixed_test.and_then(|report| report.score),
        selected_policy,
        candidates,
        next_round_plans,
        prequential_z,
        permutation_mode,
        sndr_diagnostic,
        warnings,
    }
}

fn selected_permutation_pvalue(
    records: &[LedgerRecord],
    full_grouped: &[Vec<&LedgerRecord>],
    selected: &ParametricPolicy,
    fixed: &ParametricPolicy,
    replay: &ReplayConfig,
    permutations: usize,
    seed: u64,
) -> Option<f64> {
    let real_sel = evaluate_parametric_worlds(selected, full_grouped, replay).score?;
    let real_fix = evaluate_parametric_worlds(fixed, full_grouped, replay).score?;
    let real_adv = real_sel - real_fix;

    let mut extreme = 0usize;
    let mut valid = 0usize;
    for iteration in 0..permutations {
        let mutated =
            permute_outcomes_within_round(records, seed.wrapping_add(iteration as u64 + 1));
        let grouped = group_worlds(&mutated);
        let Some(sel) = evaluate_parametric_worlds(selected, &grouped, replay).score else {
            continue;
        };
        let Some(fx) = evaluate_parametric_worlds(fixed, &grouped, replay).score else {
            continue;
        };
        valid += 1;
        if sel - fx >= real_adv {
            extreme += 1;
        }
    }
    (valid > 0).then(|| (extreme as f64 + 1.0) / (valid as f64 + 1.0))
}

/// Prefix-safe next-round grid planner modeled after Dream-RSI `plan_grid`.
#[allow(clippy::too_many_arguments)]
pub fn plan_next_round_for_task(
    records: &[LedgerRecord],
    task_id: &str,
    policy: &ParametricPolicy,
    min_gain: f64,
    max_confirmations: usize,
    noise: Option<&NoiseModel>,
    config: &DreamConfig,
    cold_start: bool,
) -> NextRoundPlan {
    let planned_looks = max_confirmations.saturating_add(1).max(1);
    let task_records: Vec<&LedgerRecord> = records
        .iter()
        .filter(|record| record.task_id == task_id)
        .collect();
    let task_numeric = task_records
        .iter()
        .filter(|record| !record.deltas().is_empty())
        .count();
    let mut by_round: BTreeMap<u32, Vec<&LedgerRecord>> = BTreeMap::new();
    for record in &task_records {
        by_round.entry(record.round).or_default().push(*record);
    }

    let mut plateau_rounds = 0usize;
    for round_records in by_round.values().rev() {
        let improved = round_records.iter().any(|record| {
            let deltas = record.deltas();
            if deltas.is_empty() {
                return false;
            }
            if noise.is_some() {
                classify_evidence_sequential(&deltas, min_gain, noise, planned_looks)
                    .is_confirmed_gain()
            } else {
                let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
                mean >= min_gain
            }
        });
        if improved {
            break;
        }
        plateau_rounds += 1;
    }

    // Recent duplicate rate over the last 3 recorded rounds.
    let recent_records: Vec<&LedgerRecord> = by_round
        .values()
        .rev()
        .take(3)
        .flat_map(|rows| rows.iter().copied())
        .collect();
    let mut sig_total = 0usize;
    let mut sig_unique = BTreeSet::new();
    for record in &recent_records {
        if let Some(sig) = record.mechanism.normalized_signature(&record.name) {
            sig_total += 1;
            sig_unique.insert(sig);
        }
    }
    let recent_duplicate_rate = if sig_total == 0 {
        0.0
    } else {
        sig_total.saturating_sub(sig_unique.len()) as f64 / sig_total as f64
    };

    let triage = analyze_triage(
        records,
        Some(task_id),
        None,
        min_gain,
        max_confirmations,
        noise,
    );
    let pending_confirmations = triage.summary.confirm;
    let repairable = triage.summary.repair;

    let hard_max = config.hard_max_width.max(1);
    let fallback = config.fallback_width.max(1).min(hard_max);

    if cold_start {
        let mode = if noise.is_none() {
            "cold_start_calibrate"
        } else {
            "cold_start_explore"
        };
        let recommended_confirmations = if noise.is_none() {
            1
        } else {
            pending_confirmations.min(2)
        };
        let recommended_repair_slots = usize::from(repairable > 0);
        let reason = format!(
            "cold start ({task_numeric} numeric record(s) across {} round(s)): run {fallback} diverse initial probes and collect >= 3 paired baseline replicates for `dream-rsi calibrate` before trusting policy narrowing; pending_confirm={pending_confirmations}; repairable={repairable}",
            by_round.len()
        );
        return NextRoundPlan {
            task_id: task_id.to_string(),
            mode: mode.to_string(),
            confidence_tier: "cold_start_protocol".to_string(),
            recommended_new_probes: fallback,
            recommended_confirmations,
            recommended_repair_slots,
            recommended_beta: 1.0,
            plateau_rounds,
            pending_confirmations,
            recent_duplicate_rate,
            protocol_diff: None,
            reason,
        };
    }

    let (mode, recommended_new_probes, base_beta, mode_note) = if policy
        .plateau_rest_after
        .is_some_and(|rest_at| plateau_rounds == rest_at)
    {
        (
            "rest",
            0,
            0.25,
            format!("plateau reached rest trigger ({plateau_rounds} rounds)"),
        )
    } else if policy
        .plateau_rest_after
        .is_some_and(|rest_at| plateau_rounds > rest_at)
    {
        (
            "widen",
            fallback.saturating_add(2).min(hard_max),
            0.75,
            format!("post-rest widen after {plateau_rounds} plateau rounds"),
        )
    } else if plateau_rounds >= policy.plateau_narrow_after {
        (
            "narrow",
            policy.narrow_cap.max(1).min(hard_max),
            0.45,
            format!(
                "plateau {plateau_rounds} >= narrow threshold {}",
                policy.plateau_narrow_after
            ),
        )
    } else {
        (
            "exploit",
            fallback,
            0.60,
            format!("recent qualifying gain within {plateau_rounds} round(s)"),
        )
    };

    let mut recommended_beta = base_beta;
    let mut dup_adj = 0.0_f64;
    if recent_duplicate_rate >= 0.4 && mode != "rest" {
        dup_adj = -0.1_f64;
        recommended_beta = (recommended_beta + dup_adj).max(0.0);
    } else if plateau_rounds >= 2 && mode == "widen" {
        dup_adj = 0.1_f64;
        recommended_beta = (recommended_beta + dup_adj).min(1.0);
    }

    let protocol_diff = if mode == "narrow"
        && (plateau_rounds >= 4 || recommended_new_probes < config.protocol_widen_min)
    {
        Some(format!(
            "advisory mode=narrow (new_probes={recommended_new_probes}) differs from default post-stop widen rule (>= {} probes); keep current protocol when statistical evidence is weak",
            config.protocol_widen_min
        ))
    } else {
        None
    };

    let recommended_confirmations = pending_confirmations.min(2);
    let recommended_repair_slots = usize::from(repairable > 0);
    let evidence_basis = match noise {
        None => "point_mean>=min_gain (uncalibrated)",
        Some(model) if model.confidence_tier == "low_confidence_proxy" => {
            "confirmed_gain (low_confidence_proxy)"
        }
        Some(_) => "confirmed_gain",
    };
    let reason = format!(
        "{mode_note}; beta={recommended_beta:.2} ({mode} base {base_beta:.2}, adj={dup_adj:+.2}); basis={evidence_basis}; pending_confirm={pending_confirmations}; repairable={repairable}; recent_dup_rate={:.1}%",
        recent_duplicate_rate * 100.0
    );

    NextRoundPlan {
        task_id: task_id.to_string(),
        mode: mode.to_string(),
        confidence_tier: "advisory_only".to_string(),
        recommended_new_probes,
        recommended_confirmations,
        recommended_repair_slots,
        recommended_beta,
        plateau_rounds,
        pending_confirmations,
        recent_duplicate_rate,
        protocol_diff,
        reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, EvaluationRecord};

    fn world_record(
        id: &str,
        world: &str,
        day: i64,
        round: u32,
        ordinal: u32,
        delta: f64,
        submitted: bool,
    ) -> LedgerRecord {
        let mut record = current_test_record(id, id);
        record.task_id = "task-a".to_string();
        record.world_id = world.to_string();
        record.day_index = Some(day);
        record.round = round;
        record.ordinal = ordinal;
        record.submitted = submitted;
        record.evaluations = vec![EvaluationRecord {
            id: format!("{id}:e0"),
            seed: Some("s0".to_string()),
            round: Some(round),
            day_index: Some(day),
            delta: Some(delta),
            ..EvaluationRecord::default()
        }];
        record
    }

    #[test]
    fn single_world_reports_in_sample_only_and_emits_plan() {
        let records = vec![
            world_record("a1", "w1", 1, 1, 0, 5.0, true),
            world_record("a2", "w1", 1, 2, 0, 0.2, false),
            world_record("a3", "w1", 1, 3, 0, 0.1, false),
            world_record("a4", "w1", 1, 4, 0, 0.0, false),
        ];
        let report = run_dream(
            &records,
            None,
            &ReplayConfig::default(),
            &DreamConfig {
                permutations: 10,
                ..DreamConfig::default()
            },
        );
        assert_eq!(report.validation_mode, "in_sample_only");
        assert!(report
            .warnings
            .iter()
            .any(|warning| warning.contains("in-sample diagnostic only")));
        assert_eq!(report.next_round_plans.len(), 1);
        assert!(report.candidates.len() == 12);
    }

    #[test]
    fn multi_world_uses_chronological_holdout() {
        let records = vec![
            world_record("d1-1", "w1", 1, 1, 0, 5.0, true),
            world_record("d1-2", "w1", 1, 2, 0, 0.1, false),
            world_record("d1-3", "w1", 1, 3, 0, 0.1, false),
            world_record("d2-1", "w2", 2, 1, 0, 4.0, true),
            world_record("d2-2", "w2", 2, 2, 0, 0.0, false),
            world_record("d3-1", "w3", 3, 1, 0, 6.0, true),
            world_record("d3-2", "w3", 3, 2, 0, 0.1, false),
        ];
        let report = run_dream(
            &records,
            None,
            &ReplayConfig::default(),
            &DreamConfig {
                train_fraction: 0.7,
                permutations: 10,
                ..DreamConfig::default()
            },
        );
        assert_eq!(report.validation_mode, "chronological_holdout");
        assert_eq!(report.train_worlds, 2);
        assert_eq!(report.test_worlds, 1);
        assert!(report
            .candidates
            .iter()
            .all(|item| item.test_score.is_some()));
        assert_eq!(report.permutation_mode.as_deref(), Some("rolling_block_4"));
        assert!(report.prequential_z.is_some());
        assert!(report.sndr_diagnostic.is_none());
    }

    #[test]
    fn dream_populates_sndr_diagnostic_when_selection_propensity_is_logged() {
        let mut records = Vec::new();
        for i in 1..=20u32 {
            let mut rec = world_record(
                &format!("p-{i}"),
                "w1",
                1,
                i,
                0,
                if i == 1 {
                    6.0
                } else {
                    1.0 + (i % 3) as f64 * 0.5
                },
                i == 1,
            );
            rec.selection_propensity = Some(0.5);
            if i > 1 {
                rec.parent_id = Some("p-1".to_string());
            }
            records.push(rec);
        }
        let report = run_dream(
            &records,
            None,
            &ReplayConfig::default(),
            &DreamConfig {
                permutations: 10,
                ..DreamConfig::default()
            },
        );
        let sndr = report
            .sndr_diagnostic
            .expect("sndr_diagnostic must be populated when selection_propensity is present");
        assert_eq!(sndr.logged_samples, 20);
        assert_eq!(sndr.scope_label, crate::archive::SNDR_SCOPE_LABEL);
    }

    #[test]
    fn three_round1_records_trigger_cold_start_protocol_instead_of_bogus_p1_policy() {
        let records = vec![
            world_record("r1-a", "w1", 1, 1, 0, 1.2, false),
            world_record("r1-b", "w1", 1, 1, 1, -0.4, true),
            world_record("r1-c", "w1", 1, 1, 2, 0.3, false),
        ];
        let report = run_dream(
            &records,
            None,
            &ReplayConfig::default(),
            &DreamConfig {
                permutations: 10,
                ..DreamConfig::default()
            },
        );
        assert_eq!(report.validation_mode, "cold_start");
        assert_eq!(report.selected_policy.name, "fixed");
        assert!(report.candidates.iter().all(|c| c.p_value.is_none()));
        assert_eq!(report.next_round_plans.len(), 1);
        let plan = &report.next_round_plans[0];
        assert_eq!(plan.mode, "cold_start_calibrate");
        assert_eq!(plan.confidence_tier, "cold_start_protocol");
        assert_eq!(plan.recommended_beta, 1.0);
    }
}
