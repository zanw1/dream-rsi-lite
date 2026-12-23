use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::chain::ledger_digest;
use crate::model::{EvaluationRecord, LedgerRecord};
use crate::replay::{replay_all, PolicyKind, PolicyReport, ReplayConfig};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BacktestConfig {
    pub train_fraction: f64,
    pub permutations: usize,
    pub seed: u64,
}

impl Default for BacktestConfig {
    fn default() -> Self {
        Self {
            train_fraction: 0.7,
            permutations: 100,
            seed: 42,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BacktestReport {
    pub analysis_id: String,
    pub ledger_digest: String,
    pub design: String,
    pub train_worlds: usize,
    pub test_worlds: usize,
    pub permutations: Vec<PermutationResult>,
    pub time_split: Option<TimeSplitResult>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TimeSplitResult {
    pub policy_selected_on_train: PolicyKind,
    pub train_metrics: Vec<PolicyMetric>,
    pub test_metrics: Vec<PolicyMetric>,
    pub test_delta_vs_fixed: Option<f64>,
    pub submission_guard_on_test: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PolicyMetric {
    pub policy: PolicyKind,
    pub score: Option<f64>,
    pub scored_worlds: usize,
    pub probes: usize,
    pub cost_units: f64,
    pub missed_submitted: usize,
    pub eligible_by_submission: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PermutationResult {
    pub policy: PolicyKind,
    pub real_advantage_vs_fixed: Option<f64>,
    pub null_mean: Option<f64>,
    pub null_p95: Option<f64>,
    pub p_value: Option<f64>,
    pub p_value_holm: Option<f64>,
    pub valid_permutations: usize,
}

/// Run chronological policy selection and a block permutation negative control.
pub fn run_backtest(
    records: &[LedgerRecord],
    replay: &ReplayConfig,
    config: &BacktestConfig,
) -> BacktestReport {
    let mut warnings = Vec::new();
    let (train, test, train_worlds, test_worlds, split_warnings) =
        split_worlds_chronologically(records, config.train_fraction);
    warnings.extend(split_warnings);

    let time_split = if train.is_empty() || test.is_empty() {
        warnings.push(
            "chronological holdout unavailable: at least two worlds per task are required"
                .to_string(),
        );
        None
    } else {
        let train_report = replay_all(&train, replay);
        let test_report = replay_all(&test, replay);
        choose_on_train(&train_report, &test_report, &mut warnings)
    };

    let permutations =
        permutation_control(records, replay, config.permutations.max(1), config.seed);
    let analysis_id = crate::model::stable_id(
        "analysis",
        &[
            &ledger_digest(records).unwrap_or_default(),
            &config.train_fraction.to_string(),
            &config.permutations.to_string(),
            &config.seed.to_string(),
        ],
    );

    BacktestReport {
        analysis_id,
        ledger_digest: ledger_digest(records).unwrap_or_default(),
        design: "chronological_holdout_plus_within_world_label_permutation".to_string(),
        train_worlds,
        test_worlds,
        permutations,
        time_split,
        warnings,
    }
}

fn choose_on_train(
    train: &crate::replay::ReplayReport,
    test: &crate::replay::ReplayReport,
    warnings: &mut Vec<String>,
) -> Option<TimeSplitResult> {
    let mut candidates: Vec<&PolicyReport> = train
        .policies
        .iter()
        .filter(|policy| policy.eligible_by_submission != Some(false))
        .filter(|policy| policy.score.is_some())
        .collect();
    if candidates.is_empty() {
        warnings
            .push("no train policy has a finite score and passing submission guard".to_string());
        return None;
    }
    candidates.sort_by(|left, right| {
        right
            .eligible_by_submission
            .cmp(&left.eligible_by_submission)
            .then_with(|| {
                right
                    .score
                    .unwrap_or(f64::MIN)
                    .total_cmp(&left.score.unwrap_or(f64::MIN))
            })
            .then_with(|| left.policy.name().cmp(right.policy.name()))
    });
    let selected = candidates[0].policy;
    let selected_test = test
        .policies
        .iter()
        .find(|policy| policy.policy == selected)?;
    let fixed_test = test
        .policies
        .iter()
        .find(|policy| policy.policy == PolicyKind::Fixed);
    let test_delta = selected_test
        .score
        .zip(fixed_test.and_then(|policy| policy.score))
        .map(|(selected, fixed)| selected - fixed);
    Some(TimeSplitResult {
        policy_selected_on_train: selected,
        train_metrics: train.policies.iter().map(policy_metric).collect(),
        test_metrics: test.policies.iter().map(policy_metric).collect(),
        test_delta_vs_fixed: test_delta,
        submission_guard_on_test: selected_test.eligible_by_submission,
    })
}

fn policy_metric(policy: &PolicyReport) -> PolicyMetric {
    PolicyMetric {
        policy: policy.policy,
        score: policy.score,
        scored_worlds: policy.scored_worlds,
        probes: policy.probes,
        cost_units: policy.cost_units,
        missed_submitted: policy.missed_submitted.len(),
        eligible_by_submission: policy.eligible_by_submission,
    }
}

fn permutation_control(
    records: &[LedgerRecord],
    replay: &ReplayConfig,
    permutations: usize,
    seed: u64,
) -> Vec<PermutationResult> {
    let real = replay_all(records, replay);
    let Some(real_fixed) = score_of(&real, PolicyKind::Fixed) else {
        return Vec::new();
    };
    let mut null_advantages: BTreeMap<PolicyKind, Vec<f64>> = BTreeMap::new();
    for permutation in 0..permutations {
        let mutated = permute_outcomes(records, seed.wrapping_add(permutation as u64 + 1));
        let report = replay_all(&mutated, replay);
        let Some(fixed) = score_of(&report, PolicyKind::Fixed) else {
            continue;
        };
        for policy in PolicyKind::ALL {
            if policy == PolicyKind::Fixed {
                continue;
            }
            if let Some(score) = score_of(&report, policy) {
                null_advantages
                    .entry(policy)
                    .or_default()
                    .push(score - fixed);
            }
        }
    }

    let mut results: Vec<PermutationResult> = PolicyKind::ALL
        .into_iter()
        .filter(|policy| *policy != PolicyKind::Fixed)
        .map(|policy| {
            let real_advantage = score_of(&real, policy).map(|score| score - real_fixed);
            let values = null_advantages.remove(&policy).unwrap_or_default();
            let mut sorted = values.clone();
            sorted.sort_by(f64::total_cmp);
            let null_mean =
                (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64);
            let null_p95 = quantile(&sorted, 0.95);
            let p_value = real_advantage.map(|real| {
                let extreme = values.iter().filter(|value| **value >= real).count();
                (extreme as f64 + 1.0) / (values.len() as f64 + 1.0)
            });
            PermutationResult {
                policy,
                real_advantage_vs_fixed: real_advantage,
                null_mean,
                null_p95,
                p_value,
                p_value_holm: None,
                valid_permutations: values.len(),
            }
        })
        .collect();
    apply_holm_adjustment(&mut results);
    results
}

fn apply_holm_adjustment(results: &mut [PermutationResult]) {
    let mut ranked: Vec<(usize, f64)> = results
        .iter()
        .enumerate()
        .filter_map(|(index, result)| result.p_value.map(|value| (index, value)))
        .collect();
    ranked.sort_by(|left, right| left.1.total_cmp(&right.1));
    let total = ranked.len();
    let mut running_max = 0.0_f64;
    for (rank, (index, p_value)) in ranked.into_iter().enumerate() {
        let adjusted = (p_value * (total - rank) as f64).min(1.0).max(running_max);
        running_max = adjusted;
        results[index].p_value_holm = Some(adjusted);
    }
}

fn score_of(report: &crate::replay::ReplayReport, policy: PolicyKind) -> Option<f64> {
    report
        .policies
        .iter()
        .find(|entry| entry.policy == policy)
        .and_then(|entry| entry.score)
}

fn quantile(sorted: &[f64], probability: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let index = ((sorted.len() - 1) as f64 * probability.clamp(0.0, 1.0)).ceil() as usize;
    sorted.get(index).copied()
}

/// Split worlds per task by earliest day/round and keep later worlds untouched.
pub(crate) fn split_worlds_chronologically(
    records: &[LedgerRecord],
    train_fraction: f64,
) -> (
    Vec<LedgerRecord>,
    Vec<LedgerRecord>,
    usize,
    usize,
    Vec<String>,
) {
    let fraction = train_fraction.clamp(0.01, 0.99);
    let mut by_task: BTreeMap<String, BTreeMap<String, Vec<LedgerRecord>>> = BTreeMap::new();
    for record in records {
        by_task
            .entry(record.task_id.clone())
            .or_default()
            .entry(record.world_id.clone())
            .or_default()
            .push(record.clone());
    }
    let mut train = Vec::new();
    let mut test = Vec::new();
    let mut train_worlds = 0;
    let mut test_worlds = 0;
    let mut warnings = Vec::new();
    let mut missing_day_tasks = Vec::new();
    let mut single_world_tasks = Vec::new();
    for (task_id, worlds) in by_task {
        let mut ordered: Vec<(WorldOrder, String, Vec<LedgerRecord>)> = worlds
            .into_iter()
            .map(|(world_id, world_records)| (world_order(&world_records), world_id, world_records))
            .collect();
        ordered.sort_by(|left, right| left.0.cmp(&right.0).then_with(|| left.1.cmp(&right.1)));
        if ordered.iter().any(|(order, _, _)| order.missing_day) {
            missing_day_tasks.push(task_id.clone());
        }
        if ordered.len() == 1 {
            single_world_tasks.push(task_id.clone());
            train.extend(ordered.remove(0).2);
            train_worlds += 1;
            continue;
        }
        let train_count = ((ordered.len() as f64 * fraction).floor() as usize)
            .max(1)
            .min(ordered.len() - 1);
        for (index, (_, _, world_records)) in ordered.into_iter().enumerate() {
            if index < train_count {
                train.extend(world_records);
                train_worlds += 1;
            } else {
                test.extend(world_records);
                test_worlds += 1;
            }
        }
    }
    if !missing_day_tasks.is_empty() {
        let sample = format_task_sample(&missing_day_tasks);
        warnings.push(format!(
            "{} task(s) lack day_index ({sample}); chronological order falls back to round and world_id",
            missing_day_tasks.len()
        ));
    }
    if !single_world_tasks.is_empty() {
        let sample = format_task_sample(&single_world_tasks);
        warnings.push(format!(
            "{} task(s) have only one world ({sample}); excluded from test holdout",
            single_world_tasks.len()
        ));
    }
    (train, test, train_worlds, test_worlds, warnings)
}

fn format_task_sample(tasks: &[String]) -> String {
    const LIMIT: usize = 5;
    if tasks.len() <= LIMIT {
        tasks.join(", ")
    } else {
        format!(
            "{}, +{} more",
            tasks[..LIMIT].join(", "),
            tasks.len() - LIMIT
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct WorldOrder {
    missing_day: bool,
    day: i64,
    round: u32,
}

fn world_order(records: &[LedgerRecord]) -> WorldOrder {
    let days: Vec<i64> = records
        .iter()
        .flat_map(|record| {
            std::iter::once(record.day_index).chain(
                record
                    .evaluations
                    .iter()
                    .map(|evaluation| evaluation.day_index),
            )
        })
        .flatten()
        .collect();
    let day = days.iter().copied().min().unwrap_or(0);
    let round = records.iter().map(|record| record.round).min().unwrap_or(0);
    WorldOrder {
        missing_day: days.is_empty(),
        day,
        round,
    }
}

pub(crate) fn permute_outcomes(records: &[LedgerRecord], seed: u64) -> Vec<LedgerRecord> {
    let mut output = records.to_vec();
    let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (index, record) in output.iter().enumerate() {
        groups
            .entry((record.task_id.clone(), record.world_id.clone()))
            .or_default()
            .push(index);
    }
    let mut rng = XorShift64::new(seed);
    for indices in groups.values() {
        let mut deltas = Vec::new();
        for index in indices {
            for evaluation in &output[*index].evaluations {
                deltas.push(evaluation.resolved_delta());
            }
        }
        rng.shuffle(&mut deltas);
        let mut cursor = 0;
        for index in indices {
            for evaluation in &mut output[*index].evaluations {
                let delta = deltas[cursor];
                cursor += 1;
                *evaluation = EvaluationRecord {
                    delta,
                    value: None,
                    baseline_value: None,
                    ..evaluation.clone()
                };
            }
        }
        let mut submitted: Vec<bool> = indices
            .iter()
            .map(|index| output[*index].submitted)
            .collect();
        rng.shuffle(&mut submitted);
        for (position, index) in indices.iter().enumerate() {
            output[*index].submitted = submitted[position];
        }
    }
    output
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    fn next(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }

    fn shuffle<T>(&mut self, values: &mut [T]) {
        for index in (1..values.len()).rev() {
            let swap_with = (self.next() as usize) % (index + 1);
            values.swap(index, swap_with);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, Origin};

    fn record(id: &str, day: i64, delta: f64, submitted: bool) -> LedgerRecord {
        let mut record = current_test_record(id, id);
        record.task_id = "task".to_string();
        record.world_id = format!("world-{day}");
        record.day_index = Some(day);
        record.origin = Origin::New;
        record.submitted = submitted;
        record.evaluations[0].delta = Some(delta);
        record.evaluations[0].day_index = Some(day);
        record
    }

    #[test]
    fn chronological_split_keeps_later_world_for_test() {
        let records = vec![
            record("a", 1, 1.0, false),
            record("b", 2, 2.0, false),
            record("c", 3, 3.0, true),
            record("d", 4, 4.0, true),
        ];
        let (train, test, train_worlds, test_worlds, _) =
            split_worlds_chronologically(&records, 0.5);
        assert_eq!(train_worlds, 2);
        assert_eq!(test_worlds, 2);
        assert_eq!(train.last().unwrap().day_index, Some(2));
        assert_eq!(test.first().unwrap().day_index, Some(3));
    }

    #[test]
    fn permutation_is_deterministic_and_preserves_counts() {
        let records = vec![
            record("a", 1, 1.0, false),
            record("b", 1, 2.0, true),
            record("c", 1, 3.0, false),
        ];
        let left = permute_outcomes(&records, 42);
        let right = permute_outcomes(&records, 42);
        assert_eq!(left, right);
        let mut left_values: Vec<_> = left
            .iter()
            .flat_map(|record| {
                record
                    .evaluations
                    .iter()
                    .filter_map(EvaluationRecord::resolved_delta)
            })
            .collect();
        let mut original: Vec<_> = records.iter().flat_map(|record| record.deltas()).collect();
        left_values.sort_by(f64::total_cmp);
        original.sort_by(f64::total_cmp);
        assert_eq!(left_values, original);
        assert_eq!(
            left.iter().filter(|record| record.submitted).count(),
            records.iter().filter(|record| record.submitted).count()
        );
    }
}
