use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::chain::{verify_chain, ChainStatus};
use crate::model::{validate_parent_links, LedgerRecord, MechanismProvenance};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskFreshness {
    pub task_id: String,
    pub candidates: usize,
    pub min_round: u32,
    pub max_round: u32,
    pub known_deltas: usize,
    pub submitted_candidates: usize,
    pub lag_behind_expected: Option<u32>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AuditReport {
    pub chain_status: ChainStatus,
    pub chain_tip: Option<String>,
    pub chain_errors: usize,
    pub candidates: usize,
    pub tasks: usize,
    pub worlds: usize,
    pub recorded_rounds: usize,
    pub expected_rounds: usize,
    pub missing_rounds: usize,
    pub submitted_candidates: usize,
    pub known_delta_candidates: usize,
    pub missing_delta_candidates: usize,
    pub evaluations: usize,
    pub candidates_with_replicates: usize,
    pub parent_linked: usize,
    pub explicit_mechanisms: usize,
    pub duplicate_names: usize,
    pub exact_signature_duplicates: usize,
    pub rejected_with_positive_gain: usize,
    pub positive_gain_candidates: usize,
    pub invalid_parent_links: usize,
    pub task_freshness: Vec<TaskFreshness>,
    pub warnings: Vec<String>,
}

/// Produce a migration-quality audit using only facts present in the ledger.
pub fn audit(records: &[LedgerRecord], min_gain: f64) -> AuditReport {
    audit_with_expected_round(records, min_gain, None)
}

/// Produce an audit report with optional freshness checks against an expected
/// latest round number.
pub fn audit_with_expected_round(
    records: &[LedgerRecord],
    min_gain: f64,
    expected_latest_round: Option<u32>,
) -> AuditReport {
    let chain = verify_chain(records);
    let tasks: BTreeSet<&str> = records
        .iter()
        .map(|record| record.task_id.as_str())
        .collect();
    let worlds: BTreeSet<(&str, &str)> = records
        .iter()
        .map(|record| (record.task_id.as_str(), record.world_id.as_str()))
        .collect();

    let mut rounds_by_world: BTreeMap<(&str, &str), BTreeSet<u32>> = BTreeMap::new();
    let mut names: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    let mut signatures: BTreeMap<(&str, String), usize> = BTreeMap::new();
    let mut per_task: BTreeMap<String, (usize, u32, u32, usize, usize)> = BTreeMap::new();
    let mut known_deltas = 0;
    let mut missing_deltas = 0;
    let mut evaluations = 0;
    let mut replicates = 0;
    let mut parent_linked = 0;
    let mut explicit_mechanisms = 0;
    let mut rejected_with_positive_gain = 0;
    let mut positive_gain_candidates = 0;

    for record in records {
        rounds_by_world
            .entry((record.task_id.as_str(), record.world_id.as_str()))
            .or_default()
            .insert(record.round);
        *names
            .entry((record.task_id.as_str(), record.name.as_str()))
            .or_default() += 1;
        if let Some(signature) = record.mechanism.normalized_signature(&record.name) {
            *signatures
                .entry((record.task_id.as_str(), signature))
                .or_default() += 1;
        }
        let deltas = record.deltas();
        if deltas.is_empty() {
            missing_deltas += 1;
        } else {
            known_deltas += 1;
        }
        if deltas.iter().any(|delta| *delta >= min_gain) {
            positive_gain_candidates += 1;
            if record.rejected {
                rejected_with_positive_gain += 1;
            }
        }
        evaluations += record.evaluations.len();
        if record.evaluations.len() > 1 {
            replicates += 1;
        }
        if record.parent_id.is_some() {
            parent_linked += 1;
        }
        if record.mechanism.provenance == MechanismProvenance::Explicit {
            explicit_mechanisms += 1;
        }

        let entry =
            per_task
                .entry(record.task_id.clone())
                .or_insert((0, record.round, record.round, 0, 0));
        entry.0 += 1;
        entry.1 = entry.1.min(record.round);
        entry.2 = entry.2.max(record.round);
        entry.3 += usize::from(!deltas.is_empty());
        entry.4 += usize::from(record.submitted);
    }

    let recorded_rounds = rounds_by_world.values().map(BTreeSet::len).sum::<usize>();
    let expected_rounds = rounds_by_world
        .values()
        .filter_map(|rounds| {
            let min = rounds.iter().next().copied()?;
            let max = rounds.iter().next_back().copied()?;
            Some((max - min + 1) as usize)
        })
        .sum::<usize>();
    let missing_rounds = expected_rounds.saturating_sub(recorded_rounds);
    let duplicate_names = names.values().filter(|count| **count > 1).sum();
    let exact_signature_duplicates = signatures.values().filter(|count| **count > 1).sum();
    let invalid_parent_links = validate_parent_links(records).is_err() as usize;
    let submitted_candidates = records.iter().filter(|record| record.submitted).count();
    let global_max_round = per_task
        .values()
        .map(|(_, _, max_round, _, _)| *max_round)
        .max();

    let mut warnings = Vec::new();
    if missing_deltas > 0 {
        warnings.push(format!(
            "{missing_deltas} candidates have no numeric deltas; they remain unknown and never count as zero"
        ));
    }
    if missing_rounds > 0 {
        warnings.push(format!(
            "{missing_rounds} integer rounds are absent; no implicit no-op attempts were synthesized"
        ));
    }
    if submitted_candidates == 0 {
        warnings.push(
            "no submitted candidate labels are present; strict miss detection is not evaluable"
                .to_string(),
        );
    }
    if replicates == 0 {
        warnings.push(
            "no candidate has repeated measurements; noise bands cannot be estimated from this ledger"
                .to_string(),
        );
    }
    if parent_linked == 0 {
        warnings.push(
            "no parent links are present; this ledger cannot replay tree refinements".to_string(),
        );
    }
    if invalid_parent_links > 0 {
        warnings.push("one or more parent references are missing from their world".to_string());
    }
    if chain.status == ChainStatus::Invalid {
        warnings.push(format!(
            "hash chain verification failed with {} error(s)",
            chain.errors.len()
        ));
    }

    let mut task_freshness = Vec::with_capacity(per_task.len());
    for (task_id, (count, min_round, max_round, task_known, task_submitted)) in per_task {
        let lag = expected_latest_round.map(|target| target.saturating_sub(max_round));
        if let Some(target) = expected_latest_round {
            if max_round < target {
                let behind = target - max_round;
                warnings.push(format!(
                    "task `{task_id}` latest round is {max_round} (< expected {target}): {behind} round(s) missing from ledger"
                ));
            }
        } else if let Some(global_max) = global_max_round {
            if global_max > max_round && global_max - max_round >= 3 {
                warnings.push(format!(
                    "task `{task_id}` stops at round {max_round}, {} round(s) behind ledger max round {global_max}",
                    global_max - max_round
                ));
            }
        }
        task_freshness.push(TaskFreshness {
            task_id,
            candidates: count,
            min_round,
            max_round,
            known_deltas: task_known,
            submitted_candidates: task_submitted,
            lag_behind_expected: lag,
        });
    }

    AuditReport {
        chain_status: chain.status,
        chain_tip: chain.tip.clone(),
        chain_errors: chain.errors.len(),
        candidates: records.len(),
        tasks: tasks.len(),
        worlds: worlds.len(),
        recorded_rounds,
        expected_rounds,
        missing_rounds,
        submitted_candidates,
        known_delta_candidates: known_deltas,
        missing_delta_candidates: missing_deltas,
        evaluations,
        candidates_with_replicates: replicates,
        parent_linked,
        explicit_mechanisms,
        duplicate_names,
        exact_signature_duplicates,
        rejected_with_positive_gain,
        positive_gain_candidates,
        invalid_parent_links,
        task_freshness,
        warnings,
    }
}
