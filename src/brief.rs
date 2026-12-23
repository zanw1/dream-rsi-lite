use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::chain::ledger_digest;
use crate::dedup::analyze_dedup;
use crate::model::LedgerRecord;
use crate::stats::{classify_evidence_sequential, EvidenceState, NoiseModel};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Brief {
    pub schema_version: u8,
    pub ledger_digest: String,
    pub truncated: bool,
    pub tasks: Vec<TaskBrief>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TaskBrief {
    pub task_id: String,
    pub candidates: usize,
    pub worlds: usize,
    pub latest_round: u32,
    pub submitted_candidates: usize,
    pub missing_delta_candidates: usize,
    pub retired_families: usize,
    pub best_observed: Option<CandidateBrief>,
    pub active_families: Vec<FamilyBrief>,
    pub exact_duplicate_groups: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CandidateBrief {
    pub candidate_id: String,
    pub name: String,
    pub round: u32,
    pub samples: usize,
    pub mean_delta: f64,
    pub evidence: EvidenceState,
    pub submitted: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FamilyBrief {
    pub family_id: String,
    pub candidates: usize,
    pub numeric_candidates: usize,
    pub submitted_candidates: usize,
    pub last_round: u32,
    pub best_mean_delta: Option<f64>,
    pub status: String,
    pub sample_names: Vec<String>,
    pub sample_candidate_ids: Vec<String>,
}

/// Build a bounded decision packet without changing any ledger facts.
pub fn build_brief(
    records: &[LedgerRecord],
    task_filter: Option<&str>,
    max_families: usize,
    min_gain: f64,
    noise: Option<&NoiseModel>,
) -> Brief {
    let dedup = analyze_dedup(records, 0.85);
    let ledger_digest = ledger_digest(records).unwrap_or_else(|_| "unavailable".to_string());
    let mut truncated = false;
    let mut by_task: BTreeMap<String, Vec<&LedgerRecord>> = BTreeMap::new();
    for record in records {
        if task_filter.is_none_or(|task| task == record.task_id) {
            by_task
                .entry(record.task_id.clone())
                .or_default()
                .push(record);
        }
    }

    let mut tasks = Vec::new();
    for (task_id, task_records) in by_task {
        let worlds: BTreeSet<&str> = task_records
            .iter()
            .map(|record| record.world_id.as_str())
            .collect();
        let latest_round = task_records
            .iter()
            .map(|record| record.round)
            .max()
            .unwrap_or(0);
        let missing_delta_candidates = task_records
            .iter()
            .filter(|record| record.deltas().is_empty())
            .count();
        let submitted_candidates = task_records
            .iter()
            .filter(|record| record.submitted)
            .count();

        let best_observed = task_records
            .iter()
            .filter_map(|record| candidate_brief(record, min_gain, noise))
            .max_by(|left, right| {
                left.mean_delta
                    .total_cmp(&right.mean_delta)
                    .then_with(|| left.round.cmp(&right.round))
            });

        let mut family_records: BTreeMap<String, Vec<&LedgerRecord>> = BTreeMap::new();
        for record in &task_records {
            family_records
                .entry(record.resolved_family())
                .or_default()
                .push(*record);
        }

        let mut active_families = Vec::new();
        let mut retired_families = 0;
        for (family_id, family) in family_records {
            if family
                .iter()
                .all(|record| record.rejected && !record.submitted)
            {
                retired_families += 1;
                continue;
            }
            let mut numeric_deltas = Vec::new();
            let mut numeric_candidates = 0;
            let mut submitted = 0;
            let mut last_round = 0;
            let mut sample_names = Vec::new();
            let mut sample_candidate_ids = Vec::new();
            for record in &family {
                last_round = last_round.max(record.round);
                numeric_candidates += usize::from(!record.deltas().is_empty());
                submitted += usize::from(record.submitted);
                numeric_deltas.extend(record.deltas());
                if sample_names.len() < 4 {
                    sample_names.push(record.name.clone());
                    sample_candidate_ids.push(record.candidate_id.clone());
                }
            }
            let best_mean_delta = family
                .iter()
                .filter_map(|record| {
                    let samples = record.deltas();
                    (!samples.is_empty())
                        .then(|| samples.iter().sum::<f64>() / samples.len() as f64)
                })
                .reduce(f64::max);
            let status = if submitted > 0 {
                "submitted"
            } else if numeric_deltas.is_empty() {
                "unknown"
            } else if numeric_deltas.iter().any(|value| *value >= min_gain) {
                "positive"
            } else {
                "weak_or_negative"
            };
            active_families.push(FamilyBrief {
                family_id,
                candidates: family.len(),
                numeric_candidates,
                submitted_candidates: submitted,
                last_round,
                best_mean_delta,
                status: status.to_string(),
                sample_names,
                sample_candidate_ids,
            });
        }
        active_families.sort_by(|left, right| {
            (right.status == "submitted")
                .cmp(&(left.status == "submitted"))
                .then_with(|| {
                    right
                        .best_mean_delta
                        .unwrap_or(f64::NEG_INFINITY)
                        .total_cmp(&left.best_mean_delta.unwrap_or(f64::NEG_INFINITY))
                })
                .then_with(|| right.last_round.cmp(&left.last_round))
        });
        let limit = max_families.max(1);
        if active_families.len() > limit {
            truncated = true;
            active_families.truncate(limit);
        }

        let exact_duplicate_groups = dedup
            .exact_groups
            .iter()
            .filter(|group| group.task_id == task_id)
            .count();
        tasks.push(TaskBrief {
            task_id,
            candidates: task_records.len(),
            worlds: worlds.len(),
            latest_round,
            submitted_candidates,
            missing_delta_candidates,
            retired_families,
            best_observed,
            active_families,
            exact_duplicate_groups,
        });
    }

    let mut warnings = Vec::new();
    if noise.is_none() {
        warnings.push(
            "noise model absent: candidate evidence is point-only unless a candidate has repeats"
                .to_string(),
        );
    }
    if let Some(source_task) = noise.and_then(|model| model.source_task_id.as_deref()) {
        if tasks.iter().any(|task| task.task_id != source_task) {
            warnings.push(format!(
                "noise model source task is `{source_task}`, which does not match every task in this packet"
            ));
        }
    }
    if tasks.is_empty() {
        warnings.push("no task matched the requested filter".to_string());
    }
    Brief {
        schema_version: 1,
        ledger_digest,
        truncated,
        tasks,
        warnings,
    }
}

/// Summarize one candidate without inventing evidence from missing values.
fn candidate_brief(
    record: &LedgerRecord,
    min_gain: f64,
    noise: Option<&NoiseModel>,
) -> Option<CandidateBrief> {
    let samples = record.deltas();
    if samples.is_empty() {
        return None;
    }
    let mean_delta = samples.iter().sum::<f64>() / samples.len() as f64;
    Some(CandidateBrief {
        candidate_id: record.candidate_id.clone(),
        name: record.name.clone(),
        round: record.round,
        samples: samples.len(),
        mean_delta,
        evidence: classify_evidence_sequential(&samples, min_gain, noise, 3),
        submitted: record.submitted,
    })
}

/// Render a compact Markdown packet intended for an agent's active context.
pub fn render_markdown(brief: &Brief) -> String {
    let mut lines = vec![
        "# Exploration state packet".to_string(),
        format!("schema_version: {}", brief.schema_version),
        format!("ledger_digest: {}", brief.ledger_digest),
        format!("truncated: {}", brief.truncated),
        String::new(),
        "Use this packet for orientation. Retrieve raw attempt evidence by candidate id only when needed; do not repeat retired mechanisms without a concrete repair hypothesis.".to_string(),
        String::new(),
    ];

    for task in &brief.tasks {
        lines.push(format!("## Task `{}`", task.task_id));
        lines.push(format!(
            "- World snapshots: {}; candidates: {}; latest recorded round: {}",
            task.worlds, task.candidates, task.latest_round
        ));
        lines.push(format!(
            "- Submitted labels: {}; missing deltas: {}; retired families hidden below: {}",
            task.submitted_candidates, task.missing_delta_candidates, task.retired_families
        ));
        if let Some(best) = &task.best_observed {
            lines.push(format!(
                "- Best observed: `{}` ({}) mean delta {:.3}, samples {}, evidence `{}`",
                best.name,
                best.candidate_id,
                best.mean_delta,
                best.samples,
                evidence_label(&best.evidence)
            ));
        } else {
            lines.push("- Best observed: unavailable (no numeric deltas)".to_string());
        }
        if task.exact_duplicate_groups > 0 {
            lines.push(format!(
                "- Exact mechanism-name duplicate groups: {}",
                task.exact_duplicate_groups
            ));
        }
        lines.push(String::new());
        lines.push(
            "| family | status | candidates | best mean delta | last round | examples |"
                .to_string(),
        );
        lines.push("|---|---:|---:|---:|---:|---|".to_string());
        for family in &task.active_families {
            let examples = family
                .sample_candidate_ids
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "| `{}` | {} | {} | {} | {} | {} |",
                family.family_id,
                family.status,
                family.candidates,
                family
                    .best_mean_delta
                    .map(|value| format!("{value:.3}"))
                    .unwrap_or_else(|| "-".to_string()),
                family.last_round,
                examples
            ));
        }
        lines.push(String::new());
    }
    if !brief.warnings.is_empty() {
        lines.push("## Warnings".to_string());
        for warning in &brief.warnings {
            lines.push(format!("- {warning}"));
        }
    }
    lines.join("\n")
}

/// Map evidence variants to stable compact labels.
fn evidence_label(evidence: &EvidenceState) -> &'static str {
    match evidence {
        EvidenceState::Unknown => "unknown",
        EvidenceState::Point { .. } => "point",
        EvidenceState::Gain { .. } => "confirmed_gain",
        EvidenceState::NoGain { .. } => "confirmed_no_gain",
        EvidenceState::Inconclusive { .. } => "inconclusive",
    }
}
