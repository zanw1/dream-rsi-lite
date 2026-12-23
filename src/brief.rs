use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::chain::ledger_digest;
use crate::dedup::analyze_dedup;
use crate::model::{LedgerRecord, MechanismRecord, Origin};
use crate::stats::{classify_evidence_sequential, EvidenceState, NoiseModel};
use crate::triage::{analyze_triage, TriageAction};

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
    pub duplicate_rate: f64,
    pub parked_candidates: usize,
    pub retired_families: usize,
    pub retired_families_hidden: usize,
    pub best_observed: Option<CandidateBrief>,
    pub confirm_queue: Vec<ConfirmQueueItem>,
    pub active_families: Vec<FamilyBrief>,
    pub retired_index: Vec<RetiredFamilyBrief>,
    pub retired_signatures_compact: Vec<String>,
    pub exact_duplicate_groups: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub intervention_touches: Vec<(String, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scoped_parent: Option<CandidateBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<Origin>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub anti_anchor: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub failed_siblings: Vec<FailedSiblingBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspiration_candidate: Option<CandidateBrief>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_min_gain: Option<f64>,
}

/// Factual summary of one direct failed sibling child of an assigned parent.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct FailedSiblingBrief {
    pub candidate_id: String,
    pub name: String,
    pub round: u32,
    pub mean_delta: Option<f64>,
    pub fail_class: String,
    pub mechanism_summary: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_summary: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CandidateBrief {
    pub candidate_id: String,
    pub name: String,
    pub round: u32,
    pub rounds_behind_latest: u32,
    pub samples: usize,
    pub mean_delta: f64,
    pub evidence: EvidenceState,
    pub submitted: bool,
    pub rejected: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ConfirmQueueItem {
    pub candidate_id: String,
    pub name: String,
    pub round: u32,
    pub samples: usize,
    pub remaining_confirmations: usize,
    pub mean_delta: Option<f64>,
    pub action: TriageAction,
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
    pub mechanism_summary: Option<String>,
    pub sample_names: Vec<String>,
    pub sample_candidate_ids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RetiredFamilyBrief {
    pub family_id: String,
    pub candidates: usize,
    pub last_round: u32,
    pub best_mean_delta: Option<f64>,
    pub dominant_fail_class: String,
    pub mechanism_summary: Option<String>,
    pub example_candidate_id: String,
}

/// Configuration controlling bounded projection sizes and evidence thresholds.
#[derive(Clone, Debug)]
pub struct BriefOptions<'a> {
    pub task_filter: Option<&'a str>,
    pub max_families: usize,
    pub max_retired: usize,
    pub max_retired_signatures: usize,
    pub min_gain: f64,
    pub max_confirmations: usize,
    pub noise: Option<&'a NoiseModel>,
}

/// Role-scoped, anti-anchored state packet options extending `BriefOptions`.
#[derive(Clone, Debug)]
pub struct ScopedBriefOptions<'a> {
    pub base: BriefOptions<'a>,
    pub parent_id: Option<&'a str>,
    pub role: Option<Origin>,
    pub inspiration_id: Option<&'a str>,
    pub anti_anchor: bool,
}

/// Build a bounded, factual, noise-aware state packet without prescriptive
/// semantic guidance so exploration diversity is preserved.
pub fn build_brief(records: &[LedgerRecord], options: &BriefOptions<'_>) -> Brief {
    build_scoped_brief(
        records,
        &ScopedBriefOptions {
            base: options.clone(),
            parent_id: None,
            role: None,
            inspiration_id: None,
            anti_anchor: false,
        },
    )
}

/// Build a role-scoped, anti-anchored state packet when `anti_anchor`,
/// `parent_id`, or `role` is specified; otherwise emit the legacy brief format.
pub fn build_scoped_brief(records: &[LedgerRecord], options: &ScopedBriefOptions<'_>) -> Brief {
    let BriefOptions {
        task_filter,
        max_families,
        max_retired,
        max_retired_signatures: requested_max_retired_signatures,
        min_gain,
        max_confirmations,
        noise,
    } = options.base;
    let is_scoped = options.anti_anchor || options.parent_id.is_some() || options.role.is_some();
    let max_retired_signatures = if is_scoped {
        0
    } else {
        requested_max_retired_signatures
    };
    let is_explore_role = is_scoped
        && (options.role == Some(Origin::New)
            || (options.role.is_none() && options.parent_id.is_none()));
    let planned_looks = max_confirmations.saturating_add(1).max(1);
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
        let duplicate_rate = task_duplicate_rate(&task_records);

        let triage = analyze_triage(
            records,
            Some(&task_id),
            None,
            min_gain,
            max_confirmations,
            noise,
        );
        let parked_candidates = triage.summary.park;
        let confirm_queue: Vec<ConfirmQueueItem> = triage
            .items
            .iter()
            .filter(|item| matches!(item.action, TriageAction::Confirm | TriageAction::Repair))
            .take(5)
            .map(|item| ConfirmQueueItem {
                candidate_id: item.candidate_id.clone(),
                name: item.name.clone(),
                round: item.round,
                samples: item.samples,
                remaining_confirmations: item.remaining_confirmations,
                mean_delta: item.mean_delta,
                action: item.action,
            })
            .collect();

        let best_observed = task_records
            .iter()
            .filter_map(|record| {
                candidate_brief(record, latest_round, min_gain, planned_looks, noise)
            })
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
        let mut retired_index = Vec::new();
        for (family_id, family) in family_records {
            let best_mean_delta = family
                .iter()
                .filter_map(|record| {
                    let samples = record.deltas();
                    (!samples.is_empty())
                        .then(|| samples.iter().sum::<f64>() / samples.len() as f64)
                })
                .reduce(f64::max);
            let last_round = family.iter().map(|record| record.round).max().unwrap_or(0);
            let mechanism_summary = family
                .iter()
                .rev()
                .find_map(|record| summarize_mechanism(&record.mechanism));

            if family
                .iter()
                .all(|record| record.rejected && !record.submitted)
            {
                let example = family
                    .iter()
                    .max_by_key(|record| record.round)
                    .expect("family is non-empty");
                retired_index.push(RetiredFamilyBrief {
                    family_id,
                    candidates: family.len(),
                    last_round,
                    best_mean_delta,
                    dominant_fail_class: dominant_fail_class(&family),
                    mechanism_summary,
                    example_candidate_id: example.candidate_id.clone(),
                });
                continue;
            }

            let mut numeric_candidates = 0;
            let mut submitted = 0;
            let mut sample_names = Vec::new();
            let mut sample_candidate_ids = Vec::new();
            let mut states = Vec::new();
            let mut has_fixable = false;
            for record in &family {
                let deltas = record.deltas();
                if !deltas.is_empty() {
                    numeric_candidates += 1;
                    states.push(classify_evidence_sequential(
                        &deltas,
                        min_gain,
                        noise,
                        planned_looks,
                    ));
                }
                if record.fail_class == "fixable" {
                    has_fixable = true;
                }
                submitted += usize::from(record.submitted);
                if sample_names.len() < 4 {
                    sample_names.push(record.name.clone());
                    sample_candidate_ids.push(record.candidate_id.clone());
                }
            }
            let status =
                classify_family_status(submitted, has_fixable, best_mean_delta, &states, min_gain);
            active_families.push(FamilyBrief {
                family_id,
                candidates: family.len(),
                numeric_candidates,
                submitted_candidates: submitted,
                last_round,
                best_mean_delta,
                status: status.to_string(),
                mechanism_summary,
                sample_names,
                sample_candidate_ids,
            });
        }

        active_families.sort_by(|left, right| {
            status_rank(&left.status)
                .cmp(&status_rank(&right.status))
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

        retired_index.sort_by(|left, right| {
            right
                .candidates
                .cmp(&left.candidates)
                .then_with(|| right.last_round.cmp(&left.last_round))
                .then_with(|| left.family_id.cmp(&right.family_id))
        });
        let retired_families = retired_index.len();
        let mut seen_sigs = BTreeSet::new();
        let mut retired_signatures_compact = Vec::new();
        let mut retired_by_recent = retired_index.clone();
        retired_by_recent.sort_by(|left, right| {
            right
                .last_round
                .cmp(&left.last_round)
                .then_with(|| left.family_id.cmp(&right.family_id))
        });
        for entry in &retired_by_recent {
            if retired_signatures_compact.len() >= max_retired_signatures {
                break;
            }
            let label = entry
                .mechanism_summary
                .as_deref()
                .unwrap_or(entry.family_id.as_str())
                .to_string();
            if seen_sigs.insert(label.to_lowercase()) {
                retired_signatures_compact.push(label);
            }
        }
        let retired_families_hidden = if is_explore_role {
            retired_index.clear();
            retired_families
        } else {
            let hidden = retired_families.saturating_sub(max_retired);
            if hidden > 0 {
                truncated = true;
                retired_index.truncate(max_retired);
            }
            hidden
        };

        let intervention_touches = if is_scoped {
            compute_intervention_touches(&task_records)
        } else {
            Vec::new()
        };
        let scoped_parent = options.parent_id.and_then(|pid| {
            task_records
                .iter()
                .find(|record| record.candidate_id == pid)
                .map(|record| {
                    candidate_brief_allow_empty(
                        record,
                        latest_round,
                        min_gain,
                        planned_looks,
                        noise,
                    )
                })
        });
        let inspiration_candidate = options.inspiration_id.and_then(|iid| {
            task_records
                .iter()
                .find(|record| record.candidate_id == iid)
                .map(|record| {
                    candidate_brief_allow_empty(
                        record,
                        latest_round,
                        min_gain,
                        planned_looks,
                        noise,
                    )
                })
        });
        let failed_siblings = match options.parent_id {
            Some(pid) if is_scoped => collect_failed_siblings(
                &task_records,
                pid,
                scoped_parent.as_ref().map(|p| p.mean_delta),
                options.role,
            ),
            _ => Vec::new(),
        };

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
            duplicate_rate,
            parked_candidates,
            retired_families,
            retired_families_hidden,
            best_observed,
            confirm_queue,
            active_families,
            retired_index,
            retired_signatures_compact,
            exact_duplicate_groups,
            intervention_touches,
            scoped_parent,
            role: options.role,
            anti_anchor: is_scoped,
            failed_siblings,
            inspiration_candidate,
            target_min_gain: is_scoped.then_some(min_gain),
        });
    }

    let mut warnings = Vec::new();
    match noise {
        None => warnings.push(
            "noise model absent: candidate evidence is point-only unless a candidate has repeats"
                .to_string(),
        ),
        Some(model) if model.confidence_tier == "low_confidence_proxy" => warnings.push(format!(
            "using low-confidence proxy noise model (method={}); treat confirmation decisions as provisional",
            model.calibration_method
        )),
        Some(_) => {}
    }
    for task in &tasks {
        if task.submitted_candidates == 0 {
            warnings.push(format!(
                "task `{}` has 0 submitted labels: submission-miss guard is n/a and cannot verify zero misses",
                task.task_id
            ));
        }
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
        schema_version: 2,
        ledger_digest,
        truncated,
        tasks,
        warnings,
    }
}

/// Summarize one candidate without inventing evidence from missing values.
fn candidate_brief(
    record: &LedgerRecord,
    latest_round: u32,
    min_gain: f64,
    planned_looks: usize,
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
        rounds_behind_latest: latest_round.saturating_sub(record.round),
        samples: samples.len(),
        mean_delta,
        evidence: classify_evidence_sequential(&samples, min_gain, noise, planned_looks),
        submitted: record.submitted,
        rejected: record.rejected,
    })
}

/// Summarize an explicitly requested parent or inspiration even if it lacks numeric deltas.
fn candidate_brief_allow_empty(
    record: &LedgerRecord,
    latest_round: u32,
    min_gain: f64,
    planned_looks: usize,
    noise: Option<&NoiseModel>,
) -> CandidateBrief {
    candidate_brief(record, latest_round, min_gain, planned_looks, noise).unwrap_or_else(|| {
        CandidateBrief {
            candidate_id: record.candidate_id.clone(),
            name: record.name.clone(),
            round: record.round,
            rounds_behind_latest: latest_round.saturating_sub(record.round),
            samples: 0,
            mean_delta: 0.0,
            evidence: EvidenceState::Unknown,
            submitted: record.submitted,
            rejected: record.rejected,
        }
    })
}

/// Count factual intervention touches per `intervention_point` / `core_operator`
/// sorted descending by touch count (zero semantic advice).
fn compute_intervention_touches(records: &[&LedgerRecord]) -> Vec<(String, usize)> {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for record in records {
        let ip = record
            .mechanism
            .intervention_point
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let op = record
            .mechanism
            .core_operator
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let label = match (ip, op) {
            (Some(a), Some(b)) if a.eq_ignore_ascii_case(b) => a.to_string(),
            (Some(a), Some(b)) => format!("{a} :: {b}"),
            (Some(a), None) => a.to_string(),
            (None, Some(b)) => b.to_string(),
            (None, None) => record.resolved_family(),
        };
        *counts.entry(label).or_default() += 1;
    }
    let mut touches: Vec<(String, usize)> = counts.into_iter().collect();
    touches.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    touches
}

/// Collect at most 3 direct failed sibling children of `parent_id`.
fn collect_failed_siblings(
    records: &[&LedgerRecord],
    parent_id: &str,
    parent_mean_delta: Option<f64>,
    role: Option<Origin>,
) -> Vec<FailedSiblingBrief> {
    let mut failed: Vec<(&LedgerRecord, Option<f64>)> = Vec::new();
    for record in records {
        if record.parent_id.as_deref() != Some(parent_id) {
            continue;
        }
        let deltas = record.deltas();
        let mean_delta =
            (!deltas.is_empty()).then(|| deltas.iter().sum::<f64>() / deltas.len() as f64);
        let non_improving = !record.submitted
            && match (mean_delta, parent_mean_delta) {
                (Some(m), Some(pm)) => m <= pm,
                (None, _) => true,
                _ => false,
            };
        let is_failed = record.rejected
            || record.fail_class.eq_ignore_ascii_case("fixable")
            || record.failure_genealogy.is_some()
            || non_improving;
        if is_failed {
            failed.push((record, mean_delta));
        }
    }
    let prefer_fixable = role == Some(Origin::Repair);
    failed.sort_by(|(left, _), (right, _)| {
        let left_fix = prefer_fixable && left.fail_class.eq_ignore_ascii_case("fixable");
        let right_fix = prefer_fixable && right.fail_class.eq_ignore_ascii_case("fixable");
        right_fix
            .cmp(&left_fix)
            .then_with(|| right.round.cmp(&left.round))
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    failed
        .into_iter()
        .take(3)
        .map(|(record, mean_delta)| FailedSiblingBrief {
            candidate_id: record.candidate_id.clone(),
            name: record.name.clone(),
            round: record.round,
            mean_delta,
            fail_class: record.fail_class.clone(),
            mechanism_summary: summarize_mechanism(&record.mechanism),
            failure_summary: record
                .failure_genealogy
                .as_ref()
                .and_then(|g| g.summary.clone()),
        })
        .collect()
}

fn is_false(value: &bool) -> bool {
    !*value
}

fn classify_family_status(
    submitted: usize,
    has_fixable: bool,
    best_mean_delta: Option<f64>,
    states: &[EvidenceState],
    min_gain: f64,
) -> &'static str {
    if submitted > 0 {
        "submitted"
    } else if states.iter().any(EvidenceState::is_confirmed_gain) {
        "confirmed_gain"
    } else if has_fixable
        && (states.is_empty() || !states.iter().all(EvidenceState::is_confirmed_no_gain))
    {
        "repairable"
    } else if states
        .iter()
        .any(|state| matches!(state, EvidenceState::Inconclusive { .. }))
    {
        "inconclusive"
    } else if states.is_empty() {
        "unknown"
    } else if states
        .iter()
        .any(|state| matches!(state, EvidenceState::Point { .. }))
        && best_mean_delta.is_some_and(|value| value >= min_gain)
    {
        "point_positive"
    } else if states.iter().all(EvidenceState::is_confirmed_no_gain) {
        "confirmed_no_gain"
    } else {
        "weak_or_negative"
    }
}

fn status_rank(status: &str) -> u8 {
    match status {
        "submitted" => 0,
        "confirmed_gain" => 1,
        "repairable" => 2,
        "inconclusive" => 3,
        "point_positive" => 4,
        "weak_or_negative" => 5,
        "unknown" => 6,
        "confirmed_no_gain" => 7,
        _ => 8,
    }
}

fn task_duplicate_rate(records: &[&LedgerRecord]) -> f64 {
    let mut total = 0usize;
    let mut unique = BTreeSet::new();
    for record in records {
        if let Some(sig) = record.mechanism.normalized_signature(&record.name) {
            total += 1;
            unique.insert(sig);
        }
    }
    if total == 0 {
        0.0
    } else {
        total.saturating_sub(unique.len()) as f64 / total as f64
    }
}

fn dominant_fail_class(records: &[&LedgerRecord]) -> String {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for record in records {
        *counts.entry(record.fail_class.as_str()).or_default() += 1;
    }
    counts
        .into_iter()
        .max_by(|left, right| left.1.cmp(&right.1).then_with(|| right.0.cmp(left.0)))
        .map(|(label, _)| label.to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn summarize_mechanism(mechanism: &MechanismRecord) -> Option<String> {
    let raw = mechanism
        .core_operator
        .as_deref()
        .filter(|text| !text.trim().is_empty())
        .or_else(|| {
            mechanism
                .signature
                .as_deref()
                .filter(|text| !text.trim().is_empty())
        })?;
    let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    Some(truncate_chars(&collapsed, 80))
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars.saturating_sub(1)).collect();
    out.push('…');
    out
}

/// Render a compact, factual four-section Markdown packet intended for an
/// exploration agent's active context.
pub fn render_markdown(brief: &Brief) -> String {
    let mut lines = vec![
        "# Exploration state packet".to_string(),
        format!("schema_version: {}", brief.schema_version),
        format!("ledger_digest: {}", brief.ledger_digest),
        format!("truncated: {}", brief.truncated),
        String::new(),
        "Factual orientation only (no prescriptive direction guidance). Retrieve raw evidence via `dream-rsi show --candidate-id <id>` only when needed.".to_string(),
        String::new(),
    ];

    for task in &brief.tasks {
        if task.anti_anchor {
            render_scoped_task_markdown(&mut lines, task);
            continue;
        }
        lines.push(format!("## Task `{}`", task.task_id));
        lines.push(format!(
            "- World snapshots: {}; candidates: {}; latest recorded round: {}",
            task.worlds, task.candidates, task.latest_round
        ));
        lines.push(format!(
            "- Submitted labels: {}; missing deltas: {}; duplicate rate: {:.1}%; parked: {}; retired families: {} (hidden: {})",
            task.submitted_candidates,
            task.missing_delta_candidates,
            task.duplicate_rate * 100.0,
            task.parked_candidates,
            task.retired_families,
            task.retired_families_hidden
        ));
        if let Some(best) = &task.best_observed {
            let rejected_tag = if best.rejected { " [rejected]" } else { "" };
            let freshness = if best.rounds_behind_latest > 0 {
                format!(
                    ", r{} ({} rounds behind latest r{})",
                    best.round, best.rounds_behind_latest, task.latest_round
                )
            } else {
                format!(", r{}", best.round)
            };
            lines.push(format!(
                "- Best observed: `{}`{} ({}) mean delta {:.3}, samples {}, evidence `{}`{}",
                best.name,
                rejected_tag,
                best.candidate_id,
                best.mean_delta,
                best.samples,
                evidence_label(&best.evidence),
                freshness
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
        lines.push("### Noise-Band Confirmation & Repair Queue".to_string());
        if task.confirm_queue.is_empty() {
            lines.push("- none pending".to_string());
        } else {
            lines.push(
                "| candidate_id | name | action | samples | remaining | mean delta | round |"
                    .to_string(),
            );
            lines.push("|---|---|---:|---:|---:|---:|---:|".to_string());
            for item in &task.confirm_queue {
                lines.push(format!(
                    "| `{}` | {} | {} | {} | {} | {} | {} |",
                    item.candidate_id,
                    item.name,
                    item.action.as_str(),
                    item.samples,
                    item.remaining_confirmations,
                    item.mean_delta
                        .map(|value| format!("{value:.3}"))
                        .unwrap_or_else(|| "-".to_string()),
                    item.round
                ));
            }
        }

        lines.push(String::new());
        lines.push("### Active & Recoverable Families".to_string());
        lines.push(
            "| family | status | candidates | best mean delta | last round | mechanism | examples |"
                .to_string(),
        );
        lines.push("|---|---:|---:|---:|---:|---|---|".to_string());
        for family in &task.active_families {
            let examples = family
                .sample_candidate_ids
                .iter()
                .take(2)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            lines.push(format!(
                "| `{}` | {} | {} | {} | {} | {} | {} |",
                family.family_id,
                family.status,
                family.candidates,
                family
                    .best_mean_delta
                    .map(|value| format!("{value:.3}"))
                    .unwrap_or_else(|| "-".to_string()),
                family.last_round,
                family.mechanism_summary.as_deref().unwrap_or("-"),
                examples
            ));
        }

        lines.push(String::new());
        lines.push(
            "### Retired / Saturated Mechanism Index (factual only — do not repeat without concrete repair hypothesis)"
                .to_string(),
        );
        if task.retired_index.is_empty() {
            lines.push("- none".to_string());
        } else {
            lines.push(
                "| family | fail_class | tries | best delta | mechanism | example id |".to_string(),
            );
            lines.push("|---|---|---:|---:|---|---|".to_string());
            for entry in &task.retired_index {
                lines.push(format!(
                    "| `{}` | {} | {} | {} | {} | `{}` |",
                    entry.family_id,
                    entry.dominant_fail_class,
                    entry.candidates,
                    entry
                        .best_mean_delta
                        .map(|value| format!("{value:.3}"))
                        .unwrap_or_else(|| "-".to_string()),
                    entry.mechanism_summary.as_deref().unwrap_or("-"),
                    entry.example_candidate_id
                ));
            }
        }
        lines.push(format!(
            "- retired families hidden in table: {}",
            task.retired_families_hidden
        ));
        if !task.retired_signatures_compact.is_empty() {
            lines.push(format!(
                "- retired signatures ({}/{}): {}",
                task.retired_signatures_compact.len(),
                task.retired_families,
                task.retired_signatures_compact.join(", ")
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

/// Render a role-scoped, anti-anchored Markdown section free of global retired
/// mechanism graveyards and prescriptive semantic guidance.
fn render_scoped_task_markdown(lines: &mut Vec<String>, task: &TaskBrief) {
    let role_str = match task.role {
        Some(Origin::New) => "explore",
        Some(Origin::Refine) => "refine",
        Some(Origin::Repair) => "repair",
        Some(Origin::Combination) => "combination",
        Some(Origin::Unknown) | None => {
            if task.scoped_parent.is_some() {
                "refine"
            } else {
                "explore"
            }
        }
    };
    let is_explore =
        task.role == Some(Origin::New) || (task.role.is_none() && task.scoped_parent.is_none());

    lines.push(format!("## Task `{}` [role: {role_str}]", task.task_id));
    lines.push(format!(
        "- World snapshots: {}; candidates: {}; latest recorded round: {}",
        task.worlds, task.candidates, task.latest_round
    ));

    if is_explore {
        let min_gain_text = task
            .target_min_gain
            .map(|g| format!(", min_gain threshold {g:.3}"))
            .unwrap_or_default();
        if let Some(best) = &task.best_observed {
            lines.push(format!(
                "- Target numeric bar: best observed mean delta {:.3} (samples {}, evidence `{}`{})",
                best.mean_delta,
                best.samples,
                evidence_label(&best.evidence),
                min_gain_text
            ));
        } else {
            lines.push(format!(
                "- Target numeric bar: no numeric deltas yet{min_gain_text}"
            ));
        }
    } else if let Some(parent) = &task.scoped_parent {
        lines.push(String::new());
        lines.push("### Assigned Parent".to_string());
        let rejected_tag = if parent.rejected { " [rejected]" } else { "" };
        lines.push(format!(
            "- `{}`{} (`{}`): round r{}, samples {}, mean delta {:.3}, evidence `{}`",
            parent.name,
            rejected_tag,
            parent.candidate_id,
            parent.round,
            parent.samples,
            parent.mean_delta,
            evidence_label(&parent.evidence)
        ));
        if let Some(insp) = &task.inspiration_candidate {
            lines.push(String::new());
            lines.push("### Cross-Niche Inspiration".to_string());
            lines.push(format!(
                "- `{}` (`{}`): round r{}, samples {}, mean delta {:.3}, evidence `{}`",
                insp.name,
                insp.candidate_id,
                insp.round,
                insp.samples,
                insp.mean_delta,
                evidence_label(&insp.evidence)
            ));
        }
        lines.push(String::new());
        lines.push("### Direct Failed Siblings".to_string());
        if task.failed_siblings.is_empty() {
            lines.push("- none".to_string());
        } else {
            lines.push(
                "| candidate_id | name | round | mean delta | fail_class | notes |".to_string(),
            );
            lines.push("|---|---|---:|---:|---|---|".to_string());
            for sibling in &task.failed_siblings {
                let note = sibling
                    .failure_summary
                    .as_deref()
                    .or(sibling.mechanism_summary.as_deref())
                    .unwrap_or("-");
                lines.push(format!(
                    "| `{}` | {} | {} | {} | {} | {} |",
                    sibling.candidate_id,
                    sibling.name,
                    sibling.round,
                    sibling
                        .mean_delta
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_else(|| "-".to_string()),
                    sibling.fail_class,
                    note
                ));
            }
        }
    }

    lines.push(String::new());
    lines.push("### Intervention Touch Counts (factual)".to_string());
    if task.intervention_touches.is_empty() {
        lines.push("- none".to_string());
    } else {
        lines.push("| intervention / operator | touches |".to_string());
        lines.push("|---|---:|".to_string());
        for (locus, count) in &task.intervention_touches {
            lines.push(format!("| {locus} | {count} |"));
        }
    }
    lines.push(String::new());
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, MechanismProvenance};

    #[test]
    fn brief_marks_rejected_best_exposes_retired_index_and_confirm_queue() {
        let mut best_rej = current_test_record("best-rej", "dupcounter");
        best_rej.route_family_id = Some("fam-dup".to_string());
        best_rej.rejected = true;
        best_rej.fail_class = "adopted_candidate".to_string();
        best_rej.mechanism.core_operator = Some("frequency counter fast-path".to_string());
        best_rej.mechanism.provenance = MechanismProvenance::Explicit;
        best_rej.evaluations[0].delta = Some(11.5);

        let mut mid = current_test_record("mid-1", "prefetch-v1");
        mid.route_family_id = Some("fam-pref".to_string());
        mid.mechanism.signature = Some("prefetch-v1".to_string());
        mid.mechanism.provenance = MechanismProvenance::Explicit;
        mid.evaluations[0].delta = Some(3.1);

        let noise = NoiseModel {
            n: 30,
            mean: 0.0,
            stdev: 1.0,
            robust_sigma: 1.0,
            ci95_halfwidth: 0.37,
            noise_band: 2.05,
            source_task_id: Some("task".to_string()),
            source_world_id: Some("world".to_string()),
            source_candidate_id: Some("champ".to_string()),
            calibration_method: "paired_replicates".to_string(),
            confidence_tier: "calibrated".to_string(),
        };

        let brief = build_brief(
            &[best_rej, mid],
            &BriefOptions {
                task_filter: None,
                max_families: 12,
                max_retired: 8,
                max_retired_signatures: 120,
                min_gain: 3.0,
                max_confirmations: 2,
                noise: Some(&noise),
            },
        );
        assert_eq!(brief.schema_version, 2);
        let task = &brief.tasks[0];
        assert!(task.best_observed.as_ref().unwrap().rejected);
        assert_eq!(task.confirm_queue.len(), 1);
        assert_eq!(task.confirm_queue[0].action, TriageAction::Confirm);
        assert_eq!(task.retired_families, 1);
        assert_eq!(task.retired_index.len(), 1);
        assert_eq!(task.retired_families_hidden, 0);

        let md = render_markdown(&brief);
        assert!(md.contains("[rejected]"));
        assert!(md.contains("Noise-Band Confirmation & Repair Queue"));
        assert!(md.contains("Retired / Saturated Mechanism Index"));
        assert!(md.contains("frequency counter fast-path"));
        assert!(!task.anti_anchor);
        let json_str = serde_json::to_string(&brief).unwrap();
        assert!(!json_str.contains("intervention_touches"));
        assert!(!json_str.contains("scoped_parent"));
        assert!(!json_str.contains("anti_anchor"));
    }

    #[test]
    fn anti_anchor_explore_hides_global_retired_and_emits_factual_touch_counts() {
        let mut champ = current_test_record("champ-1", "secret-champ-operator");
        champ.route_family_id = Some("fam-champ".to_string());
        champ.mechanism.intervention_point = Some("kv-allocator".to_string());
        champ.mechanism.core_operator = Some("slab-arena-fastpath".to_string());
        champ.evaluations[0].delta = Some(7.5);

        let mut retired = current_test_record("ret-1", "dead-end-idea");
        retired.route_family_id = Some("fam-dead".to_string());
        retired.rejected = true;
        retired.fail_class = "weak_underexplored".to_string();
        retired.mechanism.intervention_point = Some("kv-allocator".to_string());
        retired.mechanism.core_operator = Some("slab-arena-fastpath".to_string());
        retired.evaluations[0].delta = Some(-1.0);

        let mut other = current_test_record("ret-2", "other-dead-idea");
        other.route_family_id = Some("fam-other".to_string());
        other.rejected = true;
        other.mechanism.intervention_point = Some("scheduler".to_string());
        other.mechanism.core_operator = Some("batch-coalesce".to_string());
        other.evaluations[0].delta = Some(-0.5);

        let brief = build_scoped_brief(
            &[champ, retired, other],
            &ScopedBriefOptions {
                base: BriefOptions {
                    task_filter: None,
                    max_families: 12,
                    max_retired: 8,
                    max_retired_signatures: 120,
                    min_gain: 3.0,
                    max_confirmations: 2,
                    noise: None,
                },
                parent_id: None,
                role: Some(Origin::New),
                inspiration_id: None,
                anti_anchor: true,
            },
        );
        let task = &brief.tasks[0];
        assert!(task.anti_anchor);
        assert!(task.retired_signatures_compact.is_empty());
        assert!(task.retired_index.is_empty());
        assert_eq!(task.retired_families_hidden, task.retired_families);
        assert_eq!(
            task.intervention_touches,
            vec![
                ("kv-allocator :: slab-arena-fastpath".to_string(), 2),
                ("scheduler :: batch-coalesce".to_string(), 1),
            ]
        );

        let md = render_markdown(&brief);
        assert!(!md.contains("Retired / Saturated Mechanism Index"));
        assert!(!md.contains("retired signatures"));
        assert!(!md.contains("secret-champ-operator"));
        assert!(md.contains("Target numeric bar: best observed mean delta 7.500"));
        assert!(md.contains("Intervention Touch Counts (factual)"));
        assert!(md.contains("kv-allocator :: slab-arena-fastpath | 2"));
    }

    #[test]
    fn scoped_refine_and_repair_foreground_parent_and_cap_failed_siblings_at_three() {
        let mut parent = current_test_record("p1", "parent-route");
        parent.round = 1;
        parent.mechanism.intervention_point = Some("parser".to_string());
        parent.evaluations[0].delta = Some(5.0);

        let mut records = vec![parent];
        for i in 1..=5u32 {
            let mut sib = current_test_record(&format!("sib-{i}"), &format!("sib-name-{i}"));
            sib.round = 1 + i;
            sib.parent_id = Some("p1".to_string());
            sib.rejected = true;
            sib.fail_class = if i == 2 {
                "fixable".to_string()
            } else {
                "weak_underexplored".to_string()
            };
            sib.evaluations[0].delta = Some(-0.5 * i as f64);
            records.push(sib);
        }

        let brief = build_scoped_brief(
            &records,
            &ScopedBriefOptions {
                base: BriefOptions {
                    task_filter: None,
                    max_families: 12,
                    max_retired: 8,
                    max_retired_signatures: 120,
                    min_gain: 3.0,
                    max_confirmations: 2,
                    noise: None,
                },
                parent_id: Some("p1"),
                role: Some(Origin::Repair),
                inspiration_id: None,
                anti_anchor: true,
            },
        );
        let task = &brief.tasks[0];
        assert_eq!(task.scoped_parent.as_ref().unwrap().candidate_id, "p1");
        assert_eq!(task.failed_siblings.len(), 3);
        assert_eq!(
            task.failed_siblings[0].candidate_id, "sib-2",
            "repair role should prioritize fixable sibling first"
        );
        assert!(task.retired_signatures_compact.is_empty());

        let md = render_markdown(&brief);
        assert!(md.contains("### Assigned Parent"));
        assert!(md.contains("parent-route"));
        assert!(md.contains("### Direct Failed Siblings"));
        assert!(!md.contains("Retired / Saturated Mechanism Index"));
    }
}
