use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::LedgerRecord;
use crate::stats::{classify_evidence_sequential, EvidenceState, NoiseModel};

/// Deterministic post-evaluation action for a candidate under sequential
/// noise-band control.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum TriageAction {
    AlreadySubmitted,
    Promote,
    Confirm,
    Park,
    Reject,
    Repair,
    NeedsCalibration,
    Unknown,
}

impl TriageAction {
    pub fn as_str(self) -> &'static str {
        match self {
            TriageAction::AlreadySubmitted => "already_submitted",
            TriageAction::Promote => "promote",
            TriageAction::Confirm => "confirm",
            TriageAction::Park => "park",
            TriageAction::Reject => "reject",
            TriageAction::Repair => "repair",
            TriageAction::NeedsCalibration => "needs_calibration",
            TriageAction::Unknown => "unknown",
        }
    }

    fn sort_rank(self) -> u8 {
        match self {
            TriageAction::Promote => 0,
            TriageAction::Confirm => 1,
            TriageAction::Repair => 2,
            TriageAction::NeedsCalibration => 3,
            TriageAction::Park => 4,
            TriageAction::Reject => 5,
            TriageAction::Unknown => 6,
            TriageAction::AlreadySubmitted => 7,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CandidateTriage {
    pub candidate_id: String,
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    pub name: String,
    pub route_family_id: String,
    pub samples: usize,
    pub planned_looks: usize,
    pub remaining_confirmations: usize,
    pub mean_delta: Option<f64>,
    pub ci_lower: Option<f64>,
    pub ci_upper: Option<f64>,
    pub evidence: EvidenceState,
    pub action: TriageAction,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TriageSummary {
    pub already_submitted: usize,
    pub promote: usize,
    pub confirm: usize,
    pub park: usize,
    pub reject: usize,
    pub repair: usize,
    pub needs_calibration: usize,
    pub unknown: usize,
}

impl TriageSummary {
    fn record(&mut self, action: TriageAction) {
        match action {
            TriageAction::AlreadySubmitted => self.already_submitted += 1,
            TriageAction::Promote => self.promote += 1,
            TriageAction::Confirm => self.confirm += 1,
            TriageAction::Park => self.park += 1,
            TriageAction::Reject => self.reject += 1,
            TriageAction::Repair => self.repair += 1,
            TriageAction::NeedsCalibration => self.needs_calibration += 1,
            TriageAction::Unknown => self.unknown += 1,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TriageReport {
    pub task_filter: Option<String>,
    pub min_gain: f64,
    pub max_confirmations: usize,
    pub noise_calibrated: bool,
    pub summary: TriageSummary,
    pub items: Vec<CandidateTriage>,
    pub warnings: Vec<String>,
}

/// Classify candidates into deterministic next actions so probes stop
/// re-measuring parked noise-band items and protect repairable anchored routes.
pub fn analyze_triage(
    records: &[LedgerRecord],
    task_filter: Option<&str>,
    candidate_filter: Option<&str>,
    min_gain: f64,
    max_confirmations: usize,
    noise: Option<&NoiseModel>,
) -> TriageReport {
    let planned_looks = max_confirmations.saturating_add(1).max(1);
    let mut anchored_families: BTreeMap<(&str, String), (String, f64)> = BTreeMap::new();
    for record in records {
        let deltas = record.deltas();
        if deltas.is_empty() {
            continue;
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        if mean >= min_gain {
            let key = (record.task_id.as_str(), record.resolved_family());
            anchored_families
                .entry(key)
                .and_modify(|existing| {
                    if mean > existing.1 {
                        *existing = (record.candidate_id.clone(), mean);
                    }
                })
                .or_insert_with(|| (record.candidate_id.clone(), mean));
        }
    }

    let mut summary = TriageSummary::default();
    let mut items = Vec::new();
    for record in records {
        if task_filter.is_some_and(|task| record.task_id != task) {
            continue;
        }
        if candidate_filter.is_some_and(|id| record.candidate_id != id) {
            continue;
        }
        let deltas = record.deltas();
        let evidence = classify_evidence_sequential(&deltas, min_gain, noise, planned_looks);
        let family = record.resolved_family();
        let anchor = anchored_families.get(&(record.task_id.as_str(), family.clone()));
        let mean_opt = evidence.mean();
        let is_low_or_missing = mean_opt.is_none_or(|value| value < min_gain);

        let (action, remaining_confirmations, mut reason) = if record.submitted {
            (
                TriageAction::AlreadySubmitted,
                0,
                "candidate already entered a formal submission".to_string(),
            )
        } else if record.fail_class == "fixable"
            && !evidence.is_confirmed_gain()
            && is_low_or_missing
            && (anchor.is_some() || deltas.is_empty())
        {
            let detail = match (mean_opt, anchor) {
                (Some(mean), Some((anchor_id, anchor_mean))) => format!(
                    "fail_class=fixable; mean={mean:.3} < min_gain {min_gain:.3}; anchored by {anchor_id} (+{anchor_mean:.3})"
                ),
                (None, Some((anchor_id, anchor_mean))) => format!(
                    "fail_class=fixable; no numeric delta recorded; anchored by {anchor_id} (+{anchor_mean:.3})"
                ),
                (Some(mean), None) => format!(
                    "fail_class=fixable; mean={mean:.3} < min_gain {min_gain:.3}; reserve at most one repair slot"
                ),
                (None, None) => {
                    "fail_class=fixable; no numeric delta recorded; reserve at most one repair slot"
                        .to_string()
                }
            };
            (TriageAction::Repair, 0, detail)
        } else {
            match &evidence {
                EvidenceState::Gain { lower, .. } => (
                    TriageAction::Promote,
                    0,
                    format!("lower CI bound {lower:.3} exceeds min_gain {min_gain:.3}"),
                ),
                EvidenceState::NoGain { upper, .. } => (
                    TriageAction::Reject,
                    0,
                    format!("upper CI bound {upper:.3} is below min_gain {min_gain:.3}"),
                ),
                EvidenceState::Inconclusive { lower, upper, .. } => {
                    if deltas.len() < planned_looks {
                        let remaining = planned_looks - deltas.len();
                        (
                            TriageAction::Confirm,
                            remaining,
                            format!(
                                "CI [{lower:.3}, {upper:.3}] straddles min_gain {min_gain:.3}; {remaining} confirmation(s) left"
                            ),
                        )
                    } else {
                        (
                            TriageAction::Park,
                            0,
                            format!(
                                "reached planned look limit ({planned_looks}) while still inside noise band [{lower:.3}, {upper:.3}]; stop re-probing"
                            ),
                        )
                    }
                }
                EvidenceState::Point { mean } => (
                    TriageAction::NeedsCalibration,
                    planned_looks.saturating_sub(deltas.len()),
                    format!(
                        "single numeric sample (mean={mean:.3}) without noise calibration; calibrate or add paired replicate"
                    ),
                ),
                EvidenceState::Unknown => (
                    TriageAction::Unknown,
                    0,
                    "no numeric delta recorded".to_string(),
                ),
            }
        };
        if record.fail_class == "fixable"
            && action != TriageAction::Repair
            && action != TriageAction::AlreadySubmitted
        {
            reason.push_str("; note: fail_class=fixable");
        }

        let (ci_lower, ci_upper) = match evidence {
            EvidenceState::Gain { lower, upper, .. }
            | EvidenceState::NoGain { lower, upper, .. }
            | EvidenceState::Inconclusive { lower, upper, .. } => (Some(lower), Some(upper)),
            EvidenceState::Point { .. } | EvidenceState::Unknown => (None, None),
        };
        summary.record(action);
        items.push(CandidateTriage {
            candidate_id: record.candidate_id.clone(),
            task_id: record.task_id.clone(),
            world_id: record.world_id.clone(),
            round: record.round,
            name: record.name.clone(),
            route_family_id: family,
            samples: deltas.len(),
            planned_looks,
            remaining_confirmations,
            mean_delta: evidence.mean(),
            ci_lower,
            ci_upper,
            evidence,
            action,
            reason,
        });
    }

    items.sort_by(|left, right| {
        left.action
            .sort_rank()
            .cmp(&right.action.sort_rank())
            .then_with(|| right.round.cmp(&left.round))
            .then_with(|| {
                right
                    .mean_delta
                    .unwrap_or(f64::NEG_INFINITY)
                    .total_cmp(&left.mean_delta.unwrap_or(f64::NEG_INFINITY))
            })
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });

    let mut warnings = Vec::new();
    match noise {
        None => warnings.push(
            "no noise model supplied: single measurements stay needs_calibration instead of promote/reject"
                .to_string(),
        ),
        Some(model) if model.confidence_tier == "low_confidence_proxy" => warnings.push(format!(
            "using low-confidence proxy noise model (method={}); treat promote/reject/park as provisional",
            model.calibration_method
        )),
        Some(_) => {}
    }
    if let Some(source_task) = noise.and_then(|model| model.source_task_id.as_deref()) {
        if items.iter().any(|item| item.task_id != source_task) {
            warnings.push(format!(
                "noise model was calibrated on task `{source_task}` but applied to other tasks"
            ));
        }
    }
    if items.is_empty() {
        warnings.push("no candidates matched the requested filter".to_string());
    }

    TriageReport {
        task_filter: task_filter.map(ToOwned::to_owned),
        min_gain,
        max_confirmations,
        noise_calibrated: noise.is_some(),
        summary,
        items,
        warnings,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, EvaluationRecord};

    fn make_candidate(id: &str, family: &str, deltas: &[Option<f64>]) -> LedgerRecord {
        let mut record = current_test_record(id, id);
        record.route_family_id = Some(family.to_string());
        record.evaluations = deltas
            .iter()
            .enumerate()
            .map(|(index, delta)| EvaluationRecord {
                id: format!("{id}:e{index}"),
                metric_name: "gain_pct".to_string(),
                seed: Some(format!("s{index}")),
                round: Some(1),
                day_index: None,
                value: None,
                baseline_value: None,
                delta: *delta,
                cost_units: 1.0,
                input_tokens: None,
                cache_read_input_tokens: None,
                output_tokens: None,
                reasoning_output_tokens: None,
                eval_calls_attempted: None,
                eval_calls_billed: None,
                failed_calls: None,
                wall_seconds: None,
                gpu_seconds: None,
            })
            .collect();
        record
    }

    #[test]
    fn classifies_all_triage_actions_and_parks_after_confirmation_cap() {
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

        let mut submitted = make_candidate("sub", "f-sub", &[Some(10.0)]);
        submitted.submitted = true;
        let promote = make_candidate("win", "f-win", &[Some(9.0), Some(9.2), Some(8.8)]);
        let confirm = make_candidate("mid1", "f-mid1", &[Some(3.1)]);
        let park = make_candidate("mid3", "f-mid3", &[Some(3.0), Some(3.1), Some(2.9)]);
        let reject = make_candidate("bad", "f-bad", &[Some(-2.0), Some(-1.5)]);
        let anchor = make_candidate("anc", "f-rep", &[Some(5.0), Some(5.1), Some(4.9)]);
        let mut repair = make_candidate("rep", "f-rep", &[Some(-1.0)]);
        repair.fail_class = "fixable".to_string();
        let unknown = make_candidate("unk", "f-unk", &[None]);

        let report = analyze_triage(
            &[
                submitted, promote, confirm, park, reject, anchor, repair, unknown,
            ],
            None,
            None,
            3.0,
            2,
            Some(&noise),
        );
        let action_of = |id: &str| {
            report
                .items
                .iter()
                .find(|item| item.candidate_id == id)
                .unwrap()
                .action
        };
        assert_eq!(action_of("sub"), TriageAction::AlreadySubmitted);
        assert_eq!(action_of("win"), TriageAction::Promote);
        assert_eq!(action_of("mid1"), TriageAction::Confirm);
        assert_eq!(action_of("mid3"), TriageAction::Park);
        assert_eq!(action_of("bad"), TriageAction::Reject);
        assert_eq!(action_of("rep"), TriageAction::Repair);
        assert_eq!(action_of("unk"), TriageAction::Unknown);

        // Without noise model, a single numeric sample requires calibration.
        let uncal = analyze_triage(
            &[make_candidate("pt", "f-pt", &[Some(4.0)])],
            None,
            None,
            3.0,
            2,
            None,
        );
        assert_eq!(uncal.items[0].action, TriageAction::NeedsCalibration);
    }

    #[test]
    fn high_gain_fixable_candidate_is_not_classified_as_repair() {
        let mut high = make_candidate("bench81c", "f-bench", &[Some(23.4)]);
        high.fail_class = "fixable".to_string();
        let report = analyze_triage(&[high], None, None, 3.0, 2, None);
        assert_eq!(report.items[0].action, TriageAction::NeedsCalibration);
        assert!(report.items[0].reason.contains("fail_class=fixable"));
    }
}
