use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{EvaluationRecord, LedgerRecord, PairingSchedule};
use crate::stats::{
    classify_evidence_sequential, classify_evidence_va_sprt, EvidenceState, NoiseModel,
    SequentialConfig,
};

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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub llr: Option<f64>,
    #[serde(default)]
    pub micro_pruned: bool,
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

#[derive(Clone, Copy, Debug, Default)]
struct TaskRungCalibration {
    pairs: usize,
    rho_rung: Option<f64>,
    rmse: f64,
}

impl TaskRungCalibration {
    /// Enable micro-rung LCB futility pruning only after empirical cross-rung
    /// calibration establishes sufficient paired coverage and correlation.
    fn futility_enabled(self) -> bool {
        self.pairs >= 8 && self.rho_rung.is_some_and(|rho| rho >= 0.75)
    }
}

/// Partition a candidate's evaluations into micro-rung (`fidelity_fraction < 1.0`)
/// and full-rung (`fidelity_fraction >= 1.0` or omitted) slices with finite deltas.
fn partition_rungs(
    record: &LedgerRecord,
) -> (
    Vec<&EvaluationRecord>,
    Vec<f64>,
    Vec<&EvaluationRecord>,
    Vec<f64>,
) {
    let mut micro_evals = Vec::new();
    let mut micro_deltas = Vec::new();
    let mut full_evals = Vec::new();
    let mut full_deltas = Vec::new();
    for eval in &record.evaluations {
        if eval.fidelity_fraction.is_some_and(|f| f < 1.0) {
            micro_evals.push(eval);
            if let Some(delta) = eval.resolved_delta().filter(|v| v.is_finite()) {
                micro_deltas.push(delta);
            }
        } else {
            full_evals.push(eval);
            if let Some(delta) = eval.resolved_delta().filter(|v| v.is_finite()) {
                full_deltas.push(delta);
            }
        }
    }
    (micro_evals, micro_deltas, full_evals, full_deltas)
}

/// Compute per-task empirical Pearson correlation and RMSE across candidates
/// that carry both micro-rung and full-rung numeric deltas.
fn calibrate_cross_rung_by_task(records: &[LedgerRecord]) -> BTreeMap<&str, TaskRungCalibration> {
    let mut pairs_by_task: BTreeMap<&str, Vec<(f64, f64)>> = BTreeMap::new();
    for record in records {
        let (_, micro_deltas, _, full_deltas) = partition_rungs(record);
        if micro_deltas.is_empty() || full_deltas.is_empty() {
            continue;
        }
        let micro_mean = micro_deltas.iter().sum::<f64>() / micro_deltas.len() as f64;
        let full_mean = full_deltas.iter().sum::<f64>() / full_deltas.len() as f64;
        pairs_by_task
            .entry(record.task_id.as_str())
            .or_default()
            .push((micro_mean, full_mean));
    }

    pairs_by_task
        .into_iter()
        .map(|(task_id, pairs)| {
            let n = pairs.len();
            let nf = n as f64;
            let rmse = if n > 0 {
                (pairs.iter().map(|(x, y)| (y - x).powi(2)).sum::<f64>() / nf).sqrt()
            } else {
                0.0
            };
            let rho_rung = if n >= 2 {
                let mx = pairs.iter().map(|(x, _)| *x).sum::<f64>() / nf;
                let my = pairs.iter().map(|(_, y)| *y).sum::<f64>() / nf;
                let cov: f64 = pairs.iter().map(|(x, y)| (x - mx) * (y - my)).sum();
                let vx: f64 = pairs.iter().map(|(x, _)| (x - mx).powi(2)).sum();
                let vy: f64 = pairs.iter().map(|(_, y)| (y - my).powi(2)).sum();
                let denom = (vx * vy).sqrt();
                (denom > 1e-15).then(|| (cov / denom).clamp(-1.0, 1.0))
            } else {
                None
            };
            (
                task_id,
                TaskRungCalibration {
                    pairs: n,
                    rho_rung,
                    rmse,
                },
            )
        })
        .collect()
}

/// Compute finite fallback confidence bounds via the sequential Student-t
/// interval whenever the anytime NIG CS is infinite at very small df.
fn fallback_finite_ci(
    deltas: &[f64],
    min_gain: f64,
    noise: Option<&NoiseModel>,
    planned_looks: usize,
) -> (Option<f64>, Option<f64>) {
    match classify_evidence_sequential(deltas, min_gain, noise, planned_looks) {
        EvidenceState::Gain { lower, upper, .. }
        | EvidenceState::NoGain { lower, upper, .. }
        | EvidenceState::Inconclusive { lower, upper, .. }
            if lower.is_finite() && upper.is_finite() =>
        {
            (Some(lower), Some(upper))
        }
        _ => (None, None),
    }
}

/// Estimate standard error for micro-rung futility gating from calibrated noise,
/// empirical cross-rung residuals, and micro-rung replicate/case dispersion.
fn estimate_micro_sigma(
    micro_evals: &[&EvaluationRecord],
    micro_deltas: &[f64],
    noise: Option<&NoiseModel>,
    task_cal: TaskRungCalibration,
) -> f64 {
    let m_len = micro_deltas.len().max(1) as f64;
    let cal_se = noise
        .map(|model| model.stdev.max(model.robust_sigma) / m_len.sqrt())
        .unwrap_or(0.0);
    let sample_se = if micro_deltas.len() >= 2 {
        let mean = micro_deltas.iter().sum::<f64>() / m_len;
        let variance = micro_deltas
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (m_len - 1.0);
        (variance / m_len).sqrt()
    } else {
        micro_evals
            .iter()
            .filter_map(|eval| {
                eval.within_eval_variance()
                    .map(|(var, _)| (var / eval.case_deltas.len() as f64).sqrt())
            })
            .fold(0.0_f64, f64::max)
    };
    cal_se.max(sample_se).max(task_cal.rmse)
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
    let seq_cfg = SequentialConfig::default();
    let d0 = seq_cfg.reject_below.unwrap_or_else(|| match noise {
        Some(m) => min_gain - 1.5 * m.stdev.max(m.robust_sigma).max(1e-6),
        None => 0.0_f64.min(min_gain - 1e-6),
    });
    let rung_calibration = calibrate_cross_rung_by_task(records);

    let mut anchored_families: BTreeMap<(&str, String), (String, f64)> = BTreeMap::new();
    for record in records {
        let (_, _, _, full_deltas) = partition_rungs(record);
        if full_deltas.is_empty() {
            continue;
        }
        let mean = full_deltas.iter().sum::<f64>() / full_deltas.len() as f64;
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
        let (micro_evals, micro_deltas, full_evals, full_deltas) = partition_rungs(record);
        let micro_only = full_deltas.is_empty() && !micro_deltas.is_empty();
        let family = record.resolved_family();
        let anchor = anchored_families.get(&(record.task_id.as_str(), family.clone()));

        let (evidence, llr, samples, mut micro_pruned, micro_sigma) = if micro_only {
            let micro_mean = micro_deltas.iter().sum::<f64>() / micro_deltas.len() as f64;
            let task_cal = rung_calibration
                .get(record.task_id.as_str())
                .copied()
                .unwrap_or_default();
            let sigma_micro = estimate_micro_sigma(&micro_evals, &micro_deltas, noise, task_cal);
            let ev = EvidenceState::Point { mean: micro_mean };
            (
                ev,
                None,
                micro_deltas.len(),
                false,
                Some((task_cal, sigma_micro)),
            )
        } else {
            let has_intraprobe_crn_df = full_evals
                .iter()
                .any(|e| e.pairing == PairingSchedule::AbbaInterleaved && e.case_deltas.len() >= 4);
            let (ev, llr) = classify_evidence_va_sprt(
                &full_deltas,
                has_intraprobe_crn_df,
                min_gain,
                noise,
                &seq_cfg,
            );
            (ev, llr, full_deltas.len(), false, None)
        };

        let (ci_lower, ci_upper) = match evidence {
            EvidenceState::Gain { lower, upper, .. }
            | EvidenceState::NoGain { lower, upper, .. } => {
                if lower.is_finite() && upper.is_finite() {
                    (Some(lower), Some(upper))
                } else {
                    fallback_finite_ci(&full_deltas, min_gain, noise, planned_looks)
                }
            }
            EvidenceState::Inconclusive { lower, upper, .. } => {
                if lower.is_finite() && upper.is_finite() {
                    (Some(lower), Some(upper))
                } else {
                    fallback_finite_ci(&full_deltas, min_gain, noise, planned_looks)
                }
            }
            EvidenceState::Point { .. } | EvidenceState::Unknown => (None, None),
        };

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
            && (anchor.is_some() || samples == 0)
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
        } else if record.rejected {
            (
                TriageAction::Reject,
                0,
                "candidate already marked rejected in ledger".to_string(),
            )
        } else if let Some((task_cal, sigma_micro)) = micro_sigma {
            let micro_mean = mean_opt.expect("micro-only candidate has numeric mean");
            let futility_bound = d0 - 2.0 * sigma_micro;
            if task_cal.futility_enabled() && micro_mean < futility_bound {
                micro_pruned = true;
                (
                    TriageAction::Reject,
                    0,
                    format!(
                        "micro-rung LCB futility prune: micro_mean={micro_mean:.3} < {futility_bound:.3} (rho={:.2}, pairs={})",
                        task_cal.rho_rung.unwrap_or(0.0),
                        task_cal.pairs
                    ),
                )
            } else {
                (
                    TriageAction::Confirm,
                    planned_looks,
                    "passed micro-rung gate; promote to full-suite ABBA evaluation".to_string(),
                )
            }
        } else {
            match &evidence {
                EvidenceState::Gain { lower, .. } => (
                    TriageAction::Promote,
                    0,
                    format!(
                        "VA-SPRT promoted (LLR={:.3}, lower CI {lower:.3} > d0 {d0:.3})",
                        llr.unwrap_or(0.0)
                    ),
                ),
                EvidenceState::NoGain { .. } => {
                    let upper_label = ci_upper
                        .map(|u| format!("{u:.3}"))
                        .unwrap_or_else(|| "n/a".to_string());
                    (
                        TriageAction::Reject,
                        0,
                        format!(
                            "VA-SPRT rejected (LLR={:.3}, upper CI {upper_label}, min_gain {min_gain:.3})",
                            llr.unwrap_or(0.0)
                        ),
                    )
                }
                EvidenceState::Inconclusive { .. } => {
                    let band_str = match (ci_lower, ci_upper) {
                        (Some(lo), Some(hi)) => format!("[{lo:.3}, {hi:.3}]"),
                        _ => "[n/a]".to_string(),
                    };
                    if samples < planned_looks {
                        let remaining = planned_looks - samples;
                        (
                            TriageAction::Confirm,
                            remaining,
                            format!(
                                "CI {band_str} inconclusive for min_gain {min_gain:.3}; {remaining} confirmation(s) left"
                            ),
                        )
                    } else {
                        (
                            TriageAction::Park,
                            0,
                            format!(
                                "reached planned look limit ({planned_looks}) while still inside noise band {band_str}; stop re-probing"
                            ),
                        )
                    }
                }
                EvidenceState::Point { mean } => (
                    TriageAction::NeedsCalibration,
                    planned_looks.saturating_sub(samples),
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

        summary.record(action);
        items.push(CandidateTriage {
            candidate_id: record.candidate_id.clone(),
            task_id: record.task_id.clone(),
            world_id: record.world_id.clone(),
            round: record.round,
            name: record.name.clone(),
            route_family_id: family,
            samples,
            planned_looks,
            remaining_confirmations,
            mean_delta: evidence.mean(),
            ci_lower,
            ci_upper,
            llr,
            micro_pruned,
            evidence,
            action,
            reason,
        });
    }

    items.sort_by(|left, right| {
        let rank_cmp = left.action.sort_rank().cmp(&right.action.sort_rank());
        if rank_cmp != std::cmp::Ordering::Equal {
            return rank_cmp;
        }
        if left.action == TriageAction::Confirm {
            let llr_cmp = right
                .llr
                .unwrap_or(f64::NEG_INFINITY)
                .total_cmp(&left.llr.unwrap_or(f64::NEG_INFINITY));
            if llr_cmp != std::cmp::Ordering::Equal {
                return llr_cmp;
            }
        }
        right
            .round
            .cmp(&left.round)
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
                seed: Some(format!("s{index}")),
                round: Some(1),
                delta: *delta,
                ..EvaluationRecord::default()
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

    fn unit_noise() -> NoiseModel {
        NoiseModel {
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
        }
    }

    #[test]
    fn confirm_queue_sorts_by_descending_llr_before_round_and_mean() {
        let noise = unit_noise();

        let mut older_high_llr = make_candidate("older-high", "f-a", &[Some(4.5)]);
        older_high_llr.round = 1;
        let mut newer_low_llr = make_candidate("newer-low", "f-b", &[Some(2.2)]);
        newer_low_llr.round = 5;
        let mut mid_llr = make_candidate("mid", "f-c", &[Some(3.2)]);
        mid_llr.round = 3;

        let report = analyze_triage(
            &[newer_low_llr, mid_llr, older_high_llr],
            None,
            None,
            3.0,
            2,
            Some(&noise),
        );
        let confirm_ids: Vec<&str> = report
            .items
            .iter()
            .filter(|item| item.action == TriageAction::Confirm)
            .map(|item| item.candidate_id.as_str())
            .collect();
        assert_eq!(confirm_ids, vec!["older-high", "mid", "newer-low"]);
        let llrs: Vec<f64> = report
            .items
            .iter()
            .filter(|item| item.action == TriageAction::Confirm)
            .map(|item| item.llr.unwrap())
            .collect();
        assert!(llrs[0] > llrs[1] && llrs[1] > llrs[2]);
    }

    #[test]
    fn micro_rung_futility_pruning_gates_on_cross_rung_correlation() {
        let noise = unit_noise();
        let make_paired = |id: &str, micro: f64, full: f64| {
            let mut rec = current_test_record(id, id);
            rec.route_family_id = Some(format!("f-{id}"));
            rec.evaluations = vec![
                EvaluationRecord {
                    id: format!("{id}:micro"),
                    round: Some(1),
                    delta: Some(micro),
                    fidelity_rung: 1,
                    fidelity_fraction: Some(0.25),
                    ..EvaluationRecord::default()
                },
                EvaluationRecord {
                    id: format!("{id}:full"),
                    round: Some(1),
                    delta: Some(full),
                    fidelity_rung: 0,
                    fidelity_fraction: Some(1.0),
                    ..EvaluationRecord::default()
                },
            ];
            rec
        };
        let make_micro_only = |id: &str, micro: f64| {
            let mut rec = current_test_record(id, id);
            rec.route_family_id = Some(format!("f-{id}"));
            rec.evaluations = vec![EvaluationRecord {
                id: format!("{id}:micro"),
                round: Some(2),
                delta: Some(micro),
                fidelity_rung: 1,
                fidelity_fraction: Some(0.25),
                ..EvaluationRecord::default()
            }];
            rec
        };

        // 8 strongly correlated pairs (rho ~= 1.0 >= 0.75) enable micro-rung futility pruning.
        let mut high_corr = vec![
            make_paired("p0", -2.0, -2.0),
            make_paired("p1", -1.0, -0.9),
            make_paired("p2", 0.0, 0.1),
            make_paired("p3", 1.0, 1.0),
            make_paired("p4", 2.0, 2.1),
            make_paired("p5", 3.0, 2.9),
            make_paired("p6", 4.0, 4.0),
            make_paired("p7", 5.0, 5.1),
            make_micro_only("bad-micro", -2.5),
            make_micro_only("good-micro", 2.5),
        ];
        let report_hi = analyze_triage(&high_corr, None, None, 3.0, 2, Some(&noise));
        let bad = report_hi
            .items
            .iter()
            .find(|item| item.candidate_id == "bad-micro")
            .unwrap();
        assert_eq!(bad.action, TriageAction::Reject);
        assert!(bad.micro_pruned);

        let good = report_hi
            .items
            .iter()
            .find(|item| item.candidate_id == "good-micro")
            .unwrap();
        assert_eq!(good.action, TriageAction::Confirm);
        assert!(!good.micro_pruned);
        assert!(good
            .reason
            .contains("passed micro-rung gate; promote to full-suite ABBA evaluation"));

        // Weakly correlated pairs (rho < 0.75) keep the micro-rung gate disabled.
        let low_corr = vec![
            make_paired("q0", -2.0, 4.0),
            make_paired("q1", -1.0, -2.0),
            make_paired("q2", 0.0, 5.0),
            make_paired("q3", 1.0, -1.0),
            make_paired("q4", 2.0, 3.0),
            make_paired("q5", 3.0, -3.0),
            make_paired("q6", 4.0, 1.0),
            make_paired("q7", 5.0, 0.0),
            make_micro_only("bad-micro", -2.5),
        ];
        let report_lo = analyze_triage(&low_corr, None, None, 3.0, 2, Some(&noise));
        let bad_unpruned = report_lo
            .items
            .iter()
            .find(|item| item.candidate_id == "bad-micro")
            .unwrap();
        assert_eq!(bad_unpruned.action, TriageAction::Confirm);
        assert!(!bad_unpruned.micro_pruned);

        // Fewer than 8 pairs also keeps the gate disabled.
        high_corr.remove(0);
        let report_few = analyze_triage(&high_corr, None, None, 3.0, 2, Some(&noise));
        let bad_few = report_few
            .items
            .iter()
            .find(|item| item.candidate_id == "bad-micro")
            .unwrap();
        assert_eq!(bad_few.action, TriageAction::Confirm);
        assert!(!bad_few.micro_pruned);
    }

    #[test]
    fn abba_interleaved_single_probe_with_four_case_deltas_promotes() {
        let noise = unit_noise();

        let mut abba = current_test_record("abba-1", "abba-1");
        abba.route_family_id = Some("f-abba".to_string());
        abba.evaluations = vec![EvaluationRecord {
            id: "abba-1:e0".to_string(),
            round: Some(1),
            delta: Some(8.0),
            pairing: PairingSchedule::AbbaInterleaved,
            case_deltas: vec![7.8, 8.1, 8.2, 7.9],
            ..EvaluationRecord::default()
        }];

        let mut unpaired = current_test_record("unpaired-1", "unpaired-1");
        unpaired.route_family_id = Some("f-unp".to_string());
        unpaired.evaluations = vec![EvaluationRecord {
            id: "unpaired-1:e0".to_string(),
            round: Some(1),
            delta: Some(8.0),
            pairing: PairingSchedule::Unpaired,
            case_deltas: vec![7.8, 8.1, 8.2, 7.9],
            ..EvaluationRecord::default()
        }];

        let report = analyze_triage(&[abba, unpaired], None, None, 3.0, 2, Some(&noise));
        let action_of = |id: &str| {
            report
                .items
                .iter()
                .find(|item| item.candidate_id == id)
                .unwrap()
                .action
        };
        assert_eq!(action_of("abba-1"), TriageAction::Promote);
        assert_eq!(action_of("unpaired-1"), TriageAction::Confirm);
    }
}
