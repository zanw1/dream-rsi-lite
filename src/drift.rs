use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{LedgerRecord, MechanismProvenance};
use crate::stats::NoiseModel;

const CUSUM_K: f64 = 0.5;
const CUSUM_H: f64 = 4.6;
const EWMA_LAMBDA: f64 = 0.25;
const EWMA_L: f64 = 2.90;
const EWMA_PERSISTENCE_Z: f64 = 1.5;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DriftReport {
    pub groups: Vec<GroupDrift>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct GroupDrift {
    pub task_id: String,
    pub group_id: String,
    pub observations: usize,
    pub temporal_positions: usize,
    pub early_mean: Option<f64>,
    pub late_mean: Option<f64>,
    pub difference: Option<f64>,
    pub threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cusum_peak: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ewma_z: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub onset_index: Option<usize>,
    pub status: DriftStatus,
    pub suggest_new_world: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriftStatus {
    Stable,
    DriftDetected,
    TransientSpike,
    Insufficient,
}

/// Compare early and late measurements of the same artifact or explicit
/// mechanism without silently pooling different world versions.
pub fn analyze_drift(records: &[LedgerRecord], noise: Option<&NoiseModel>) -> DriftReport {
    let mut grouped: BTreeMap<(String, String), Vec<(TemporalKey, f64)>> = BTreeMap::new();
    let mut missing_artifact = 0;
    for record in records {
        if record.mechanism.provenance != MechanismProvenance::Explicit
            && record.artifact_hash.is_none()
        {
            continue;
        }
        let group_id = match record.artifact_hash.as_deref() {
            Some(hash) => format!("artifact:{hash}"),
            None => {
                missing_artifact += 1;
                let signature = record
                    .mechanism
                    .signature
                    .as_deref()
                    .unwrap_or(record.name.as_str());
                format!("mechanism:{signature}")
            }
        };
        for evaluation in &record.evaluations {
            let Some(delta) = evaluation.resolved_delta().filter(|v| v.is_finite()) else {
                continue;
            };
            let day = evaluation
                .day_index
                .or(record.day_index)
                .unwrap_or(i64::MAX);
            let round = evaluation.round.unwrap_or(record.round);
            grouped
                .entry((record.task_id.clone(), group_id.clone()))
                .or_default()
                .push((
                    TemporalKey {
                        day,
                        world_id: record.world_id.clone(),
                        round,
                    },
                    delta,
                ));
        }
    }

    let mut groups = Vec::new();
    for ((task_id, group_id), mut observations) in grouped {
        observations.sort_by(|left, right| left.0.cmp(&right.0));
        let temporal_positions = observations
            .iter()
            .map(|(key, _)| (&key.world_id, key.round, key.day))
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        if observations.len() < 4 || temporal_positions < 2 {
            groups.push(GroupDrift {
                task_id,
                group_id,
                observations: observations.len(),
                temporal_positions,
                early_mean: None,
                late_mean: None,
                difference: None,
                threshold: None,
                cusum_peak: None,
                ewma_z: None,
                onset_index: None,
                status: DriftStatus::Insufficient,
                suggest_new_world: false,
            });
            continue;
        }
        let values: Vec<f64> = observations.iter().map(|(_, value)| *value).collect();
        let split = values.len() / 2;
        let early_mean = mean(&values[..split]);
        let late_mean = mean(&values[split..]);
        let difference = late_mean - early_mean;

        // Anchor baseline mu_0 from an initial reference prefix so positive-mean
        // frozen champions never false-trigger against noise.mean == 0.
        let m0 = values.len().div_ceil(3).clamp(2, 8);
        let prefix = &values[..m0];
        let mu0 = median(prefix);
        let sigma0 = match noise {
            Some(model) => model.stdev.max(model.robust_sigma).max(1e-6),
            None => robust_prefix_sigma(prefix, mu0),
        };

        let mut c_pos = 0.0_f64;
        let mut c_neg = 0.0_f64;
        let mut cusum_peak = 0.0_f64;
        let mut z_ewma = mu0;
        let mut max_ewma_ratio = 0.0_f64;
        let mut ewma_ratio_last = 0.0_f64;
        let mut onset_index: Option<usize> = None;

        for (idx, &x_t) in values.iter().enumerate() {
            let t = (idx + 1).min(100_000) as i32;
            let z_t = (x_t - mu0) / sigma0;
            c_pos = (c_pos + z_t - CUSUM_K).max(0.0);
            c_neg = (c_neg - z_t - CUSUM_K).max(0.0);
            cusum_peak = cusum_peak.max(c_pos).max(c_neg);

            z_ewma = EWMA_LAMBDA * x_t + (1.0 - EWMA_LAMBDA) * z_ewma;
            let sigma_zt = sigma0
                * ((EWMA_LAMBDA / (2.0 - EWMA_LAMBDA)) * (1.0 - (1.0 - EWMA_LAMBDA).powi(2 * t)))
                    .sqrt();
            let ewma_ratio = (z_ewma - mu0).abs() / sigma_zt.max(1e-9);
            max_ewma_ratio = max_ewma_ratio.max(ewma_ratio);
            ewma_ratio_last = ewma_ratio;

            if onset_index.is_none() && (c_pos > CUSUM_H || c_neg > CUSUM_H || ewma_ratio > EWMA_L)
            {
                onset_index = Some(idx);
            }
        }

        let triggered = cusum_peak > CUSUM_H || max_ewma_ratio > EWMA_L;
        let (status, suggest_new_world) = if triggered {
            if ewma_ratio_last > EWMA_PERSISTENCE_Z {
                (DriftStatus::DriftDetected, true)
            } else {
                (DriftStatus::TransientSpike, false)
            }
        } else {
            (DriftStatus::Stable, false)
        };

        groups.push(GroupDrift {
            task_id,
            group_id,
            observations: values.len(),
            temporal_positions,
            early_mean: Some(early_mean),
            late_mean: Some(late_mean),
            difference: Some(difference),
            threshold: Some(CUSUM_H),
            cusum_peak: Some(cusum_peak),
            ewma_z: Some(ewma_ratio_last),
            onset_index,
            status,
            suggest_new_world,
        });
    }

    let mut warnings = Vec::new();
    if missing_artifact > 0 {
        warnings.push(format!(
            "{missing_artifact} records without artifact_hash were grouped by explicit mechanism signature"
        ));
    }
    if groups.is_empty() {
        warnings.push("no explicit artifact or mechanism groups with numeric deltas".to_string());
    }
    DriftReport { groups, warnings }
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Compute the median of a non-empty finite slice.
fn median(values: &[f64]) -> f64 {
    debug_assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// Estimate prefix dispersion via the maximum of sample stdev and MAD-scaled sigma.
fn robust_prefix_sigma(prefix: &[f64], mu0: f64) -> f64 {
    let prefix_mean = mean(prefix);
    let stdev = if prefix.len() >= 2 {
        let variance = prefix
            .iter()
            .map(|value| (value - prefix_mean).powi(2))
            .sum::<f64>()
            / (prefix.len() - 1) as f64;
        variance.sqrt()
    } else {
        0.0
    };
    let deviations: Vec<f64> = prefix.iter().map(|value| (value - mu0).abs()).collect();
    let mad_sigma = 1.4826 * median(&deviations);
    stdev.max(mad_sigma).max(1e-6)
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct TemporalKey {
    day: i64,
    world_id: String,
    round: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, MechanismProvenance};

    fn repeated(id: &str, world: &str, day: i32, deltas: &[f64]) -> LedgerRecord {
        let mut record = current_test_record(id, "champion");
        record.world_id = world.to_string();
        record.day_index = Some(day as i64);
        record.artifact_hash = Some("sha256:champion".to_string());
        record.mechanism.provenance = MechanismProvenance::Explicit;
        record.evaluations = deltas
            .iter()
            .enumerate()
            .map(|(index, delta)| {
                let mut evaluation = record.evaluations[0].clone();
                evaluation.id = format!("{id}:e{index}");
                evaluation.delta = Some(*delta);
                evaluation.day_index = Some(day as i64);
                evaluation
            })
            .collect();
        record
    }

    #[test]
    fn detects_a_clear_temporal_shift() {
        let records = vec![
            repeated("a", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
            repeated("b", "w2", 2, &[9.0, 9.1, 8.9, 9.0]),
        ];
        let report = analyze_drift(&records, None);
        assert_eq!(report.groups.len(), 1);
        assert_eq!(report.groups[0].status, DriftStatus::DriftDetected);
        assert!(report.groups[0].suggest_new_world);
    }

    #[test]
    fn one_time_point_is_insufficient() {
        let records = vec![repeated("a", "w1", 1, &[0.0, 0.1, -0.1, 0.0])];
        let report = analyze_drift(&records, None);
        assert_eq!(report.groups[0].status, DriftStatus::Insufficient);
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
    fn detects_sustained_two_sigma_shift_even_below_single_sample_noise_band() {
        let noise = unit_noise();
        let records = vec![
            repeated("a", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
            repeated("b", "w2", 2, &[2.0, 2.0, 2.0, 2.0]),
        ];
        let report = analyze_drift(&records, Some(&noise));
        assert_eq!(report.groups.len(), 1);
        let g = &report.groups[0];
        assert_eq!(g.status, DriftStatus::DriftDetected);
        assert!(g.suggest_new_world);
        assert!(g.cusum_peak.unwrap() > CUSUM_H);
        assert!(g.ewma_z.unwrap() > EWMA_PERSISTENCE_Z);
        assert!(g.onset_index.is_some());
    }

    #[test]
    fn classifies_recovered_thermal_burst_as_transient_spike() {
        let noise = unit_noise();
        let records = vec![
            repeated("a", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
            repeated("b", "w2", 2, &[5.0, 5.0]),
            repeated("c", "w3", 3, &[0.0, 0.1, -0.1, 0.0, 0.0, 0.0]),
        ];
        let report = analyze_drift(&records, Some(&noise));
        assert_eq!(report.groups.len(), 1);
        let g = &report.groups[0];
        assert_eq!(g.status, DriftStatus::TransientSpike);
        assert!(!g.suggest_new_world);
        assert!(g.cusum_peak.unwrap() > CUSUM_H);
        assert!(g.ewma_z.unwrap() <= EWMA_PERSISTENCE_Z);
        assert_eq!(g.onset_index, Some(4));
    }

    #[test]
    fn stable_positive_mean_champion_does_not_false_trigger_against_zero_mean_noise() {
        let noise = unit_noise();
        let records = vec![
            repeated("a", "w1", 1, &[5.0, 5.2, 4.8, 5.1]),
            repeated("b", "w2", 2, &[4.9, 5.1, 5.0, 4.8]),
        ];
        let report = analyze_drift(&records, Some(&noise));
        assert_eq!(report.groups.len(), 1);
        let g = &report.groups[0];
        assert_eq!(g.status, DriftStatus::Stable);
        assert!(!g.suggest_new_world);
        assert!(g.onset_index.is_none());
    }

    #[test]
    fn detects_sustained_downward_two_sigma_shift() {
        let noise = unit_noise();
        let records = vec![
            repeated("a", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
            repeated("b", "w2", 2, &[-2.0, -2.0, -2.0, -2.0]),
        ];
        let report = analyze_drift(&records, Some(&noise));
        let g = &report.groups[0];
        assert_eq!(g.status, DriftStatus::DriftDetected);
        assert!(g.suggest_new_world);
        assert!(g.cusum_peak.unwrap() > CUSUM_H);
        assert!(g.ewma_z.unwrap() > EWMA_PERSISTENCE_Z);
    }
}
