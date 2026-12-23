use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::model::{LedgerRecord, MechanismProvenance};
use crate::stats::{calibrate_noise, NoiseModel};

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
    pub status: DriftStatus,
    pub suggest_new_world: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum DriftStatus {
    Stable,
    DriftDetected,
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
            let Some(delta) = evaluation.resolved_delta() else {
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
                status: DriftStatus::Insufficient,
                suggest_new_world: false,
            });
            continue;
        }
        let split = observations.len() / 2;
        let early: Vec<f64> = observations[..split]
            .iter()
            .map(|(_, value)| *value)
            .collect();
        let late: Vec<f64> = observations[split..]
            .iter()
            .map(|(_, value)| *value)
            .collect();
        let early_mean = mean(&early);
        let late_mean = mean(&late);
        let difference = late_mean - early_mean;
        let early_sigma = calibrate_noise(&early)
            .map(|model| model.stdev)
            .unwrap_or(0.0);
        let late_sigma = calibrate_noise(&late)
            .map(|model| model.stdev)
            .unwrap_or(0.0);
        let sample_se = (early_sigma.powi(2) / early.len() as f64
            + late_sigma.powi(2) / late.len() as f64)
            .sqrt();
        let calibrated_se = noise
            .map(|model| model.stdev * (1.0 / early.len() as f64 + 1.0 / late.len() as f64).sqrt())
            .unwrap_or(0.0);
        let se = sample_se.max(calibrated_se);
        let statistical_threshold = 1.96 * se;
        let threshold = noise
            .map(|model| statistical_threshold.max(model.noise_band))
            .unwrap_or(statistical_threshold);
        let detected = threshold.is_finite() && difference.abs() > threshold;
        groups.push(GroupDrift {
            task_id,
            group_id,
            observations: observations.len(),
            temporal_positions,
            early_mean: Some(early_mean),
            late_mean: Some(late_mean),
            difference: Some(difference),
            threshold: Some(threshold),
            status: if detected {
                DriftStatus::DriftDetected
            } else {
                DriftStatus::Stable
            },
            suggest_new_world: detected,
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
}
