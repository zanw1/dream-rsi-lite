use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NoiseModel {
    pub n: usize,
    pub mean: f64,
    pub stdev: f64,
    pub robust_sigma: f64,
    pub ci95_halfwidth: f64,
    pub noise_band: f64,
    #[serde(default)]
    pub source_task_id: Option<String>,
    #[serde(default)]
    pub source_world_id: Option<String>,
    #[serde(default)]
    pub source_candidate_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum EvidenceState {
    Unknown,
    Point { mean: f64 },
    Gain { mean: f64, lower: f64, upper: f64 },
    NoGain { mean: f64, lower: f64, upper: f64 },
    Inconclusive { mean: f64, lower: f64, upper: f64 },
}

impl EvidenceState {
    pub fn mean(&self) -> Option<f64> {
        match self {
            EvidenceState::Unknown => None,
            EvidenceState::Point { mean }
            | EvidenceState::Gain { mean, .. }
            | EvidenceState::NoGain { mean, .. }
            | EvidenceState::Inconclusive { mean, .. } => Some(*mean),
        }
    }

    pub fn is_confirmed_gain(&self) -> bool {
        matches!(self, EvidenceState::Gain { .. })
    }

    pub fn is_confirmed_no_gain(&self) -> bool {
        matches!(self, EvidenceState::NoGain { .. })
    }
}

/// Calibrate a repeat-measurement noise model from paired champion deltas.
pub fn calibrate_noise(samples: &[f64]) -> Result<NoiseModel> {
    if samples.len() < 2 {
        bail!("at least two paired samples are required to calibrate noise");
    }
    if samples.iter().any(|value| !value.is_finite()) {
        bail!("noise samples must all be finite");
    }

    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let variance = samples
        .iter()
        .map(|value| (value - mean).powi(2))
        .sum::<f64>()
        / (n - 1) as f64;
    let stdev = variance.sqrt();
    let median_value = median(samples);
    let deviations: Vec<f64> = samples
        .iter()
        .map(|value| (value - median_value).abs())
        .collect();
    let robust_sigma = 1.4826 * median(&deviations);
    let critical = critical_95(n - 1);
    let ci95_halfwidth = critical * stdev / (n as f64).sqrt();
    let noise_band = mean.abs() + critical * stdev;

    Ok(NoiseModel {
        n,
        mean,
        stdev,
        robust_sigma,
        ci95_halfwidth,
        noise_band,
        source_task_id: None,
        source_world_id: None,
        source_candidate_id: None,
    })
}

/// Classify observed deltas without turning one noisy measurement into a
/// statistically confirmed result.
pub fn classify_evidence(
    samples: &[f64],
    min_gain: f64,
    noise: Option<&NoiseModel>,
) -> EvidenceState {
    classify_evidence_with_looks(samples, min_gain, noise, 1)
}

/// Classify evidence using a Bonferroni-adjusted critical value for a planned
/// number of sequential looks (initial evaluation plus confirmations).
pub fn classify_evidence_sequential(
    samples: &[f64],
    min_gain: f64,
    noise: Option<&NoiseModel>,
    planned_looks: usize,
) -> EvidenceState {
    classify_evidence_with_looks(samples, min_gain, noise, planned_looks.max(1))
}

fn classify_evidence_with_looks(
    samples: &[f64],
    min_gain: f64,
    noise: Option<&NoiseModel>,
    planned_looks: usize,
) -> EvidenceState {
    if samples.is_empty() {
        return EvidenceState::Unknown;
    }

    let n = samples.len();
    let mean = samples.iter().sum::<f64>() / n as f64;
    let sample_stdev = if n >= 2 {
        let variance = samples
            .iter()
            .map(|value| (value - mean).powi(2))
            .sum::<f64>()
            / (n - 1) as f64;
        Some(variance.sqrt())
    } else {
        None
    };
    let adjusted_z = normal_quantile(1.0 - 0.025 / planned_looks as f64);
    let (sigma, critical) = match (sample_stdev, noise.map(|model| model.stdev)) {
        (Some(sample), Some(calibrated)) if sample >= calibrated => {
            (Some(sample), critical_95(n - 1) + adjusted_z - 1.96)
        }
        (Some(_), Some(calibrated)) => (Some(calibrated), adjusted_z),
        (Some(sample), None) => (Some(sample), critical_95(n - 1) + adjusted_z - 1.96),
        (None, Some(calibrated)) => (Some(calibrated), adjusted_z),
        (None, None) => (None, adjusted_z),
    };

    let Some(sigma) = sigma else {
        return EvidenceState::Point { mean };
    };
    let halfwidth = critical * sigma / (n as f64).sqrt();
    let lower = mean - halfwidth;
    let upper = mean + halfwidth;

    if lower > min_gain {
        EvidenceState::Gain { mean, lower, upper }
    } else if upper < min_gain {
        EvidenceState::NoGain { mean, lower, upper }
    } else {
        EvidenceState::Inconclusive { mean, lower, upper }
    }
}

/// Acklam's rational approximation to the inverse standard-normal CDF.
fn normal_quantile(probability: f64) -> f64 {
    let p = probability.clamp(1e-12, 1.0 - 1e-12);
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.383_577_518_672_69e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let low = 0.02425;
    let high = 1.0 - low;
    if p < low {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p > high {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// Compute the median of a non-empty finite sample.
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

/// Return a two-sided 95% Student-t critical value for small samples.
fn critical_95(degrees_of_freedom: usize) -> f64 {
    match degrees_of_freedom {
        1 => 12.706,
        2 => 4.303,
        3 => 3.182,
        4 => 2.776,
        5 => 2.571,
        6 => 2.447,
        7 => 2.365,
        8 => 2.306,
        9 => 2.262,
        10 => 2.228,
        11 => 2.201,
        12 => 2.179,
        13 => 2.160,
        14 => 2.145,
        15 => 2.131,
        16..=20 => 2.086,
        21..=30 => 2.042,
        _ => 1.96,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_sample_without_calibration_is_not_confirmed() {
        assert_eq!(
            classify_evidence(&[8.0], 3.0, None),
            EvidenceState::Point { mean: 8.0 }
        );
    }

    #[test]
    fn calibrated_noise_can_make_a_positive_point_inconclusive() {
        let noise = calibrate_noise(&[-5.0, 0.0, 5.0, 0.0]).unwrap();
        assert!(matches!(
            classify_evidence(&[8.0], 3.0, Some(&noise)),
            EvidenceState::Inconclusive { .. }
        ));
    }

    #[test]
    fn tight_replicates_confirm_gain_and_no_gain() {
        let gain = classify_evidence(&[8.0, 8.1, 7.9, 8.0], 3.0, None);
        assert!(gain.is_confirmed_gain());
        let no_gain = classify_evidence(&[0.1, -0.1, 0.0, 0.0], 3.0, None);
        assert!(no_gain.is_confirmed_no_gain());
    }

    #[test]
    fn planned_looks_use_a_more_conservative_threshold() {
        let noise = NoiseModel {
            n: 100,
            mean: 0.0,
            stdev: 1.0,
            robust_sigma: 1.0,
            ci95_halfwidth: 0.196,
            noise_band: 1.96,
            source_task_id: None,
            source_world_id: None,
            source_candidate_id: None,
        };
        let single = classify_evidence(&[5.2], 3.0, Some(&noise));
        let sequential = classify_evidence_sequential(&[5.2], 3.0, Some(&noise), 3);
        assert!(single.is_confirmed_gain());
        assert!(matches!(sequential, EvidenceState::Inconclusive { .. }));
        assert!((normal_quantile(0.975) - 1.96).abs() < 0.001);
        assert!((normal_quantile(1.0 - 0.025 / 3.0) - 2.394).abs() < 0.01);
    }
}
