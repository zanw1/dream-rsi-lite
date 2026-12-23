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
    #[serde(default = "default_calibration_method")]
    pub calibration_method: String,
    #[serde(default = "default_confidence_tier")]
    pub confidence_tier: String,
}

fn default_calibration_method() -> String {
    "paired_replicates".to_string()
}

fn default_confidence_tier() -> String {
    "calibrated".to_string()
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
    let critical = student_t_critical(n - 1, 0.05);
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
        calibration_method: default_calibration_method(),
        confidence_tier: default_confidence_tier(),
    })
}

/// Estimate a low-confidence proxy noise model from pairwise differences of
/// non-placeholder records sharing the same normalized signature within a task.
pub fn estimate_proxy_noise_from_repeated_signatures(
    records: &[crate::model::LedgerRecord],
    task_filter: Option<&str>,
) -> Result<NoiseModel> {
    use std::collections::BTreeMap;

    let mut groups: BTreeMap<(&str, String), Vec<f64>> = BTreeMap::new();
    for record in records {
        if task_filter.is_some_and(|task| record.task_id != task) {
            continue;
        }
        if crate::model::is_generic_placeholder_name(&record.name) {
            continue;
        }
        let Some(sig) = record.mechanism.normalized_signature(&record.name) else {
            continue;
        };
        let deltas = record.deltas();
        if deltas.is_empty() {
            continue;
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        groups
            .entry((record.task_id.as_str(), sig))
            .or_default()
            .push(mean);
    }

    let mut diffs = Vec::new();
    for values in groups.into_values() {
        if values.len() < 2 {
            continue;
        }
        for pair in values.windows(2) {
            let scaled = (pair[1] - pair[0]) / std::f64::consts::SQRT_2;
            if scaled.is_finite() {
                diffs.push(scaled);
                diffs.push(-scaled);
            }
        }
    }
    if diffs.len() < 4 {
        bail!(
            "found {} non-placeholder repeated-signature pair(s); at least 2 pairs are required for proxy noise estimation",
            diffs.len() / 2
        );
    }
    let mut model = calibrate_noise(&diffs)?;
    model.source_task_id = task_filter.map(ToOwned::to_owned);
    model.source_candidate_id = Some("proxy:repeated-signatures".to_string());
    model.calibration_method = "repeated_signature_proxy".to_string();
    model.confidence_tier = "low_confidence_proxy".to_string();
    Ok(model)
}

/// Estimate a coarse low-confidence proxy noise band from the central
/// distribution (median ± 3*IQR) of a task's recorded numeric deltas.
pub fn estimate_proxy_noise_from_task_distribution(
    records: &[crate::model::LedgerRecord],
    task_id: &str,
) -> Result<NoiseModel> {
    let mut values: Vec<f64> = records
        .iter()
        .filter(|record| record.task_id == task_id)
        .flat_map(|record| record.deltas())
        .filter(|value| value.is_finite())
        .collect();
    if values.len() < 4 {
        bail!(
            "task `{task_id}` has {} numeric delta(s); at least 4 are required for task-band proxy estimation",
            values.len()
        );
    }
    values.sort_by(f64::total_cmp);
    let q1 = values[(values.len() - 1) / 4];
    let q3 = values[((values.len() - 1) * 3) / 4];
    let iqr = (q3 - q1).max(0.0);
    let med = median(&values);
    let filtered: Vec<f64> = if iqr > 0.0 {
        let low = med - 3.0 * iqr;
        let high = med + 3.0 * iqr;
        let kept: Vec<f64> = values
            .iter()
            .copied()
            .filter(|v| *v >= low && *v <= high)
            .collect();
        if kept.len() >= 4 {
            kept
        } else {
            values.clone()
        }
    } else {
        values.clone()
    };

    let mut model = calibrate_noise(&filtered)?;
    model.mean = 0.0;
    let deviations: Vec<f64> = filtered
        .iter()
        .map(|v| (v - median(&filtered)).abs())
        .collect();
    let mad_sigma = 1.4826 * median(&deviations);
    model.robust_sigma = mad_sigma;
    let effective_sigma = if mad_sigma > 0.0 {
        mad_sigma
    } else {
        model.stdev
    };
    let critical = student_t_critical(filtered.len().saturating_sub(1).max(1), 0.05);
    model.ci95_halfwidth = critical * effective_sigma / (filtered.len() as f64).sqrt();
    model.noise_band = critical * effective_sigma;
    model.source_task_id = Some(task_id.to_string());
    model.source_candidate_id = Some(format!("proxy:task-band:{task_id}"));
    model.calibration_method = "task_distribution_proxy".to_string();
    model.confidence_tier = "low_confidence_proxy".to_string();
    Ok(model)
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
    let two_sided_alpha = 0.05 / planned_looks as f64;
    let calibrated = noise.map(|model| {
        (
            model.stdev.max(model.robust_sigma),
            model.n.saturating_sub(1).max(1),
        )
    });
    let chosen = match (sample_stdev, calibrated) {
        (Some(sample), Some((cal_sigma, _))) if sample >= cal_sigma => Some((
            sample,
            t_or_normal_critical((n - 1).max(1), two_sided_alpha),
        )),
        (Some(_), Some((cal_sigma, cal_df))) => {
            Some((cal_sigma, t_or_normal_critical(cal_df, two_sided_alpha)))
        }
        (Some(sample), None) => Some((
            sample,
            t_or_normal_critical((n - 1).max(1), two_sided_alpha),
        )),
        (None, Some((cal_sigma, cal_df))) => {
            Some((cal_sigma, t_or_normal_critical(cal_df, two_sided_alpha)))
        }
        (None, None) => None,
    };

    let Some((sigma, critical)) = chosen else {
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

/// Use the normal limit for very large degrees of freedom and exact Student-t
/// quantiles otherwise.
fn t_or_normal_critical(degrees_of_freedom: usize, two_sided_alpha: f64) -> f64 {
    let alpha = two_sided_alpha.clamp(1e-12, 0.999_999);
    if degrees_of_freedom >= 1000 {
        normal_quantile(1.0 - alpha / 2.0)
    } else {
        student_t_critical(degrees_of_freedom, alpha)
    }
}

/// Compute the exact two-sided Student-t critical value `t_{df, 1 - alpha/2}`
/// without external statistical dependencies.
pub fn student_t_critical(degrees_of_freedom: usize, two_sided_alpha: f64) -> f64 {
    let df = degrees_of_freedom.max(1);
    let alpha = two_sided_alpha.clamp(1e-12, 0.999_999);
    if df == 1 {
        return 1.0 / (std::f64::consts::FRAC_PI_2 * alpha).tan();
    }
    if df == 2 {
        let one_minus = 1.0 - alpha;
        return (2.0 * one_minus * one_minus / (alpha * (2.0 - alpha))).sqrt();
    }

    let df_f = df as f64;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while two_sided_t_pvalue(hi, df_f) > alpha && hi < 1e9 {
        hi *= 2.0;
    }
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        if two_sided_t_pvalue(mid, df_f) > alpha {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Two-sided Student-t survival probability `P(|T_df| >= t)` via the
/// regularized incomplete beta function.
fn two_sided_t_pvalue(t: f64, df: f64) -> f64 {
    let x = df / (df + t * t);
    regularized_incomplete_beta(df * 0.5, 0.5, x)
}

/// Regularized incomplete beta function `I_x(a, b)` using Lanczos `ln_gamma`
/// and Lentz's continued fraction with symmetry transformation.
fn regularized_incomplete_beta(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let ln_bt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

/// Modified Lentz continued fraction for the incomplete beta function.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITERS: usize = 200;
    const EPS: f64 = 1e-14;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITERS {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() <= EPS {
            break;
        }
    }
    h
}

/// Lanczos approximation (g=7, 9 coefficients) to `ln(Gamma(z))` for `z > 0`.
fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let g = 7.0_f64;
    if z < 0.5 {
        std::f64::consts::PI.ln() - (std::f64::consts::PI * z).sin().ln() - ln_gamma(1.0 - z)
    } else {
        let z = z - 1.0;
        let mut x = COEFFS[0];
        for (index, coeff) in COEFFS.iter().enumerate().skip(1) {
            x += coeff / (z + index as f64);
        }
        let t = z + g + 0.5;
        0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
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
            calibration_method: "paired_replicates".to_string(),
            confidence_tier: "calibrated".to_string(),
        };
        let single = classify_evidence(&[5.2], 3.0, Some(&noise));
        let sequential = classify_evidence_sequential(&[5.2], 3.0, Some(&noise), 3);
        assert!(single.is_confirmed_gain());
        assert!(matches!(sequential, EvidenceState::Inconclusive { .. }));
        assert!((normal_quantile(0.975) - 1.96).abs() < 0.001);
        assert!((normal_quantile(1.0 - 0.025 / 3.0) - 2.394).abs() < 0.01);
    }

    #[test]
    fn exact_student_t_critical_matches_standard_tables() {
        let cases = [
            (1, 0.05, 12.706),
            (1, 0.05 / 3.0, 38.188),
            (2, 0.05, 4.303),
            (2, 0.05 / 3.0, 7.649),
            (5, 0.05, 2.571),
            (5, 0.05 / 3.0, 3.534),
            (10, 0.05, 2.228),
            (10, 0.05 / 3.0, 2.870),
            (100, 0.05, 1.984),
        ];
        for (df, alpha, expected) in cases {
            let actual = student_t_critical(df, alpha);
            assert!(
                (actual - expected).abs() < 1e-3,
                "df={df}, alpha={alpha}: expected {expected}, got {actual}"
            );
        }
    }

    #[test]
    fn proxy_noise_estimators_mark_low_confidence() {
        use crate::model::{current_test_record, MechanismProvenance};

        let make = |id: &str, name: &str, delta: f64| {
            let mut r = current_test_record(id, name);
            r.mechanism.signature = Some(name.to_string());
            r.mechanism.provenance = MechanismProvenance::LegacyName;
            r.evaluations[0].delta = Some(delta);
            r
        };
        let records = vec![
            make("1", "rbitPhase", 0.0),
            make("2", "rbitPhase", 0.3),
            make("3", "seenBA", -1.7),
            make("4", "seenBA", -1.5),
            make("5", "cand1", 0.2),
            make("6", "cand2", -0.1),
        ];
        let rep_proxy = estimate_proxy_noise_from_repeated_signatures(&records, None).unwrap();
        assert_eq!(rep_proxy.confidence_tier, "low_confidence_proxy");
        assert_eq!(rep_proxy.calibration_method, "repeated_signature_proxy");

        let band_proxy = estimate_proxy_noise_from_task_distribution(&records, "task").unwrap();
        assert_eq!(band_proxy.confidence_tier, "low_confidence_proxy");
        assert_eq!(band_proxy.calibration_method, "task_distribution_proxy");
    }
}
