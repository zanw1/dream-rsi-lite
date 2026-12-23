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

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
pub struct SequentialConfig {
    pub alpha: f64,
    pub beta: f64,
    pub reject_below: Option<f64>,
    pub nig_scale_c: f64,
    pub min_promote_probes: usize,
}

impl Default for SequentialConfig {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            beta: 0.05,
            reject_below: None,
            nig_scale_c: 1.2,
            min_promote_probes: 2,
        }
    }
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

/// Compute the always-valid Normal-Inverse-Gamma (NIG) confidence sequence
/// halfwidth with a variance-inflation guard that drops an underestimated
/// calibrated prior when empirical sample variance exceeds it.
pub fn nig_confidence_sequence_halfwidth(
    samples: &[f64],
    cal_sigma_df: Option<(f64, usize)>,
    c: f64,
    alpha: f64,
) -> Option<f64> {
    if samples.is_empty()
        || !c.is_finite()
        || c <= 0.0
        || !alpha.is_finite()
        || samples.iter().any(|x| !x.is_finite())
    {
        return None;
    }

    let n = samples.len();
    let nf = n as f64;
    let mean = samples.iter().sum::<f64>() / nf;
    let sse: f64 = samples
        .iter()
        .map(|x| {
            let diff = x - mean;
            diff * diff
        })
        .sum();

    let (nu_eff, sig0) = match cal_sigma_df {
        Some((cs, df)) if cs.is_finite() && cs >= 0.0 && df > 0 => {
            let sample_var = if n >= 2 { sse / (nf - 1.0) } else { 0.0 };
            if n >= 2 && sample_var > 2.25 * cs * cs {
                (0.0, 0.0)
            } else {
                let eff_cs = if n >= 2 {
                    cs.max(sample_var.sqrt())
                } else {
                    cs
                };
                (df as f64, eff_cs)
            }
        }
        _ => (0.0, 0.0),
    };

    let dof = nu_eff + nf;
    let rn = 1.0 + nf * c * c;
    let qn = (rn.sqrt() / alpha.clamp(1e-12, 0.5)).powf(2.0 / dof);
    if !qn.is_finite() || qn >= rn {
        return None;
    }

    let an = nu_eff * sig0 * sig0 + sse;
    let hw_sq = (an / nf) * (qn - 1.0) / (1.0 - qn / rn);
    Some(hw_sq.max(0.0).sqrt())
}

/// Classify sequential evidence via Variance-Adaptive SPRT (VA-SPRT) paired
/// with an always-valid NIG confidence sequence, deterministic `d0` null anchor,
/// and variance-inflation guard.
pub fn classify_evidence_va_sprt(
    samples: &[f64],
    has_intraprobe_crn_df: bool,
    min_gain: f64,
    noise: Option<&NoiseModel>,
    cfg: &SequentialConfig,
) -> (EvidenceState, Option<f64>) {
    if samples.is_empty() || samples.iter().any(|x| !x.is_finite()) {
        return (EvidenceState::Unknown, None);
    }

    let n = samples.len();
    let nf = n as f64;
    let mean = samples.iter().sum::<f64>() / nf;
    if noise.is_none() && n == 1 && !has_intraprobe_crn_df {
        return (EvidenceState::Point { mean }, None);
    }

    let d0 = cfg.reject_below.unwrap_or_else(|| match noise {
        Some(m) => min_gain - 1.5 * m.stdev.max(m.robust_sigma).max(1e-6),
        None => 0.0_f64.min(min_gain - 1e-6),
    });
    let d1 = min_gain;

    let sse: f64 = samples
        .iter()
        .map(|x| {
            let diff = x - mean;
            diff * diff
        })
        .sum();
    let cal = noise.map(|m| (m.stdev.max(m.robust_sigma), m.n.saturating_sub(1).max(1)));
    let sample_var = if n >= 2 { sse / (nf - 1.0) } else { 0.0 };
    let inflated = cal.is_some_and(|(cs, _)| n >= 2 && sample_var > 2.25 * cs * cs);
    let (nu_eff, sig2_eff) = if let Some((cs, df)) = cal {
        if inflated {
            (0.0, 0.0)
        } else {
            let eff_cs = if n >= 2 {
                cs.max(sample_var.sqrt())
            } else {
                cs
            };
            (df as f64, eff_cs * eff_cs)
        }
    } else {
        (0.0, 0.0)
    };

    let prior_ss = nu_eff * sig2_eff;
    let d0_pos = (mean - d0).max(0.0);
    let d1_neg = (d1 - mean).max(0.0);
    let ss0 = sse + nf * d0_pos * d0_pos;
    let ss1 = sse + nf * d1_neg * d1_neg;
    let dof = if nu_eff == 0.0 {
        (nf - 1.0).max(1.0)
    } else {
        nu_eff + nf
    };
    let llr = if prior_ss + ss1 > 1e-15 && d1 > d0 {
        0.5 * dof * ((prior_ss + ss0).max(1e-15) / (prior_ss + ss1)).ln()
    } else {
        0.0
    };

    let hw = nig_confidence_sequence_halfwidth(samples, cal, cfg.nig_scale_c, cfg.alpha)
        .unwrap_or(f64::INFINITY);
    let lower = mean - hw;
    let upper = mean + hw;

    let can_promote = n >= cfg.min_promote_probes || has_intraprobe_crn_df;
    let alpha = cfg.alpha.clamp(1e-12, 0.5);
    let beta = cfg.beta.clamp(1e-12, 0.5);
    let b_hi = ((1.0 - beta) / alpha).ln();
    let b_lo = (beta / (1.0 - alpha)).ln();

    let state = if can_promote && llr >= b_hi && lower > d0 {
        EvidenceState::Gain { mean, lower, upper }
    } else if (n >= 2 || noise.is_some()) && (llr <= b_lo || upper < min_gain) {
        EvidenceState::NoGain { mean, lower, upper }
    } else {
        EvidenceState::Inconclusive { mean, lower, upper }
    };
    (state, Some(llr))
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

    fn calibrated_sigma_one_noise() -> NoiseModel {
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
    fn va_sprt_conjunctive_gate_keeps_borderline_inconclusive_and_promotes_clear_gain() {
        let noise = calibrated_sigma_one_noise();
        let cfg = SequentialConfig::default();

        // (a) [3.0, 3.1, 2.9] with cal_sig=1.0, n=30, min_gain=3.0 stays Inconclusive
        let (borderline, llr_border) =
            classify_evidence_va_sprt(&[3.0, 3.1, 2.9], false, 3.0, Some(&noise), &cfg);
        assert!(llr_border.is_some());
        assert!(
            matches!(borderline, EvidenceState::Inconclusive { lower, .. } if lower <= 1.5),
            "expected Inconclusive for borderline [3.0, 3.1, 2.9], got {borderline:?}"
        );

        // (b) [3.5, 3.6, 3.4] promotes to Gain with un-clamped [lower, upper]
        let (clear, llr_clear) =
            classify_evidence_va_sprt(&[3.5, 3.6, 3.4], false, 3.0, Some(&noise), &cfg);
        assert!(llr_clear.unwrap() >= ((1.0 - cfg.beta) / cfg.alpha).ln());
        assert!(
            matches!(clear, EvidenceState::Gain { mean, lower, upper } if (mean - 3.5).abs() < 1e-9 && lower > 1.5 && lower < 3.0 && upper > 3.5),
            "expected Gain with un-clamped CI for [3.5, 3.6, 3.4], got {clear:?}"
        );
    }

    #[test]
    fn va_sprt_single_probe_requires_abba_intraprobe_crn_df_to_promote() {
        let noise = calibrated_sigma_one_noise();
        let cfg = SequentialConfig::default();

        // (c) n=1 without ABBA intraprobe CRN df cannot promote even at [8.0]
        let (unpaired_single, llr_unpaired) =
            classify_evidence_va_sprt(&[8.0], false, 3.0, Some(&noise), &cfg);
        assert!(llr_unpaired.is_some());
        assert!(
            matches!(unpaired_single, EvidenceState::Inconclusive { .. }),
            "single unpaired probe must not promote, got {unpaired_single:?}"
        );

        // (d) n=1 WITH has_intraprobe_crn_df=true promotes on clear gain
        let (abba_single, llr_abba) =
            classify_evidence_va_sprt(&[8.0], true, 3.0, Some(&noise), &cfg);
        assert!(llr_abba.is_some());
        assert!(
            abba_single.is_confirmed_gain(),
            "single ABBA probe with clear gain should promote, got {abba_single:?}"
        );
    }

    #[test]
    fn va_sprt_variance_inflation_guard_drops_prior_and_stays_inconclusive() {
        let noise = calibrated_sigma_one_noise();
        let cfg = SequentialConfig::default();

        // (e) variance-inflated [10.0, -4.0] has sample variance 98 >> 1^2,
        // so prior nu_eff drops to 0 and evidence stays Inconclusive.
        assert!(nig_confidence_sequence_halfwidth(
            &[10.0, -4.0],
            Some((1.0, 29)),
            cfg.nig_scale_c,
            cfg.alpha
        )
        .is_none());

        let (inflated, llr) =
            classify_evidence_va_sprt(&[10.0, -4.0], false, 3.0, Some(&noise), &cfg);
        assert!(
            matches!(inflated, EvidenceState::Inconclusive { lower, upper, .. } if lower.is_infinite() && upper.is_infinite()),
            "expected Inconclusive with infinite NIG CS under variance inflation, got {inflated:?}"
        );
        assert!(llr.unwrap().abs() < 0.2);

        // Zero-variance uncalibrated rejection at d0 yields finite negative LLR and NoGain.
        let (zero_var_rej, llr_zero) =
            classify_evidence_va_sprt(&[0.0, 0.0], false, 3.0, None, &cfg);
        assert!(llr_zero.unwrap().is_finite());
        assert!(zero_var_rej.is_confirmed_no_gain());
    }

    #[test]
    fn va_sprt_one_sided_llr_is_monotone_and_tolerates_normal_sampling_jitter() {
        let cfg = SequentialConfig::default();
        // Matches `kv-d1-champ` calibration on examples/multi_world_noisy_ledger.jsonl.
        let noise = calibrate_noise(&[-0.3, 0.2, -0.1, 0.2]).unwrap();

        // `paged-arena-v2` ([4.6, 4.9, 4.4], mean=4.633, s^2=0.0633 vs cs^2=0.0600, 1.055x jitter)
        // must promote with finite CI and high positive LLR.
        let (paged_state, paged_llr) =
            classify_evidence_va_sprt(&[4.6, 4.9, 4.4], false, 3.0, Some(&noise), &cfg);
        assert!(
            matches!(paged_state, EvidenceState::Gain { lower, upper, .. } if lower.is_finite() && upper.is_finite() && lower > 3.0),
            "expected Gain with finite CI for paged-arena-v2, got {paged_state:?}"
        );
        let paged_llr = paged_llr.unwrap();
        assert!(
            paged_llr > 8.0,
            "expected large positive LLR, got {paged_llr}"
        );

        // One-sided LLR must be strictly monotone across means below d0 and above d1.
        let (_, llr_neg) = classify_evidence_va_sprt(&[-1.8, -1.5], false, 3.0, Some(&noise), &cfg);
        let (_, llr_low) = classify_evidence_va_sprt(&[1.2, 0.9], false, 3.0, Some(&noise), &cfg);
        let (_, llr_mid) =
            classify_evidence_va_sprt(&[3.0, 2.9, 3.1], false, 3.0, Some(&noise), &cfg);
        let (_, llr_hi) =
            classify_evidence_va_sprt(&[7.1, 6.9, 7.4], false, 3.0, Some(&noise), &cfg);
        assert!(
            llr_neg.unwrap() < llr_low.unwrap()
                && llr_low.unwrap() < llr_mid.unwrap()
                && llr_mid.unwrap() < paged_llr
                && paged_llr < llr_hi.unwrap(),
            "LLR must be strictly monotone: neg={llr_neg:?} low={llr_low:?} mid={llr_mid:?} paged={paged_llr} hi={llr_hi:?}"
        );
    }
}
