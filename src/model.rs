use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::cost::CostConfig;

pub const CURRENT_SCHEMA_VERSION: u8 = 2;

#[derive(Debug, Error, PartialEq)]
pub enum ModelError {
    #[error("empty field `{0}`")]
    EmptyField(&'static str),
    #[error("non-finite number in `{0}`")]
    NonFinite(&'static str),
    #[error("out-of-range value in `{0}`")]
    OutOfRange(&'static str),
    #[error("candidate `{0}` has no evaluations")]
    MissingEvaluations(String),
    #[error("unsupported schema version {0}; expected {CURRENT_SCHEMA_VERSION}")]
    UnsupportedSchema(u8),
    #[error("evaluation `{0}` has negative cost")]
    NegativeCost(String),
    #[error("evaluation `{evaluation}` is scheduled before candidate `{candidate}`")]
    EvaluationBeforeCandidate {
        evaluation: String,
        candidate: String,
    },
    #[error("parent `{parent}` is not present in world `{world}`")]
    MissingParent { parent: String, world: String },
    #[error("parent `{parent}` must appear in an earlier round than `{child}`")]
    ParentNotEarlier { parent: String, child: String },
    #[error("duplicate candidate id `{0}`")]
    DuplicateCandidate(String),
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct LedgerRecord {
    #[serde(
        default = "default_schema_version",
        deserialize_with = "deserialize_null_schema_version"
    )]
    pub schema_version: u8,
    pub candidate_id: String,
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    #[serde(default)]
    pub day_index: Option<i64>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub ordinal: u32,
    pub name: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub route_family_id: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub origin: Origin,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub mechanism: MechanismRecord,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub evaluations: Vec<EvaluationRecord>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub submitted: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub rejected: bool,
    #[serde(
        default = "default_fail_class",
        deserialize_with = "deserialize_null_fail_class"
    )]
    pub fail_class: String,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub artifact_hash: Option<String>,
    #[serde(default)]
    pub seq: Option<u64>,
    #[serde(default)]
    pub prev_hash: Option<String>,
    #[serde(default)]
    pub record_hash: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub recorded_at: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub migration_notes: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub inspiration_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_lines: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_sketch: Option<DiffSketch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_genealogy: Option<FailureGenealogy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selection_propensity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub niche_id: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct EvaluationRecord {
    pub id: String,
    #[serde(
        default = "default_metric_name",
        deserialize_with = "deserialize_null_metric_name"
    )]
    pub metric_name: String,
    #[serde(default)]
    pub seed: Option<String>,
    #[serde(default)]
    pub round: Option<u32>,
    #[serde(default)]
    pub day_index: Option<i64>,
    #[serde(default)]
    pub value: Option<f64>,
    #[serde(default)]
    pub baseline_value: Option<f64>,
    #[serde(default)]
    pub delta: Option<f64>,
    #[serde(default = "default_cost", deserialize_with = "deserialize_null_cost")]
    pub cost_units: f64,
    #[serde(default)]
    pub input_tokens: Option<u64>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning_output_tokens: Option<u64>,
    #[serde(default)]
    pub eval_calls_attempted: Option<u64>,
    #[serde(default)]
    pub eval_calls_billed: Option<u64>,
    #[serde(default)]
    pub failed_calls: Option<u64>,
    #[serde(default)]
    pub wall_seconds: Option<f64>,
    #[serde(default)]
    pub gpu_seconds: Option<f64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "is_zero_u8"
    )]
    pub fidelity_rung: u8,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fidelity_fraction: Option<f64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub case_deltas: Vec<f64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "BTreeMap::is_empty"
    )]
    pub regime_deltas: BTreeMap<String, f64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "PairingSchedule::is_unpaired"
    )]
    pub pairing: PairingSchedule,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peak_memory_mb: Option<f64>,
}

/// Evaluation pairing schedule for paired common-random-numbers (CRN) runs.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PairingSchedule {
    #[default]
    Unpaired,
    PairedSequential,
    AbbaInterleaved,
}

impl PairingSchedule {
    /// Return true when the evaluation did not use a paired CRN schedule.
    pub fn is_unpaired(&self) -> bool {
        matches!(self, Self::Unpaired)
    }
}

/// File- and line-range coordinates of one diff hunk against the base artifact.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct HunkLocus {
    pub file: String,
    pub base_start: u32,
    pub base_len: u32,
    pub add_len: u32,
}

/// Structural diff fingerprint combining hunk loci, winnowing hashes, and symbol def/use sets.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct DiffSketch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_artifact_hash: Option<String>,
    pub patch_sha256: String,
    #[serde(default)]
    pub added_tokens_count: u32,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub hunks: Vec<HunkLocus>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub winnow_skel: Vec<u64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub winnow_lit: Vec<u64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub smh64: Vec<u64>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub global_defs: Vec<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub global_uses: Vec<String>,
}

/// Structured category for why a candidate failed or was constrained out.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FailureConstraintKind {
    #[default]
    InvariantViolated,
    RegimeRegression,
    ResourceCeiling,
    NegativeEpistasis,
    NoiseFloorSaturated,
}

/// Structured failure genealogy linking a failure mode to cases, limits, or code fingerprints.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct FailureGenealogy {
    pub kind: FailureConstraintKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failing_case_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_metric: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_observed: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_limit: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paired_family: Option<String>,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub winnow_core: Vec<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

impl Default for EvaluationRecord {
    fn default() -> Self {
        Self {
            id: String::new(),
            metric_name: default_metric_name(),
            seed: None,
            round: None,
            day_index: None,
            value: None,
            baseline_value: None,
            delta: None,
            cost_units: default_cost(),
            input_tokens: None,
            cache_read_input_tokens: None,
            output_tokens: None,
            reasoning_output_tokens: None,
            eval_calls_attempted: None,
            eval_calls_billed: None,
            failed_calls: None,
            wall_seconds: None,
            gpu_seconds: None,
            fidelity_rung: 0,
            fidelity_fraction: None,
            case_deltas: Vec::new(),
            regime_deltas: BTreeMap::new(),
            pairing: PairingSchedule::Unpaired,
            peak_memory_mb: None,
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct MechanismRecord {
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub intervention_point: Option<String>,
    #[serde(default)]
    pub causal_chain: Option<String>,
    #[serde(default)]
    pub core_operator: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub assumptions: Vec<String>,
    #[serde(default)]
    pub target_bottleneck: Option<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub tags: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub provenance: MechanismProvenance,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MechanismProvenance {
    Explicit,
    LegacyName,
    #[default]
    Unknown,
}

#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Origin {
    New,
    Refine,
    Repair,
    Combination,
    #[default]
    Unknown,
}

impl EvaluationRecord {
    /// Return the paired improvement delta without fabricating a value when
    /// an explicit delta, a value/baseline pair, and per-case deltas are all absent.
    pub fn resolved_delta(&self) -> Option<f64> {
        self.delta
            .or(match (self.value, self.baseline_value) {
                (Some(value), Some(baseline)) => Some(value - baseline),
                _ => None,
            })
            .or_else(|| {
                (!self.case_deltas.is_empty())
                    .then(|| self.case_deltas.iter().sum::<f64>() / self.case_deltas.len() as f64)
            })
    }

    /// Return the unbiased within-evaluation sample variance and degrees of
    /// freedom (`n - 1`) across per-case deltas when at least two finite
    /// case deltas are present.
    pub fn within_eval_variance(&self) -> Option<(f64, usize)> {
        let n = self.case_deltas.len();
        if n < 2 || !self.case_deltas.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mean = self.case_deltas.iter().sum::<f64>() / n as f64;
        let sse = self
            .case_deltas
            .iter()
            .map(|v| {
                let diff = v - mean;
                diff * diff
            })
            .sum::<f64>();
        let df = n - 1;
        let variance = sse / df as f64;
        variance.is_finite().then_some((variance, df))
    }

    /// Compute replay cost from real usage when present, otherwise fall back
    /// to the provider-neutral recorded cost unit.
    pub fn effective_cost(&self, config: Option<&CostConfig>) -> f64 {
        let Some(config) = config else {
            return self.cost_units;
        };
        let has_usage = self.input_tokens.is_some()
            || self.cache_read_input_tokens.is_some()
            || self.output_tokens.is_some()
            || self.eval_calls_attempted.is_some()
            || self.eval_calls_billed.is_some()
            || self.wall_seconds.is_some()
            || self.gpu_seconds.is_some();
        if !has_usage {
            return self.cost_units * config.fallback_cost_unit_weight;
        }
        let input = self.input_tokens.unwrap_or(0);
        let cache = self.cache_read_input_tokens.unwrap_or(0).min(input);
        let uncached = input.saturating_sub(cache);
        let eval_calls = self
            .eval_calls_billed
            .or(self.eval_calls_attempted)
            .unwrap_or(0);
        let raw = uncached as f64 * config.input_token_weight
            + cache as f64 * config.cache_read_input_weight
            + self.output_tokens.unwrap_or(0) as f64 * config.output_token_weight
            + eval_calls as f64 * config.eval_call_weight
            + self.wall_seconds.unwrap_or(0.0) * config.wall_second_weight
            + self.gpu_seconds.unwrap_or(0.0) * config.gpu_second_weight;
        raw / config.unit_scale
    }
}

impl MechanismRecord {
    /// Normalize the explicit signature, or fall back to a name-derived
    /// legacy signature when the provenance explicitly marks it as such.
    pub fn normalized_signature(&self, name: &str) -> Option<String> {
        self.signature
            .as_deref()
            .or_else(|| (self.provenance == MechanismProvenance::LegacyName).then_some(name))
            .and_then(normalize_text)
    }
}

impl LedgerRecord {
    /// Validate invariants that would make replay or miss accounting unsound.
    pub fn validate(&self) -> Result<(), ModelError> {
        for (field, value) in [
            ("candidate_id", self.candidate_id.as_str()),
            ("task_id", self.task_id.as_str()),
            ("world_id", self.world_id.as_str()),
            ("name", self.name.as_str()),
        ] {
            if value.trim().is_empty() {
                return Err(ModelError::EmptyField(field));
            }
        }
        if self.schema_version != CURRENT_SCHEMA_VERSION {
            return Err(ModelError::UnsupportedSchema(self.schema_version));
        }
        let chain_fields = [
            self.seq.is_some(),
            self.prev_hash.is_some(),
            self.record_hash.is_some(),
        ];
        if chain_fields.iter().any(|present| *present)
            && !chain_fields.iter().all(|present| *present)
        {
            return Err(ModelError::EmptyField("hash_chain_fields"));
        }
        if self.evaluations.is_empty() {
            return Err(ModelError::MissingEvaluations(self.candidate_id.clone()));
        }
        if let Some(propensity) = self.selection_propensity {
            if !propensity.is_finite() {
                return Err(ModelError::NonFinite("selection_propensity"));
            }
            if propensity <= 0.0 || propensity > 1.0 {
                return Err(ModelError::OutOfRange("selection_propensity"));
            }
        }
        if let Some(genealogy) = &self.failure_genealogy {
            for (field, value) in [
                ("failure_genealogy.worst_delta", genealogy.worst_delta),
                (
                    "failure_genealogy.resource_observed",
                    genealogy.resource_observed,
                ),
                ("failure_genealogy.resource_limit", genealogy.resource_limit),
            ] {
                if value.is_some_and(|number| !number.is_finite()) {
                    return Err(ModelError::NonFinite(field));
                }
            }
        }
        for evaluation in &self.evaluations {
            for (field, value) in [
                ("value", evaluation.value),
                ("baseline_value", evaluation.baseline_value),
                ("delta", evaluation.delta),
                ("cost_units", Some(evaluation.cost_units)),
                ("wall_seconds", evaluation.wall_seconds),
                ("gpu_seconds", evaluation.gpu_seconds),
            ] {
                if value.is_some_and(|number| !number.is_finite()) {
                    return Err(ModelError::NonFinite(field));
                }
            }
            if evaluation
                .case_deltas
                .iter()
                .any(|value| !value.is_finite())
            {
                return Err(ModelError::NonFinite("case_deltas"));
            }
            if evaluation
                .regime_deltas
                .values()
                .any(|value| !value.is_finite())
            {
                return Err(ModelError::NonFinite("regime_deltas"));
            }
            if let Some(fraction) = evaluation.fidelity_fraction {
                if !fraction.is_finite() {
                    return Err(ModelError::NonFinite("fidelity_fraction"));
                }
                if fraction <= 0.0 || fraction > 1.0 {
                    return Err(ModelError::OutOfRange("fidelity_fraction"));
                }
            }
            if let Some(memory_mb) = evaluation.peak_memory_mb {
                if !memory_mb.is_finite() {
                    return Err(ModelError::NonFinite("peak_memory_mb"));
                }
                if memory_mb < 0.0 {
                    return Err(ModelError::OutOfRange("peak_memory_mb"));
                }
            }
            if evaluation.cost_units < 0.0 {
                return Err(ModelError::NegativeCost(evaluation.id.clone()));
            }
            if evaluation
                .cache_read_input_tokens
                .zip(evaluation.input_tokens)
                .is_some_and(|(cache, input)| cache > input)
            {
                return Err(ModelError::EmptyField("cache_read_input_tokens"));
            }
            if evaluation.wall_seconds.is_some_and(|value| value < 0.0)
                || evaluation.gpu_seconds.is_some_and(|value| value < 0.0)
            {
                return Err(ModelError::NegativeCost(evaluation.id.clone()));
            }
            if evaluation.round.is_some_and(|round| round < self.round) {
                return Err(ModelError::EvaluationBeforeCandidate {
                    evaluation: evaluation.id.clone(),
                    candidate: self.candidate_id.clone(),
                });
            }
            if evaluation
                .resolved_delta()
                .is_some_and(|value| !value.is_finite())
            {
                return Err(ModelError::NonFinite("resolved_delta"));
            }
        }
        Ok(())
    }

    /// Return every numeric improvement delta attached to this candidate.
    pub fn deltas(&self) -> Vec<f64> {
        self.evaluations
            .iter()
            .filter_map(EvaluationRecord::resolved_delta)
            .filter(|value| value.is_finite())
            .collect()
    }

    /// A low-confidence family identity for legacy records or explicit family
    /// assignments for canonical records.
    pub fn resolved_family(&self) -> String {
        self.route_family_id
            .clone()
            .or_else(|| {
                self.mechanism
                    .normalized_signature(&self.name)
                    .map(|signature| format!("inferred:{signature}"))
            })
            .unwrap_or_else(|| format!("candidate:{}", self.candidate_id))
    }
}

/// Check parent links within each task/world partition.
pub fn validate_parent_links(records: &[LedgerRecord]) -> Result<(), ModelError> {
    let mut seen_ids = std::collections::HashSet::new();
    for record in records {
        if !seen_ids.insert(record.candidate_id.as_str()) {
            return Err(ModelError::DuplicateCandidate(record.candidate_id.clone()));
        }
    }
    let mut ids_by_world: BTreeMap<(&str, &str), Vec<&str>> = BTreeMap::new();
    for record in records {
        ids_by_world
            .entry((record.task_id.as_str(), record.world_id.as_str()))
            .or_default()
            .push(record.candidate_id.as_str());
    }
    let known: BTreeMap<(&str, &str), std::collections::HashSet<&str>> = ids_by_world
        .into_iter()
        .map(|(key, ids)| (key, ids.into_iter().collect()))
        .collect();
    let records_by_id: BTreeMap<&str, &LedgerRecord> = records
        .iter()
        .map(|record| (record.candidate_id.as_str(), record))
        .collect();

    for record in records {
        if let Some(parent) = record.parent_id.as_deref() {
            let world_ids = known
                .get(&(record.task_id.as_str(), record.world_id.as_str()))
                .expect("world was indexed");
            if !world_ids.contains(parent) {
                return Err(ModelError::MissingParent {
                    parent: parent.to_string(),
                    world: record.world_id.clone(),
                });
            }
            let parent_record = records_by_id[parent];
            if parent_record.round >= record.round {
                return Err(ModelError::ParentNotEarlier {
                    parent: parent.to_string(),
                    child: record.candidate_id.clone(),
                });
            }
        }
    }
    Ok(())
}

/// Lowercase and keep Unicode alphanumerics so Chinese mechanism labels survive.
pub fn normalize_text(input: &str) -> Option<String> {
    let normalized: String = input
        .chars()
        .flat_map(char::to_lowercase)
        .filter(|character| character.is_alphanumeric())
        .collect();
    (!normalized.is_empty()).then_some(normalized)
}

/// Split a mechanism description into comparable lexical tokens, emitting
/// adjacent character bigrams for contiguous CJK runs and camelCase/digit
/// sub-parts for ASCII identifiers while preserving full lowercase words.
pub fn tokens(input: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let mut latin_buf = String::new();
    let mut cjk_buf: Vec<char> = Vec::new();

    let flush_latin = |buf: &mut String, out: &mut std::collections::BTreeSet<String>| {
        if !buf.is_empty() {
            let raw = std::mem::take(buf);
            out.insert(raw.to_lowercase());
            let parts = split_camel_and_digit_parts(&raw);
            if parts.len() > 1 {
                for part in parts {
                    if part.chars().count() >= 2 {
                        out.insert(part);
                    }
                }
            }
        }
    };
    let flush_cjk = |buf: &mut Vec<char>, out: &mut std::collections::BTreeSet<String>| {
        if buf.len() == 1 {
            out.insert(buf[0].to_string());
        } else if buf.len() >= 2 {
            for window in buf.windows(2) {
                let mut bigram = String::with_capacity(window[0].len_utf8() + window[1].len_utf8());
                bigram.push(window[0]);
                bigram.push(window[1]);
                out.insert(bigram);
            }
        }
        buf.clear();
    };

    for character in input.chars() {
        if is_cjk(character) {
            flush_latin(&mut latin_buf, &mut out);
            for lowered in character.to_lowercase() {
                cjk_buf.push(lowered);
            }
        } else if character.is_alphanumeric() {
            flush_cjk(&mut cjk_buf, &mut out);
            latin_buf.push(character);
        } else {
            flush_latin(&mut latin_buf, &mut out);
            flush_cjk(&mut cjk_buf, &mut out);
        }
    }
    flush_latin(&mut latin_buf, &mut out);
    flush_cjk(&mut cjk_buf, &mut out);
    out
}

/// Extract meaningful split sub-tokens from an identifier or signature for
/// rename detection, dropping pure numbers and version tags like `v1`/`v2`.
pub fn identifier_tokens(input: &str) -> std::collections::BTreeSet<String> {
    let mut out = std::collections::BTreeSet::new();
    let mut buf = String::new();
    let flush = |b: &mut String, set: &mut std::collections::BTreeSet<String>| {
        if b.is_empty() {
            return;
        }
        let raw = std::mem::take(b);
        for part in split_camel_and_digit_parts(&raw) {
            let is_version = part.starts_with('v')
                && part.len() >= 2
                && part[1..].chars().all(|ch| ch.is_ascii_digit());
            let is_digits = part.chars().all(|ch| ch.is_ascii_digit());
            if part.chars().count() >= 2 && !is_digits && !is_version {
                set.insert(part);
            }
        }
    };

    for ch in input.chars() {
        if is_cjk(ch) {
            flush(&mut buf, &mut out);
            // Include CJK chars handled via bigram elsewhere; keep single runs
            // out of ASCII rename tokens unless mixed.
        } else if ch.is_alphanumeric() {
            buf.push(ch);
        } else {
            flush(&mut buf, &mut out);
        }
    }
    flush(&mut buf, &mut out);
    out
}

/// Split an ASCII/Latin identifier on camelCase, acronym, and alpha/digit boundaries.
fn split_camel_and_digit_parts(raw: &str) -> Vec<String> {
    let chars: Vec<char> = raw.chars().collect();
    if chars.is_empty() {
        return Vec::new();
    }
    let mut parts = Vec::new();
    let mut start = 0usize;
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        let next = chars.get(i + 1).copied();
        let lower_to_upper = prev.is_lowercase() && curr.is_uppercase();
        let acronym_end =
            prev.is_uppercase() && curr.is_uppercase() && next.is_some_and(char::is_lowercase);
        let alpha_digit_swap = prev.is_alphabetic() != curr.is_alphabetic();
        if lower_to_upper || acronym_end || alpha_digit_swap {
            let seg: String = chars[start..i]
                .iter()
                .flat_map(|c| c.to_lowercase())
                .collect();
            if !seg.is_empty() {
                parts.push(seg);
            }
            start = i;
        }
    }
    let tail: String = chars[start..]
        .iter()
        .flat_map(|c| c.to_lowercase())
        .collect();
    if !tail.is_empty() {
        parts.push(tail);
    }
    parts
}

/// Return true for generic legacy probe placeholders that carry little or no
/// algorithmic mechanism identity (e.g. `cand1`, `bench81b`, `grade-local`).
pub fn is_generic_placeholder_name(name: &str) -> bool {
    let Some(norm) = normalize_text(name) else {
        return true;
    };
    const EXACT: [&str; 8] = [
        "gradelocal",
        "nogo",
        "synth",
        "compile",
        "oracle",
        "leaderboard",
        "census",
        "unknown",
    ];
    if EXACT.contains(&norm.as_str()) {
        return true;
    }
    const NUMBERED_PREFIXES: [&str; 9] = [
        "holdout", "round", "bench", "combo", "cand", "hold", "run", "test", "probe",
    ];
    for prefix in NUMBERED_PREFIXES {
        if let Some(rest) = norm.strip_prefix(prefix) {
            if matches!(prefix, "test" | "probe") && rest.is_empty() {
                return true;
            }
            if is_digits_plus_optional_letter(rest) {
                return true;
            }
        }
    }
    false
}

fn is_digits_plus_optional_letter(rest: &str) -> bool {
    let chars: Vec<char> = rest.chars().collect();
    if chars.is_empty() {
        return false;
    }
    let digit_end = chars
        .iter()
        .position(|ch| !ch.is_ascii_digit())
        .unwrap_or(chars.len());
    if digit_end == 0 {
        return false;
    }
    digit_end == chars.len() || (digit_end + 1 == chars.len() && chars[digit_end].is_alphabetic())
}

/// Parse a `LedgerRecord` JSON payload with field-path diagnostics on errors.
pub fn parse_ledger_record_json(raw: &str) -> Result<LedgerRecord, String> {
    parse_json_with_field_diagnostics(raw, "ledger record")
}

/// Deserialize a JSON string into `T`, enriching failures with the exact
/// offending field path when possible.
pub fn parse_json_with_field_diagnostics<T: serde::de::DeserializeOwned>(
    raw: &str,
    kind: &str,
) -> Result<T, String> {
    let value: serde_json::Value =
        serde_json::from_str(raw).map_err(|error| format!("invalid {kind} JSON: {error}"))?;
    serde_json::from_value(value.clone()).map_err(|error| {
        let hints = collect_ledger_field_hints(&value);
        if hints.is_empty() {
            format!("parse {kind}: {error}")
        } else {
            format!("parse {kind}: {} (serde: {error})", hints.join("; "))
        }
    })
}

fn collect_ledger_field_hints(value: &serde_json::Value) -> Vec<String> {
    let mut hints = Vec::new();
    let Some(obj) = value.as_object() else {
        hints.push(format!(
            "root: expected JSON object, got {}",
            json_type(value)
        ));
        return hints;
    };
    for req in ["candidate_id", "task_id", "world_id", "name"] {
        match obj.get(req) {
            None => hints.push(format!("missing required field '{req}'")),
            Some(v) if !v.is_string() => hints.push(format!(
                "field '{req}': expected string, got {}",
                json_type(v)
            )),
            _ => {}
        }
    }
    match obj.get("round") {
        None => hints.push("missing required field 'round'".to_string()),
        Some(v) if !v.is_u64() => hints.push(format!(
            "field 'round': expected non-negative integer, got {}",
            json_type(v)
        )),
        _ => {}
    }
    for (field, expected) in [
        ("schema_version", "u64"),
        ("ordinal", "u64"),
        ("submitted", "bool"),
        ("rejected", "bool"),
        ("fail_class", "string"),
        ("origin", "string"),
        ("source", "opt_string"),
        ("artifact_hash", "opt_string"),
        ("parent_id", "opt_string"),
        ("route_family_id", "opt_string"),
        ("diff_lines", "u64"),
        ("selection_propensity", "number"),
        ("niche_id", "opt_string"),
    ] {
        if let Some(v) = obj.get(field) {
            if let Some(msg) = check_field_type(field, v, expected) {
                hints.push(msg);
            }
        }
    }
    if let Some(v) = obj.get("inspiration_ids") {
        if !v.is_null() && !v.is_array() {
            hints.push(format!(
                "field 'inspiration_ids': expected array or null, got {}",
                json_type(v)
            ));
        } else if let Some(arr) = v.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                if !item.is_string() {
                    hints.push(format!(
                        "field 'inspiration_ids[{idx}]': expected string, got {}",
                        json_type(item)
                    ));
                }
            }
        }
    }
    for ofield in ["diff_sketch", "failure_genealogy"] {
        if let Some(v) = obj.get(ofield) {
            if !v.is_null() && !v.is_object() {
                hints.push(format!(
                    "field '{ofield}': expected object or null, got {}",
                    json_type(v)
                ));
            }
        }
    }
    if let Some(mech) = obj.get("mechanism") {
        if !mech.is_null() && !mech.is_object() {
            hints.push(format!(
                "field 'mechanism': expected object or null, got {}",
                json_type(mech)
            ));
        } else if let Some(mobj) = mech.as_object() {
            for sfield in [
                "signature",
                "description",
                "intervention_point",
                "causal_chain",
                "core_operator",
                "target_bottleneck",
            ] {
                if let Some(v) = mobj.get(sfield) {
                    if let Some(msg) =
                        check_field_type(&format!("mechanism.{sfield}"), v, "opt_string")
                    {
                        hints.push(msg);
                    }
                }
            }
        }
    }
    if let Some(evals) = obj.get("evaluations") {
        if !evals.is_null() && !evals.is_array() {
            hints.push(format!(
                "field 'evaluations': expected array or null, got {}",
                json_type(evals)
            ));
        } else if let Some(arr) = evals.as_array() {
            for (idx, item) in arr.iter().enumerate() {
                let prefix = format!("evaluations[{idx}]");
                let Some(eobj) = item.as_object() else {
                    hints.push(format!(
                        "field '{prefix}': expected object, got {}",
                        json_type(item)
                    ));
                    continue;
                };
                match eobj.get("id") {
                    None => hints.push(format!("missing required field '{prefix}.id'")),
                    Some(v) if !v.is_string() => hints.push(format!(
                        "field '{prefix}.id': expected string, got {}",
                        json_type(v)
                    )),
                    _ => {}
                }
                for nfield in [
                    "delta",
                    "value",
                    "baseline_value",
                    "wall_seconds",
                    "gpu_seconds",
                    "fidelity_fraction",
                    "peak_memory_mb",
                ] {
                    if let Some(v) = eobj.get(nfield) {
                        if !v.is_null() && !v.is_number() {
                            hints.push(format!(
                                "field '{prefix}.{nfield}': expected number or null, got {}",
                                json_type(v)
                            ));
                        }
                    }
                }
                if let Some(v) = eobj.get("fidelity_rung") {
                    if !v.is_null() && !v.is_u64() {
                        hints.push(format!(
                            "field '{prefix}.fidelity_rung': expected non-negative integer or null, got {}",
                            json_type(v)
                        ));
                    }
                }
                if let Some(v) = eobj.get("pairing") {
                    if !v.is_null() && !v.is_string() {
                        hints.push(format!(
                            "field '{prefix}.pairing': expected string or null, got {}",
                            json_type(v)
                        ));
                    }
                }
                if let Some(v) = eobj.get("case_deltas") {
                    if !v.is_null() && !v.is_array() {
                        hints.push(format!(
                            "field '{prefix}.case_deltas': expected array or null, got {}",
                            json_type(v)
                        ));
                    } else if let Some(arr) = v.as_array() {
                        for (case_idx, case_val) in arr.iter().enumerate() {
                            if !case_val.is_number() {
                                hints.push(format!(
                                    "field '{prefix}.case_deltas[{case_idx}]': expected number, got {}",
                                    json_type(case_val)
                                ));
                            }
                        }
                    }
                }
                if let Some(v) = eobj.get("regime_deltas") {
                    if !v.is_null() && !v.is_object() {
                        hints.push(format!(
                            "field '{prefix}.regime_deltas': expected object or null, got {}",
                            json_type(v)
                        ));
                    } else if let Some(map) = v.as_object() {
                        for (regime, rval) in map {
                            if !rval.is_number() {
                                hints.push(format!(
                                    "field '{prefix}.regime_deltas.{regime}': expected number, got {}",
                                    json_type(rval)
                                ));
                            }
                        }
                    }
                }
                if let Some(v) = eobj.get("cost_units") {
                    if !v.is_null() && !v.is_number() {
                        hints.push(format!(
                            "field '{prefix}.cost_units': expected number or null, got {}",
                            json_type(v)
                        ));
                    }
                }
            }
        }
    }
    hints
}

fn check_field_type(path: &str, value: &serde_json::Value, expected: &str) -> Option<String> {
    if value.is_null() {
        return None;
    }
    let ok = match expected {
        "u64" => value.is_u64(),
        "number" => value.is_number(),
        "bool" => value.is_boolean(),
        "string" | "opt_string" => value.is_string(),
        _ => true,
    };
    if ok {
        None
    } else {
        let label = if expected == "opt_string" {
            "string or null"
        } else {
            expected
        };
        Some(format!(
            "field '{path}': expected {label}, got {}",
            json_type(value)
        ))
    }
}

fn json_type(value: &serde_json::Value) -> &'static str {
    match value {
        serde_json::Value::Null => "null",
        serde_json::Value::Bool(_) => "boolean",
        serde_json::Value::Number(_) => "number",
        serde_json::Value::String(_) => "string",
        serde_json::Value::Array(_) => "array",
        serde_json::Value::Object(_) => "object",
    }
}

/// Deserialize explicit JSON `null` as `T::default()` while keeping normal
/// deserialization for non-null values.
pub(crate) fn deserialize_null_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: Deserializer<'de>,
    T: Default + Deserialize<'de>,
{
    Ok(Option::<T>::deserialize(deserializer)?.unwrap_or_default())
}

fn deserialize_null_schema_version<'de, D>(deserializer: D) -> Result<u8, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<u8>::deserialize(deserializer)?.unwrap_or(CURRENT_SCHEMA_VERSION))
}

fn deserialize_null_fail_class<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_else(default_fail_class))
}

fn deserialize_null_metric_name<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<String>::deserialize(deserializer)?.unwrap_or_else(default_metric_name))
}

fn deserialize_null_cost<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(Option::<f64>::deserialize(deserializer)?.unwrap_or_else(default_cost))
}

/// Match CJK unified ideographs and common extension blocks.
fn is_cjk(character: char) -> bool {
    matches!(
        character,
        '\u{3400}'..='\u{4DBF}'
            | '\u{4E00}'..='\u{9FFF}'
            | '\u{F900}'..='\u{FAFF}'
            | '\u{20000}'..='\u{2A6DF}'
    )
}

/// Deterministic content-derived identifier suitable for local ledger rows.
pub fn stable_id(prefix: &str, parts: &[&str]) -> String {
    let mut hasher = Sha256::new();
    for part in parts {
        hasher.update(part.as_bytes());
        hasher.update([0]);
    }
    let digest = format!("{:x}", hasher.finalize());
    format!("{prefix}-{}", &digest[..32])
}

/// Predicate for `#[serde(skip_serializing_if = "is_zero_u8")]` so default zero fields are omitted.
fn is_zero_u8(v: &u8) -> bool {
    *v == 0
}

fn default_schema_version() -> u8 {
    CURRENT_SCHEMA_VERSION
}

fn default_metric_name() -> String {
    "gain_pct".to_string()
}

fn default_cost() -> f64 {
    1.0
}

fn default_fail_class() -> String {
    "unknown".to_string()
}

#[cfg(test)]
pub(crate) fn current_test_record(candidate_id: &str, name: &str) -> LedgerRecord {
    LedgerRecord {
        schema_version: CURRENT_SCHEMA_VERSION,
        candidate_id: candidate_id.to_string(),
        task_id: "task".to_string(),
        world_id: "world".to_string(),
        round: 1,
        day_index: None,
        ordinal: 0,
        name: name.to_string(),
        parent_id: None,
        route_family_id: Some(format!("family:{candidate_id}")),
        origin: Origin::New,
        mechanism: MechanismRecord::default(),
        evaluations: vec![EvaluationRecord {
            id: format!("{candidate_id}:eval-0"),
            round: Some(1),
            delta: Some(1.0),
            ..EvaluationRecord::default()
        }],
        submitted: false,
        rejected: false,
        fail_class: "unknown".to_string(),
        source: None,
        artifact_hash: None,
        seq: None,
        prev_hash: None,
        record_hash: None,
        actor: None,
        recorded_at: None,
        migration_notes: Vec::new(),
        inspiration_ids: Vec::new(),
        diff_lines: None,
        diff_sketch: None,
        failure_genealogy: None,
        selection_propensity: None,
        niche_id: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_duplicate_candidate_ids() {
        let first = current_test_record("same", "a");
        let second = current_test_record("same", "b");
        assert_eq!(
            validate_parent_links(&[first, second]),
            Err(ModelError::DuplicateCandidate("same".to_string()))
        );
    }

    #[test]
    fn rejects_parent_from_another_world() {
        let mut child = current_test_record("child", "child");
        child.parent_id = Some("parent".to_string());
        child.world_id = "world-b".to_string();
        let parent = current_test_record("parent", "parent");
        assert_eq!(
            validate_parent_links(&[parent, child]),
            Err(ModelError::MissingParent {
                parent: "parent".to_string(),
                world: "world-b".to_string()
            })
        );
    }

    #[test]
    fn rejects_parent_that_is_not_from_an_earlier_round() {
        let parent = current_test_record("parent", "parent");
        let mut child = current_test_record("child", "child");
        child.parent_id = Some("parent".to_string());
        assert_eq!(
            validate_parent_links(&[parent, child]),
            Err(ModelError::ParentNotEarlier {
                parent: "parent".to_string(),
                child: "child".to_string()
            })
        );
    }

    #[test]
    fn tokens_preserves_ascii_words_and_generates_cjk_bigrams() {
        let english = tokens("Cache-Trie Prefetch v2");
        assert!(english.contains("cache"));
        assert!(english.contains("trie"));
        assert!(english.contains("prefetch"));
        assert!(english.contains("v2"));

        let left = tokens("用哈希表做增量去重");
        let right = tokens("哈希表增量去重优化");
        let intersection = left.intersection(&right).count() as f64;
        let union = left.union(&right).count() as f64;
        let jaccard = intersection / union;
        assert!(
            jaccard > 0.4,
            "expected CJK bigram Jaccard > 0.4, got {jaccard:.3} ({left:?} vs {right:?})"
        );
    }

    #[test]
    fn deserializes_null_optional_default_fields() {
        let raw = r#"{
            "schema_version": null,
            "candidate_id": "c1",
            "task_id": "t1",
            "world_id": "w1",
            "round": 1,
            "ordinal": null,
            "name": "cand-a",
            "origin": null,
            "submitted": null,
            "rejected": null,
            "fail_class": null,
            "mechanism": {"signature": "sig", "tags": null, "assumptions": null, "provenance": null},
            "evaluations": [{"id": "e0", "metric_name": null, "delta": 1.5, "cost_units": null}]
        }"#;
        let record = parse_ledger_record_json(raw).expect("null defaults should deserialize");
        assert_eq!(record.schema_version, CURRENT_SCHEMA_VERSION);
        assert_eq!(record.fail_class, "unknown");
        assert_eq!(record.evaluations[0].metric_name, "gain_pct");
        assert_eq!(record.evaluations[0].cost_units, 1.0);
        assert!(record.validate().is_ok());
    }

    #[test]
    fn field_diagnostics_reports_exact_field_path() {
        let raw = r#"{
            "candidate_id": "c1",
            "task_id": "t1",
            "world_id": "w1",
            "round": 1,
            "name": "cand-a",
            "fail_class": 123,
            "evaluations": [{"id": "e0", "delta": "bad"}]
        }"#;
        let err = parse_ledger_record_json(raw).unwrap_err();
        assert!(err.contains("field 'fail_class'"), "err={err}");
        assert!(err.contains("field 'evaluations[0].delta'"), "err={err}");
    }

    #[test]
    fn camel_case_tokens_and_placeholder_detection() {
        let a = identifier_tokens("seenBA");
        let b = identifier_tokens("seenBACache");
        assert!(a.contains("seen") && a.contains("ba"), "a={a:?}");
        assert!(
            b.contains("seen") && b.contains("ba") && b.contains("cache"),
            "b={b:?}"
        );
        assert!(is_generic_placeholder_name("cand1"));
        assert!(is_generic_placeholder_name("bench81b"));
        assert!(is_generic_placeholder_name("grade-local"));
        assert!(is_generic_placeholder_name("NO-GO"));
        assert!(!is_generic_placeholder_name("paged-block-table"));
        assert!(!is_generic_placeholder_name("seenBA"));
    }

    #[test]
    fn existing_multi_world_v2_ledger_preserves_valid_hash_chain() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("examples/multi_world_noisy_ledger.jsonl");
        let records = crate::load_ledger(&path).expect("v2 example ledger should load cleanly");
        assert!(!records.is_empty());
        let report = crate::chain::verify_chain(&records);
        assert_eq!(
            report.status,
            crate::chain::ChainStatus::Valid,
            "hash chain errors: {:?}",
            report.errors
        );
        assert_eq!(report.hashed_records, records.len());
    }

    #[test]
    fn case_deltas_compute_resolved_delta_and_within_eval_variance() {
        let mut eval = EvaluationRecord {
            id: "c1:e0".to_string(),
            case_deltas: vec![1.0, 3.0, 5.0],
            ..EvaluationRecord::default()
        };
        assert_eq!(eval.resolved_delta(), Some(3.0));
        assert_eq!(eval.within_eval_variance(), Some((4.0, 2)));

        // Explicit delta still takes precedence over case_deltas.
        eval.delta = Some(9.5);
        assert_eq!(eval.resolved_delta(), Some(9.5));

        // Single-case or non-finite case_deltas yield None for within-eval variance.
        let single = EvaluationRecord {
            id: "c1:e1".to_string(),
            case_deltas: vec![2.5],
            ..EvaluationRecord::default()
        };
        assert_eq!(single.resolved_delta(), Some(2.5));
        assert_eq!(single.within_eval_variance(), None);

        let non_finite = EvaluationRecord {
            id: "c1:e2".to_string(),
            case_deltas: vec![1.0, f64::NAN],
            ..EvaluationRecord::default()
        };
        assert_eq!(non_finite.within_eval_variance(), None);
    }

    #[test]
    fn validates_new_v3_fields_for_finiteness_and_ranges() {
        let base = current_test_record("c1", "cand");
        assert!(base.validate().is_ok());

        // Non-finite case_deltas rejected.
        let mut bad_case = base.clone();
        bad_case.evaluations[0].case_deltas = vec![1.0, f64::INFINITY];
        assert_eq!(
            bad_case.validate(),
            Err(ModelError::NonFinite("case_deltas"))
        );

        // Non-finite regime_deltas rejected.
        let mut bad_regime = base.clone();
        bad_regime.evaluations[0]
            .regime_deltas
            .insert("long_ctx".to_string(), f64::NAN);
        assert_eq!(
            bad_regime.validate(),
            Err(ModelError::NonFinite("regime_deltas"))
        );

        // fidelity_fraction must be finite and in (0.0, 1.0].
        for (value, expected) in [
            (f64::NAN, Err(ModelError::NonFinite("fidelity_fraction"))),
            (0.0, Err(ModelError::OutOfRange("fidelity_fraction"))),
            (-0.25, Err(ModelError::OutOfRange("fidelity_fraction"))),
            (1.01, Err(ModelError::OutOfRange("fidelity_fraction"))),
            (0.25, Ok(())),
            (1.0, Ok(())),
        ] {
            let mut rec = base.clone();
            rec.evaluations[0].fidelity_fraction = Some(value);
            assert_eq!(rec.validate(), expected, "fidelity_fraction={value}");
        }

        // peak_memory_mb must be finite and >= 0.0.
        for (value, expected) in [
            (f64::INFINITY, Err(ModelError::NonFinite("peak_memory_mb"))),
            (-0.1, Err(ModelError::OutOfRange("peak_memory_mb"))),
            (0.0, Ok(())),
            (4096.5, Ok(())),
        ] {
            let mut rec = base.clone();
            rec.evaluations[0].peak_memory_mb = Some(value);
            assert_eq!(rec.validate(), expected, "peak_memory_mb={value}");
        }

        // selection_propensity must be finite and in (0.0, 1.0].
        for (value, expected) in [
            (
                f64::NEG_INFINITY,
                Err(ModelError::NonFinite("selection_propensity")),
            ),
            (0.0, Err(ModelError::OutOfRange("selection_propensity"))),
            (-0.5, Err(ModelError::OutOfRange("selection_propensity"))),
            (1.5, Err(ModelError::OutOfRange("selection_propensity"))),
            (0.5, Ok(())),
            (1.0, Ok(())),
        ] {
            let mut rec = base.clone();
            rec.selection_propensity = Some(value);
            assert_eq!(rec.validate(), expected, "selection_propensity={value}");
        }
    }

    #[test]
    fn default_new_fields_are_omitted_from_serialized_json() {
        let record = current_test_record("c1", "cand");
        let serialized = serde_json::to_string(&record).expect("serialize record");
        for omitted in [
            "inspiration_ids",
            "diff_lines",
            "diff_sketch",
            "failure_genealogy",
            "selection_propensity",
            "niche_id",
            "fidelity_rung",
            "fidelity_fraction",
            "case_deltas",
            "regime_deltas",
            "pairing",
            "peak_memory_mb",
        ] {
            assert!(
                !serialized.contains(omitted),
                "default field `{omitted}` should be omitted from JSON: {serialized}"
            );
        }
    }
}
