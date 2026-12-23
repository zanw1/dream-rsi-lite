use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::model::{stable_id, tokens, LedgerRecord, MechanismProvenance, MechanismRecord, Origin};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateIntake {
    #[serde(default)]
    pub candidate_id: Option<String>,
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    #[serde(default)]
    pub day_index: Option<i64>,
    #[serde(default)]
    pub ordinal: u32,
    pub name: String,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub route_family_id: Option<String>,
    #[serde(default)]
    pub origin: Origin,
    #[serde(default)]
    pub mechanism: MechanismRecord,
    #[serde(default)]
    pub artifact_hash: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AdmissionPolicy {
    pub near_threshold: f64,
    pub strict_near: bool,
}

impl Default for AdmissionPolicy {
    fn default() -> Self {
        Self {
            near_threshold: 0.85,
            strict_near: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AdmissionStatus {
    Allow,
    Review,
    Reject,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct AdmissionDecision {
    pub gate_version: String,
    pub policy: AdmissionPolicy,
    pub status: AdmissionStatus,
    pub candidate_id: String,
    pub normalized_signature: Option<String>,
    pub exact_artifact_matches: Vec<String>,
    pub exact_signature_matches: Vec<String>,
    pub near_matches: Vec<NearMatch>,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NearMatch {
    pub candidate_id: String,
    pub name: String,
    pub similarity: f64,
    pub same_world: bool,
}

/// Apply the pre-execution hard gate against the existing append-only history.
pub fn decide_admission(
    records: &[LedgerRecord],
    candidate: &CandidateIntake,
    policy: &AdmissionPolicy,
) -> AdmissionDecision {
    let signature = (candidate.mechanism.provenance == MechanismProvenance::Explicit)
        .then(|| candidate.mechanism.normalized_signature(&candidate.name))
        .flatten();
    let candidate_id = candidate.candidate_id.clone().unwrap_or_else(|| {
        stable_id(
            "cand",
            &[
                &candidate.task_id,
                &candidate.world_id,
                &candidate.round.to_string(),
                &candidate.ordinal.to_string(),
                &candidate.name,
                candidate.artifact_hash.as_deref().unwrap_or(""),
            ],
        )
    });
    let mut reasons = Vec::new();
    let mut warnings = Vec::new();
    let mut exact_artifact_matches = Vec::new();
    let mut exact_signature_matches = Vec::new();
    let mut near_matches = Vec::new();

    if records
        .iter()
        .any(|record| record.candidate_id == candidate_id)
    {
        reasons.push("candidate_id_already_exists".to_string());
    }
    let Some(signature_value) = signature.clone() else {
        reasons.push("missing_explicit_mechanism_signature".to_string());
        return AdmissionDecision {
            gate_version: "mechanism-gate-v1".to_string(),
            policy: policy.clone(),
            status: AdmissionStatus::Reject,
            candidate_id,
            normalized_signature: None,
            exact_artifact_matches,
            exact_signature_matches,
            near_matches,
            reasons,
            warnings,
        };
    };

    let parent = candidate.parent_id.as_deref().and_then(|parent_id| {
        records.iter().find(|record| {
            record.task_id == candidate.task_id
                && record.world_id == candidate.world_id
                && record.candidate_id == parent_id
        })
    });
    if let Some(parent_id) = candidate.parent_id.as_deref() {
        match parent {
            Some(parent) if parent.round < candidate.round => {}
            Some(_) => reasons.push("parent_is_not_from_an_earlier_round".to_string()),
            None => reasons.push("parent_not_found_in_same_world".to_string()),
        }
        if parent_id.is_empty() {
            reasons.push("empty_parent_id".to_string());
        }
    } else if matches!(candidate.origin, Origin::Repair | Origin::Refine) {
        reasons.push("repair_or_refine_requires_parent".to_string());
    }

    let candidate_tokens = mechanism_tokens(
        &candidate.name,
        candidate
            .mechanism
            .signature
            .as_deref()
            .unwrap_or(candidate.name.as_str()),
        &candidate.mechanism,
    );
    let candidate_core = mechanism_core_tokens(
        candidate
            .mechanism
            .signature
            .as_deref()
            .unwrap_or(candidate.name.as_str()),
        &candidate.mechanism,
    );
    for record in records
        .iter()
        .filter(|record| record.task_id == candidate.task_id)
    {
        let same_world = record.world_id == candidate.world_id;
        let record_signature = record.mechanism.normalized_signature(&record.name);
        if candidate.artifact_hash.is_some() && candidate.artifact_hash == record.artifact_hash {
            if same_world {
                exact_artifact_matches.push(record.candidate_id.clone());
            } else {
                warnings.push(format!(
                    "artifact_hash_seen_in_other_world:{}",
                    record.candidate_id
                ));
            }
        }
        if record.mechanism.provenance == MechanismProvenance::Explicit
            && record_signature.as_deref() == Some(signature_value.as_str())
        {
            exact_signature_matches.push(record.candidate_id.clone());
        } else if record_signature.as_deref() == Some(signature_value.as_str()) {
            warnings.push(format!(
                "legacy_name_matches_signature:{}",
                record.candidate_id
            ));
        }

        if record_signature.is_none() {
            continue;
        }
        let record_tokens = mechanism_tokens(
            &record.name,
            record
                .mechanism
                .signature
                .as_deref()
                .unwrap_or(record.name.as_str()),
            &record.mechanism,
        );
        let record_core = mechanism_core_tokens(
            record
                .mechanism
                .signature
                .as_deref()
                .unwrap_or(record.name.as_str()),
            &record.mechanism,
        );
        let similarity =
            jaccard(&candidate_tokens, &record_tokens).max(jaccard(&candidate_core, &record_core));
        let intentional_variant = matches!(candidate.origin, Origin::Repair | Origin::Refine)
            && candidate.parent_id.as_deref() == Some(record.candidate_id.as_str());
        if similarity >= policy.near_threshold.clamp(0.0, 1.0)
            && record_signature.as_deref() != Some(signature_value.as_str())
            && !intentional_variant
        {
            near_matches.push(NearMatch {
                candidate_id: record.candidate_id.clone(),
                name: record.name.clone(),
                similarity,
                same_world,
            });
        }
    }
    near_matches.sort_by(|left, right| right.similarity.total_cmp(&left.similarity));
    near_matches.truncate(20);
    exact_signature_matches.sort();
    exact_artifact_matches.sort();

    if !exact_artifact_matches.is_empty() {
        reasons.push("exact_artifact_duplicate_in_same_world".to_string());
    }
    if !exact_signature_matches.is_empty()
        && matches!(
            candidate.origin,
            Origin::New | Origin::Combination | Origin::Unknown
        )
    {
        let same_world = records.iter().any(|record| {
            record.world_id == candidate.world_id
                && exact_signature_matches.contains(&record.candidate_id)
        });
        if same_world {
            reasons.push("exact_signature_duplicate_in_same_world".to_string());
        } else {
            warnings.push("same_mechanism_signature_seen_in_other_world".to_string());
        }
    }
    if candidate.artifact_hash.is_none() {
        warnings.push("artifact_hash_missing".to_string());
    }

    let nearest = near_matches
        .iter()
        .find(|entry| entry.same_world)
        .or_else(|| near_matches.first());
    if let Some(entry) = nearest {
        if policy.strict_near {
            reasons.push(format!(
                "near_duplicate:{:.3}:{}",
                entry.similarity, entry.candidate_id
            ));
        } else {
            warnings.push(format!(
                "near_duplicate_review_required:{:.3}:{}",
                entry.similarity, entry.candidate_id
            ));
        }
    }

    let status = if !reasons.is_empty() {
        AdmissionStatus::Reject
    } else if !near_matches.is_empty() {
        AdmissionStatus::Review
    } else {
        AdmissionStatus::Allow
    };
    AdmissionDecision {
        gate_version: "mechanism-gate-v1".to_string(),
        policy: policy.clone(),
        status,
        candidate_id,
        normalized_signature: signature,
        exact_artifact_matches,
        exact_signature_matches,
        near_matches,
        reasons,
        warnings,
    }
}

fn mechanism_tokens(name: &str, signature: &str, mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut output = tokens(name);
    output.extend(mechanism_core_tokens(signature, mechanism));
    output.extend(mechanism.tags.iter().flat_map(|tag| tokens(tag)));
    output
}

fn mechanism_core_tokens(signature: &str, mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut output = BTreeSet::new();
    output.extend(tokens(signature));
    if let Some(description) = mechanism.description.as_deref() {
        output.extend(tokens(description));
    }
    for field in [
        mechanism.intervention_point.as_deref(),
        mechanism.causal_chain.as_deref(),
        mechanism.core_operator.as_deref(),
        mechanism.target_bottleneck.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        output.extend(tokens(field));
    }
    output.extend(
        mechanism
            .assumptions
            .iter()
            .flat_map(|assumption| tokens(assumption)),
    );
    output
}

fn jaccard(left: &BTreeSet<String>, right: &BTreeSet<String>) -> f64 {
    let union = left.union(right).count();
    if union == 0 {
        0.0
    } else {
        left.intersection(right).count() as f64 / union as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, MechanismProvenance};

    fn intake(name: &str, origin: Origin) -> CandidateIntake {
        CandidateIntake {
            candidate_id: None,
            task_id: "task".to_string(),
            world_id: "world".to_string(),
            round: 2,
            day_index: None,
            ordinal: 0,
            name: name.to_string(),
            parent_id: None,
            route_family_id: Some("family".to_string()),
            origin,
            mechanism: MechanismRecord {
                signature: Some(name.to_string()),
                description: Some(name.to_string()),
                provenance: MechanismProvenance::Explicit,
                ..MechanismRecord::default()
            },
            artifact_hash: None,
            source: None,
        }
    }

    #[test]
    fn exact_signature_rejects_a_new_duplicate() {
        let mut existing = current_test_record("old", "cache-trie");
        existing.mechanism.signature = Some("cache-trie".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        let decision = decide_admission(
            &[existing],
            &intake("cache trie", Origin::New),
            &AdmissionPolicy::default(),
        );
        assert_eq!(decision.status, AdmissionStatus::Reject);
        assert!(decision
            .reasons
            .contains(&"exact_signature_duplicate_in_same_world".to_string()));
    }

    #[test]
    fn near_duplicate_requires_review_unless_strict() {
        let mut existing = current_test_record("old", "segment tree range add");
        existing.mechanism.signature = Some("segment tree range add".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        let mut candidate = intake("segment tree range update", Origin::New);
        candidate.mechanism.signature = Some("segment tree range update".to_string());
        let decision = decide_admission(
            &[existing.clone()],
            &candidate,
            &AdmissionPolicy {
                near_threshold: 0.4,
                strict_near: false,
            },
        );
        assert_eq!(decision.status, AdmissionStatus::Review);
        let strict = decide_admission(
            &[existing],
            &candidate,
            &AdmissionPolicy {
                near_threshold: 0.4,
                strict_near: true,
            },
        );
        assert_eq!(strict.status, AdmissionStatus::Reject);
    }

    #[test]
    fn prefetch_variant_is_flagged_for_human_review() {
        let mut existing = current_test_record("old", "prefetch-v1");
        existing.mechanism.signature = Some("prefetch-next-line".to_string());
        existing.mechanism.description = Some("prefetch the next cache line".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        let mut candidate = intake("prefetch next line v2", Origin::New);
        candidate.mechanism.signature = Some("prefetch next line v2".to_string());
        candidate.mechanism.description = Some("prefetch next line".to_string());
        let decision = decide_admission(
            &[existing],
            &candidate,
            &AdmissionPolicy {
                near_threshold: 0.4,
                strict_near: false,
            },
        );
        assert_eq!(decision.status, AdmissionStatus::Review, "{decision:?}");
    }

    #[test]
    fn chinese_near_duplicate_triggers_review() {
        let mut existing = current_test_record("old-zh", "哈希表增量去重");
        existing.mechanism.signature = Some("hash-dedup-incremental".to_string());
        existing.mechanism.description = Some("用哈希表做增量去重".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;

        let mut candidate = intake("哈希表增量去重优化", Origin::New);
        candidate.mechanism.signature = Some("hash-dedup-incremental-opt".to_string());
        candidate.mechanism.description = Some("哈希表增量去重优化".to_string());
        let decision = decide_admission(
            &[existing],
            &candidate,
            &AdmissionPolicy {
                near_threshold: 0.4,
                strict_near: false,
            },
        );
        assert_eq!(decision.status, AdmissionStatus::Review, "{decision:?}");
        assert!(!decision.near_matches.is_empty());
    }
}
