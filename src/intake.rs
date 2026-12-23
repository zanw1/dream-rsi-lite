use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::model::{
    deserialize_null_default, identifier_tokens, is_generic_placeholder_name, normalize_text,
    stable_id, tokens, LedgerRecord, MechanismProvenance, MechanismRecord, Origin,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CandidateIntake {
    #[serde(default)]
    pub candidate_id: Option<String>,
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
            near_threshold: 0.65,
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
    pub legacy_signature_matches: Vec<String>,
    pub near_matches: Vec<NearMatch>,
    pub top_matches: Vec<NearMatch>,
    pub reasons: Vec<String>,
    pub warnings: Vec<String>,
    pub info: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NearMatch {
    pub candidate_id: String,
    pub name: String,
    pub similarity: f64,
    pub same_world: bool,
    pub channel: String,
    pub rejected: bool,
    pub fail_class: String,
    pub matched_signature: Option<String>,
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
    let mut info = Vec::new();
    let mut exact_artifact_matches = Vec::new();
    let mut exact_signature_matches = Vec::new();
    let mut legacy_signature_matches = Vec::new();
    let mut near_matches = Vec::new();
    let mut all_scored = Vec::new();

    if records
        .iter()
        .any(|record| record.candidate_id == candidate_id)
    {
        reasons.push("candidate_id_already_exists".to_string());
    }
    let Some(signature_value) = signature.clone() else {
        reasons.push("missing_explicit_mechanism_signature".to_string());
        return AdmissionDecision {
            gate_version: "mechanism-gate-v2".to_string(),
            policy: policy.clone(),
            status: AdmissionStatus::Reject,
            candidate_id,
            normalized_signature: None,
            exact_artifact_matches,
            exact_signature_matches,
            legacy_signature_matches,
            near_matches,
            top_matches: Vec::new(),
            reasons,
            warnings,
            info,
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

    let is_new_origin = matches!(
        candidate.origin,
        Origin::New | Origin::Combination | Origin::Unknown
    );
    let candidate_norm_name = normalize_text(&candidate.name);
    let threshold = policy.near_threshold.clamp(0.0, 1.0);

    for record in records
        .iter()
        .filter(|record| record.task_id == candidate.task_id)
    {
        let same_world = record.world_id == candidate.world_id;
        let record_signature = record.mechanism.normalized_signature(&record.name);
        let record_norm_name = normalize_text(&record.name);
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

        let explicit_exact = record.mechanism.provenance == MechanismProvenance::Explicit
            && record_signature.as_deref() == Some(signature_value.as_str());
        let legacy_exact = !explicit_exact
            && (record_signature.as_deref() == Some(signature_value.as_str())
                || (candidate_norm_name.is_some()
                    && candidate_norm_name == record_norm_name
                    && candidate_norm_name
                        .as_deref()
                        .is_some_and(|n| !is_generic_placeholder_name(n))));

        if explicit_exact {
            exact_signature_matches.push(record.candidate_id.clone());
        } else if legacy_exact {
            legacy_signature_matches.push(record.candidate_id.clone());
            all_scored.push(NearMatch {
                candidate_id: record.candidate_id.clone(),
                name: record.name.clone(),
                similarity: 1.0,
                same_world,
                channel: "exact_legacy".to_string(),
                rejected: record.rejected,
                fail_class: record.fail_class.clone(),
                matched_signature: record_signature.clone(),
            });
            continue;
        }

        if record_signature.is_none() && record_norm_name.is_none() {
            continue;
        }
        let intentional_variant = matches!(candidate.origin, Origin::Repair | Origin::Refine)
            && candidate.parent_id.as_deref() == Some(record.candidate_id.as_str());
        if intentional_variant {
            continue;
        }

        let (similarity, channel) = compute_pair_similarity(candidate, record);
        if similarity > 0.0 {
            let entry = NearMatch {
                candidate_id: record.candidate_id.clone(),
                name: record.name.clone(),
                similarity,
                same_world,
                channel: channel.to_string(),
                rejected: record.rejected,
                fail_class: record.fail_class.clone(),
                matched_signature: record_signature.clone(),
            };
            all_scored.push(entry.clone());
            if similarity >= threshold && !explicit_exact {
                near_matches.push(entry);
            }
        }
    }

    all_scored.sort_by(|left, right| {
        right
            .similarity
            .total_cmp(&left.similarity)
            .then_with(|| right.same_world.cmp(&left.same_world))
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    let top_matches: Vec<NearMatch> = all_scored.into_iter().take(3).collect();

    near_matches.sort_by(|left, right| {
        right
            .similarity
            .total_cmp(&left.similarity)
            .then_with(|| right.same_world.cmp(&left.same_world))
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    near_matches.truncate(20);
    exact_signature_matches.sort();
    legacy_signature_matches.sort();
    exact_artifact_matches.sort();

    if !exact_artifact_matches.is_empty() {
        reasons.push("exact_artifact_duplicate_in_same_world".to_string());
    }
    if !exact_signature_matches.is_empty() && is_new_origin {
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
    if !legacy_signature_matches.is_empty() && is_new_origin {
        let first = &legacy_signature_matches[0];
        if policy.strict_near {
            reasons.push(format!("legacy_signature_duplicate:{first}"));
        } else {
            warnings.push(format!("legacy_signature_match_review_required:{first}"));
        }
    }
    if candidate.artifact_hash.is_none() {
        info.push("artifact_hash_missing (normal at planning stage)".to_string());
    }

    let nearest = near_matches
        .iter()
        .find(|entry| entry.same_world)
        .or_else(|| near_matches.first());
    if let Some(entry) = nearest {
        if policy.strict_near {
            reasons.push(format!(
                "near_duplicate:{:.3}:{}:{}",
                entry.similarity, entry.channel, entry.candidate_id
            ));
        } else {
            warnings.push(format!(
                "near_duplicate_review_required:{:.3}:{}:{}",
                entry.similarity, entry.channel, entry.candidate_id
            ));
        }
    }

    let needs_legacy_review = !legacy_signature_matches.is_empty() && is_new_origin;
    let status = if !reasons.is_empty() {
        AdmissionStatus::Reject
    } else if !near_matches.is_empty() || needs_legacy_review {
        AdmissionStatus::Review
    } else {
        AdmissionStatus::Allow
    };
    AdmissionDecision {
        gate_version: "mechanism-gate-v2".to_string(),
        policy: policy.clone(),
        status,
        candidate_id,
        normalized_signature: signature,
        exact_artifact_matches,
        exact_signature_matches,
        legacy_signature_matches,
        near_matches,
        top_matches,
        reasons,
        warnings,
        info,
    }
}

/// Compute multi-channel similarity across mechanism tokens, description Dice
/// overlap, and camelCase/prefix identifier rename heuristics.
fn compute_pair_similarity(
    candidate: &CandidateIntake,
    record: &LedgerRecord,
) -> (f64, &'static str) {
    let cand_sig = candidate
        .mechanism
        .signature
        .as_deref()
        .unwrap_or(candidate.name.as_str());
    let rec_sig = record
        .mechanism
        .signature
        .as_deref()
        .unwrap_or(record.name.as_str());

    let cand_tokens = mechanism_tokens(&candidate.name, cand_sig, &candidate.mechanism);
    let rec_tokens = mechanism_tokens(&record.name, rec_sig, &record.mechanism);
    let cand_core = mechanism_core_tokens(cand_sig, &candidate.mechanism);
    let rec_core = mechanism_core_tokens(rec_sig, &record.mechanism);

    let mut best_score = jaccard(&cand_tokens, &rec_tokens).max(jaccard(&cand_core, &rec_core));
    let mut best_channel = "mechanism_jaccard";

    // Channel B: description + operator Dice overlap (requires >= 3 shared tokens).
    let cand_desc = description_tokens(&candidate.mechanism);
    let rec_desc = description_tokens(&record.mechanism);
    if !cand_desc.is_empty() && !rec_desc.is_empty() {
        let overlap = cand_desc.intersection(&rec_desc).count();
        if overlap >= 3 {
            let dice = (2.0 * overlap as f64) / (cand_desc.len() + rec_desc.len()) as f64;
            if dice > best_score {
                best_score = dice;
                best_channel = "description_overlap";
            }
        }
    }

    // Channel C: identifier rename / camelCase sub-token & prefix containment.
    let cand_id_tokens = id_tokens_pair(&candidate.name, cand_sig);
    let rec_id_tokens = id_tokens_pair(&record.name, rec_sig);
    if !cand_id_tokens.is_empty() && !rec_id_tokens.is_empty() {
        let inter = cand_id_tokens.intersection(&rec_id_tokens).count();
        if inter >= 2 {
            let jac = jaccard(&cand_id_tokens, &rec_id_tokens);
            let cont = inter as f64 / cand_id_tokens.len().min(rec_id_tokens.len()) as f64;
            let rename_score = 0.5 * jac + 0.5 * cont;
            if rename_score > best_score {
                best_score = rename_score;
                best_channel = "identifier_rename";
            }
        }
    }

    let cand_norms = [normalize_text(&candidate.name), normalize_text(cand_sig)];
    let rec_norms = [normalize_text(&record.name), normalize_text(rec_sig)];
    for c_opt in cand_norms.iter().flatten() {
        for r_opt in rec_norms.iter().flatten() {
            let (short, long) = if c_opt.len() <= r_opt.len() {
                (c_opt.as_str(), r_opt.as_str())
            } else {
                (r_opt.as_str(), c_opt.as_str())
            };
            if short.len() >= 5
                && !is_generic_placeholder_name(short)
                && !is_generic_placeholder_name(long)
                && long.contains(short)
            {
                let ratio = short.len() as f64 / long.len() as f64;
                let score = 0.55 + 0.45 * ratio;
                if score > best_score {
                    best_score = score;
                    best_channel = "identifier_rename";
                }
            }
        }
    }

    (best_score, best_channel)
}

fn id_tokens_pair(name: &str, signature: &str) -> BTreeSet<String> {
    let mut set = identifier_tokens(name);
    set.extend(identifier_tokens(signature));
    set
}

fn description_tokens(mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for field in [
        mechanism.description.as_deref(),
        mechanism.core_operator.as_deref(),
        mechanism.causal_chain.as_deref(),
        mechanism.intervention_point.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        set.extend(tokens(field));
    }
    set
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

    #[test]
    fn legacy_exact_signature_triggers_review_and_rejects_under_strict_near() {
        let mut existing = current_test_record("old-leg", "holdout77");
        existing.mechanism.signature = Some("holdout77".to_string());
        existing.mechanism.provenance = MechanismProvenance::LegacyName;

        let candidate = intake("holdout77", Origin::New);
        let review = decide_admission(
            std::slice::from_ref(&existing),
            &candidate,
            &AdmissionPolicy::default(),
        );
        assert_eq!(review.status, AdmissionStatus::Review, "{review:?}");
        assert_eq!(review.legacy_signature_matches, vec!["old-leg".to_string()]);
        assert_eq!(review.top_matches[0].channel, "exact_legacy");

        let strict = decide_admission(
            &[existing],
            &candidate,
            &AdmissionPolicy {
                near_threshold: 0.65,
                strict_near: true,
            },
        );
        assert_eq!(strict.status, AdmissionStatus::Reject, "{strict:?}");
    }

    #[test]
    fn renamed_retired_route_seenba_to_seenbacache_triggers_review() {
        let mut existing = current_test_record("old-seen", "seenBA");
        existing.rejected = true;
        existing.mechanism.signature = Some("seenBA".to_string());
        existing.mechanism.provenance = MechanismProvenance::LegacyName;

        let mut candidate = intake("seenBACache", Origin::New);
        candidate.mechanism.signature = Some("seenBACache".to_string());
        candidate.mechanism.description = Some("cache seen BA states".to_string());
        let decision = decide_admission(&[existing], &candidate, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Review, "{decision:?}");
        assert_eq!(decision.near_matches[0].channel, "identifier_rename");
        assert!(decision.near_matches[0].rejected);
    }

    #[test]
    fn allow_decision_exposes_top_matches_and_moves_missing_hash_to_info() {
        let mut existing = current_test_record("old-x", "radix-prefix");
        existing.mechanism.signature = Some("radix-prefix-sharing".to_string());
        existing.mechanism.description = Some("share prompt prefixes with radix tree".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;

        let mut candidate = intake("dma-overlap", Origin::New);
        candidate.mechanism.signature = Some("async-dma-overlap".to_string());
        candidate.mechanism.description = Some("overlap host transfer with compute".to_string());
        let decision = decide_admission(&[existing], &candidate, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Allow, "{decision:?}");
        assert!(decision.warnings.is_empty(), "{decision:?}");
        assert!(decision
            .info
            .iter()
            .any(|msg| msg.contains("artifact_hash_missing")));
    }
}
