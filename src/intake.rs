use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::diff_sketch::{
    build_idf_map, derive_failure_nogoods, locus_overlap, sorted_containment, sorted_jaccard,
    weighted_jaccard,
};
use crate::model::{
    deserialize_null_default, identifier_tokens, is_generic_placeholder_name, normalize_text,
    stable_id, tokens, DiffSketch, FailureConstraintKind, LedgerRecord, MechanismProvenance,
    MechanismRecord, Origin,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff_sketch: Option<DiffSketch>,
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

    if is_template_placeholder_identity(&candidate.name)
        || is_template_placeholder_identity(&signature_value)
    {
        reasons.push(
            "unedited_template_placeholder_signature: replace 'name' and 'mechanism.signature' with a real mechanism label (or pass --name/--sig to 'dream-rsi template')"
                .to_string(),
        );
    }
    if has_template_placeholder_prose(&candidate.mechanism) {
        info.push(
            "ignored_unedited_template_placeholder_prose (stock template descriptions excluded from overlap scoring)"
                .to_string(),
        );
    }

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
    let historical_sketches: Vec<&DiffSketch> = records
        .iter()
        .filter(|record| record.task_id == candidate.task_id)
        .filter_map(|record| record.diff_sketch.as_ref())
        .collect();
    let idf_map = build_idf_map(&historical_sketches);
    let mut needs_nogood_review = false;

    for record in records
        .iter()
        .filter(|record| record.task_id == candidate.task_id)
    {
        let same_world = record.world_id == candidate.world_id;
        let record_signature = record.mechanism.normalized_signature(&record.name);
        let record_norm_name = normalize_text(&record.name);
        let intentional_variant = matches!(candidate.origin, Origin::Repair | Origin::Refine)
            && candidate.parent_id.as_deref() == Some(record.candidate_id.as_str());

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

        if let (Some(cand_sketch), Some(rec_sketch)) =
            (candidate.diff_sketch.as_ref(), record.diff_sketch.as_ref())
        {
            let exact_patch = !cand_sketch.patch_sha256.is_empty()
                && cand_sketch.patch_sha256 == rec_sketch.patch_sha256;
            if exact_patch {
                if same_world {
                    exact_artifact_matches.push(record.candidate_id.clone());
                    reasons.push(format!(
                        "exact_patch_duplicate_in_same_world:{}",
                        record.candidate_id
                    ));
                } else {
                    warnings.push(format!(
                        "patch_sha256_seen_in_other_world:{}",
                        record.candidate_id
                    ));
                }
            } else if !intentional_variant {
                let loc = locus_overlap(&cand_sketch.hunks, &rec_sketch.hunks);
                let skel =
                    weighted_jaccard(&cand_sketch.winnow_skel, &rec_sketch.winnow_skel, &idf_map);
                let lit = sorted_jaccard(&cand_sketch.winnow_lit, &rec_sketch.winnow_lit);
                let cont = sorted_containment(&cand_sketch.winnow_skel, &rec_sketch.winnow_skel);

                if is_new_origin && loc >= 0.50 && skel >= 0.88 && lit >= 0.88 {
                    reasons.push(format!(
                        "structural_type2_code_clone:{}",
                        record.candidate_id
                    ));
                    let entry = NearMatch {
                        candidate_id: record.candidate_id.clone(),
                        name: record.name.clone(),
                        similarity: skel,
                        same_world,
                        channel: "diff_winnow_clone".to_string(),
                        rejected: record.rejected,
                        fail_class: record.fail_class.clone(),
                        matched_signature: record_signature.clone(),
                    };
                    all_scored.push(entry.clone());
                    near_matches.push(entry);
                } else if is_new_origin
                    && candidate.parent_id.is_none()
                    && loc >= 0.50
                    && skel >= 0.85
                    && lit < 0.85
                {
                    let msg = format!(
                        "unattributed_parameter_sweep_requires_refine_parent:{}",
                        record.candidate_id
                    );
                    if policy.strict_near {
                        reasons.push(msg);
                    } else {
                        warnings.push(msg);
                    }
                    let entry = NearMatch {
                        candidate_id: record.candidate_id.clone(),
                        name: record.name.clone(),
                        similarity: skel,
                        same_world,
                        channel: "diff_param_sweep".to_string(),
                        rejected: record.rejected,
                        fail_class: record.fail_class.clone(),
                        matched_signature: record_signature.clone(),
                    };
                    all_scored.push(entry.clone());
                    near_matches.push(entry);
                } else if skel >= 0.60 || cont >= 0.85 {
                    let entry = NearMatch {
                        candidate_id: record.candidate_id.clone(),
                        name: record.name.clone(),
                        similarity: skel.max(cont),
                        same_world,
                        channel: "diff_winnow_skel".to_string(),
                        rejected: record.rejected,
                        fail_class: record.fail_class.clone(),
                        matched_signature: record_signature.clone(),
                    };
                    all_scored.push(entry.clone());
                    near_matches.push(entry);
                }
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

    if let Some(cand_sketch) = candidate.diff_sketch.as_ref() {
        if !matches!(candidate.origin, Origin::Repair) {
            let nogoods = derive_failure_nogoods(records, &candidate.task_id, &candidate.world_id);
            let mut reported_kinds = BTreeSet::new();
            for ng in nogoods {
                if !ng.winnow_core.is_empty()
                    && sorted_containment(&ng.winnow_core, &cand_sketch.winnow_skel) >= 0.80
                {
                    let kind_label = failure_constraint_kind_str(ng.kind);
                    if reported_kinds.insert(kind_label) {
                        let msg = format!("matches_retired_failure_nogood:{kind_label}");
                        if policy.strict_near {
                            reasons.push(msg);
                        } else {
                            warnings.push(msg);
                            needs_nogood_review = true;
                        }
                    }
                }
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
    exact_artifact_matches.dedup();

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
    } else if !near_matches.is_empty() || needs_legacy_review || needs_nogood_review {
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

/// Detect stock unmodified identity strings emitted by `dream-rsi template`.
pub fn is_template_placeholder_identity(input: &str) -> bool {
    let Some(norm) = normalize_text(input) else {
        return false;
    };
    matches!(
        norm.as_str(),
        "replacewithmechanismname" | "normalizedmechanismsignature" | "replacewithuniquesignature"
    )
}

/// Detect stock unmodified prose placeholders emitted by `dream-rsi template` so
/// copying a template without rewriting optional prose does not trigger false
/// `description_overlap` review collisions.
pub fn is_template_placeholder_prose(input: &str) -> bool {
    let lowered = input.trim().to_ascii_lowercase();
    matches!(
        lowered.as_str(),
        "concrete algorithmic change"
            | "short operator label"
            | "where it intervenes"
            | "why it should improve the target metric"
            | "primary bottleneck"
            | "same evaluator"
            | "tag1"
    )
}

fn has_template_placeholder_prose(mechanism: &MechanismRecord) -> bool {
    [
        mechanism.description.as_deref(),
        mechanism.core_operator.as_deref(),
        mechanism.causal_chain.as_deref(),
        mechanism.intervention_point.as_deref(),
        mechanism.target_bottleneck.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(is_template_placeholder_prose)
}

fn description_tokens(mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    // NOTE: `intervention_point` is a locus, not mechanism prose. Including it here
    // made parallel siblings editing different symbols of the same file
    // (`src/worker_target.rs::part_a` vs `::part_b`) score 0.833 description
    // overlap and get flagged for review despite distinct mechanisms. Locus
    // similarity is already covered by the diff-sketch channels.
    for field in [
        mechanism.description.as_deref(),
        mechanism.core_operator.as_deref(),
        mechanism.causal_chain.as_deref(),
    ]
    .into_iter()
    .flatten()
    {
        if !is_template_placeholder_prose(field) {
            set.extend(tokens(field));
        }
    }
    set
}

fn mechanism_tokens(name: &str, signature: &str, mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut output = tokens(name);
    output.extend(mechanism_core_tokens(signature, mechanism));
    output.extend(
        mechanism
            .tags
            .iter()
            .filter(|tag| !is_template_placeholder_prose(tag))
            .flat_map(|tag| tokens(tag)),
    );
    output
}

fn mechanism_core_tokens(signature: &str, mechanism: &MechanismRecord) -> BTreeSet<String> {
    let mut output = BTreeSet::new();
    output.extend(tokens(signature));
    if let Some(description) = mechanism.description.as_deref() {
        if !is_template_placeholder_prose(description) {
            output.extend(tokens(description));
        }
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
        if !is_template_placeholder_prose(field) {
            output.extend(tokens(field));
        }
    }
    output.extend(
        mechanism
            .assumptions
            .iter()
            .filter(|assumption| !is_template_placeholder_prose(assumption))
            .flat_map(|assumption| tokens(assumption)),
    );
    output
}

fn failure_constraint_kind_str(kind: FailureConstraintKind) -> &'static str {
    match kind {
        FailureConstraintKind::InvariantViolated => "invariant_violated",
        FailureConstraintKind::RegimeRegression => "regime_regression",
        FailureConstraintKind::ResourceCeiling => "resource_ceiling",
        FailureConstraintKind::NegativeEpistasis => "negative_epistasis",
        FailureConstraintKind::NoiseFloorSaturated => "noise_floor_saturated",
    }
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
            diff_sketch: None,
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

    #[test]
    fn type2_rename_with_comments_and_rewritten_prose_is_hard_rejected() {
        use crate::diff_sketch::extract_diff_sketch;

        let patch_orig = r#"diff --git a/src/group.rs b/src/group.rs
--- a/src/group.rs
+++ b/src/group.rs
@@ -78,20 +78,20 @@ fn group_keys() {
 // baseline context
-let fallback = slow_map(input);
+let mask = capacity - 1;
+let mut slot = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & mask;
+while table[slot] != 0 {
+    if table[slot] == key {
+        counts[slot] += 1;
+        return slot;
+    }
+    slot = (slot + 1) & mask;
+}
+table[slot] = key;
+counts[slot] = 1;
"#;

        let patch_clone = r#"diff --git a/src/group.rs b/src/group.rs
--- a/src/group.rs
+++ b/src/group.rs
@@ -78,20 +78,24 @@ fn group_keys() {
 // completely different comment and rewritten identifiers
-let fallback = old_code(src);
+/* Rebranded associative bucket probing */
+let bitmask = table_cap - 1; // power of two mask
+let mut pos = (probe_key.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & bitmask;
+while buckets[pos] != 0 {
+    // inspect occupant
+    if buckets[pos] == probe_key {
+        tally[pos] += 1;
+        return pos;
+    }
+    pos = (pos + 1) & bitmask;
+}
+buckets[pos] = probe_key;
+tally[pos] = 1;
"#;

        let sketch_orig = extract_diff_sketch(patch_orig, Some("base-v1"));
        let sketch_clone = extract_diff_sketch(patch_clone, Some("base-v1"));

        assert_eq!(
            sorted_jaccard(&sketch_orig.winnow_skel, &sketch_clone.winnow_skel),
            1.0
        );
        assert_eq!(
            sorted_jaccard(&sketch_orig.winnow_lit, &sketch_clone.winnow_lit),
            1.0
        );
        assert_eq!(locus_overlap(&sketch_orig.hunks, &sketch_clone.hunks), 1.0);

        let mut existing = current_test_record("old-hash", "linear-probe-table");
        existing.mechanism.signature = Some("open-addressing-linear-probe".to_string());
        existing.mechanism.description =
            Some("open addressing hash table with linear probing".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        existing.diff_sketch = Some(sketch_orig);

        // Completely unrelated prose trying to disguise a Type-2 code clone.
        let mut candidate = intake("quantum-spectral-index", Origin::New);
        candidate.mechanism.signature = Some("quantum-spectral-index".to_string());
        candidate.mechanism.description =
            Some("novel algebraic projection for fast sparse aggregation".to_string());
        candidate.diff_sketch = Some(sketch_clone);

        let decision = decide_admission(&[existing], &candidate, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Reject, "{decision:?}");
        assert!(decision
            .reasons
            .iter()
            .any(|r| r == "structural_type2_code_clone:old-hash"));
        assert!(decision
            .near_matches
            .iter()
            .any(|m| m.channel == "diff_winnow_clone" && m.candidate_id == "old-hash"));
    }

    #[test]
    fn distinct_radix_sort_at_same_hotspot_lines_78_to_97_is_allowed() {
        use crate::diff_sketch::extract_diff_sketch;

        let hash_table_patch = r#"diff --git a/src/group.rs b/src/group.rs
--- a/src/group.rs
+++ b/src/group.rs
@@ -78,20 +78,20 @@ fn aggregate_hotspot() {
-let old = baseline_group(records);
+let mask = capacity - 1;
+let mut slot = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & mask;
+while table[slot] != 0 {
+    if table[slot] == key {
+        counts[slot] += 1;
+        return slot;
+    }
+    slot = (slot + 1) & mask;
+}
+table[slot] = key;
+counts[slot] = 1;
"#;

        let radix_sort_patch = r#"diff --git a/src/group.rs b/src/group.rs
--- a/src/group.rs
+++ b/src/group.rs
@@ -78,20 +78,28 @@ fn aggregate_hotspot() {
-let old = baseline_group(records);
+let mut hist_lo = [0usize; 256];
+let mut hist_hi = [0usize; 256];
+for &item in src.iter() {
+    hist_lo[(item & 0xff) as usize] += 1;
+    hist_hi[((item >> 8) & 0xff) as usize] += 1;
+}
+let mut sum_lo = 0usize;
+let mut sum_hi = 0usize;
+for b in 0..256 {
+    let c_lo = hist_lo[b];
+    hist_lo[b] = sum_lo;
+    sum_lo += c_lo;
+    let c_hi = hist_hi[b];
+    hist_hi[b] = sum_hi;
+    sum_hi += c_hi;
+}
+for &item in src.iter() {
+    let dst_idx = hist_lo[(item & 0xff) as usize];
+    scratch[dst_idx] = item;
+    hist_lo[(item & 0xff) as usize] = dst_idx + 1;
+}
+for &item in scratch.iter() {
+    let dst_idx = hist_hi[((item >> 8) & 0xff) as usize];
+    out[dst_idx] = item;
+    hist_hi[((item >> 8) & 0xff) as usize] = dst_idx + 1;
+}
"#;

        let hash_sketch = extract_diff_sketch(hash_table_patch, Some("base-v1"));
        let radix_sketch = extract_diff_sketch(radix_sort_patch, Some("base-v1"));

        let loc = locus_overlap(&hash_sketch.hunks, &radix_sketch.hunks);
        let skel = sorted_jaccard(&hash_sketch.winnow_skel, &radix_sketch.winnow_skel);
        assert_eq!(loc, 1.0, "expected identical hotspot locus overlap");
        assert!(
            skel < 0.30,
            "expected distinct algorithm WinSkel < 0.30, got {skel:.3}"
        );

        let mut existing = current_test_record("old-oa", "open-addressing-hash");
        existing.mechanism.signature = Some("open-addressing-hash-table".to_string());
        existing.mechanism.description =
            Some("open addressing linear probe hash table".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        existing.diff_sketch = Some(hash_sketch);

        let mut candidate = intake("two-pass-radix-sort", Origin::New);
        candidate.mechanism.signature = Some("two-pass-lsb-radix-sort".to_string());
        candidate.mechanism.description =
            Some("two pass histogram prefix sum radix sort".to_string());
        candidate.diff_sketch = Some(radix_sketch);

        let decision = decide_admission(&[existing], &candidate, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Allow, "{decision:?}");
        assert!(decision.near_matches.is_empty(), "{decision:?}");
        assert!(decision.reasons.is_empty(), "{decision:?}");
    }

    #[test]
    fn exact_patch_sha256_duplicate_rejects_in_same_world() {
        use crate::diff_sketch::extract_diff_sketch;

        let patch = "+++ b/src/a.rs\n@@ -10,2 +10,3 @@\n+let x = a.wrapping_mul(3) + 1;\n";
        let sketch = extract_diff_sketch(patch, None);

        let mut existing = current_test_record("prev-patch", "first-attempt");
        existing.mechanism.signature = Some("first-attempt".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        existing.diff_sketch = Some(sketch.clone());

        let mut candidate = intake("rebranded-attempt", Origin::New);
        candidate.mechanism.signature = Some("completely-different-sig".to_string());
        candidate.diff_sketch = Some(sketch);

        let decision = decide_admission(&[existing], &candidate, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Reject, "{decision:?}");
        assert!(decision
            .exact_artifact_matches
            .contains(&"prev-patch".to_string()));
        assert!(decision
            .reasons
            .iter()
            .any(|r| r == "exact_patch_duplicate_in_same_world:prev-patch"));
    }

    #[test]
    fn unattributed_parameter_sweep_requires_review_and_allows_attributed_refine() {
        use crate::diff_sketch::extract_diff_sketch;

        let patch_a = "\
+++ b/src/params.rs
@@ -20,4 +20,4 @@
-const TILE: usize = 16;
+const TILE: usize = 64;
+const STRIDE: usize = 16;
+const PREFETCH: usize = 8;
";
        let patch_b = "\
+++ b/src/params.rs
@@ -20,4 +20,4 @@
-const TILE: usize = 16;
+const TILE: usize = 128;
+const STRIDE: usize = 32;
+const PREFETCH: usize = 16;
";
        let mut existing = current_test_record("parent-tile", "tile-64");
        existing.mechanism.signature = Some("tiled-blocking-64".to_string());
        existing.mechanism.provenance = MechanismProvenance::Explicit;
        existing.diff_sketch = Some(extract_diff_sketch(patch_a, None));

        // Unattributed New candidate -> Review (Reject under strict_near).
        let mut unattr = intake("novel-scheduler", Origin::New);
        unattr.mechanism.signature = Some("novel-scheduler".to_string());
        unattr.diff_sketch = Some(extract_diff_sketch(patch_b, None));

        let review = decide_admission(
            std::slice::from_ref(&existing),
            &unattr,
            &AdmissionPolicy::default(),
        );
        assert_eq!(review.status, AdmissionStatus::Review, "{review:?}");
        assert!(review
            .warnings
            .iter()
            .any(|w| w == "unattributed_parameter_sweep_requires_refine_parent:parent-tile"));
        assert!(review
            .near_matches
            .iter()
            .any(|m| m.channel == "diff_param_sweep"));

        let strict = decide_admission(
            std::slice::from_ref(&existing),
            &unattr,
            &AdmissionPolicy {
                near_threshold: 0.65,
                strict_near: true,
            },
        );
        assert_eq!(strict.status, AdmissionStatus::Reject, "{strict:?}");
        assert!(strict
            .reasons
            .iter()
            .any(|r| r == "unattributed_parameter_sweep_requires_refine_parent:parent-tile"));

        // Properly attributed Refine child -> Allow.
        let mut refine = unattr;
        refine.origin = Origin::Refine;
        refine.parent_id = Some("parent-tile".to_string());
        let allowed = decide_admission(&[existing], &refine, &AdmissionPolicy::default());
        assert_eq!(allowed.status, AdmissionStatus::Allow, "{allowed:?}");
    }

    #[test]
    fn retired_failure_nogood_flags_new_candidate_but_allows_repair() {
        use crate::diff_sketch::extract_diff_sketch;

        let tails = [
            "+if acc > 100 { return acc.rotate_left(1); }\n",
            "+out_vec.push(acc.saturating_sub(4));\n",
            "+for bit in 0..8 { mask |= acc >> bit; }\n",
        ];
        let mut records = Vec::new();
        for (i, tail) in tails.iter().enumerate() {
            let mut rec = current_test_record(&format!("fail-{i}"), &format!("probe-{i}"));
            rec.route_family_id = Some("fam:dead-loop".to_string());
            rec.rejected = true;
            rec.evaluations[0].delta = Some(0.02);
            rec.mechanism.signature = Some(format!("dead-loop-{i}"));
            rec.mechanism.provenance = MechanismProvenance::Explicit;
            let patch = format!(
                "+++ b/src/loop.rs\n@@ -10,4 +10,10 @@\n\
                 +let mut idx = start_offset & 63;\n\
                 +while idx < limit {{\n\
                 +    acc = acc.wrapping_add(buf[idx].wrapping_mul(17));\n\
                 +    idx += 1;\n\
                 +}}\n\
                 {tail}"
            );
            rec.diff_sketch = Some(extract_diff_sketch(&patch, None));
            records.push(rec);
        }

        // New candidate re-using the saturated loop core in a different file/lines
        // surrounded by extra code so overall Jaccard < 0.60, testing the nogood gate directly.
        let cand_patch = "\
+++ b/src/other_file.rs
@@ -200,2 +200,22 @@
+let mut ptr = init_pos & 63;
+while ptr < end_pos {
+    sum = sum.wrapping_add(data[ptr].wrapping_mul(17));
+    ptr += 1;
+}
+let extra_a = sum.rotate_left(3);
+let extra_b = extra_a.saturating_add(99);
+let extra_c = extra_b ^ extra_a.trailing_zeros() as u64;
+let extra_d = extra_c.wrapping_sub(extra_b);
+let extra_e = extra_d.wrapping_mul(5);
+let extra_f = extra_e ^ 0xdeadbeef;
+if extra_f & 1 == 0 {
+    return extra_f.leading_zeros() as u64;
+}
";
        let mut cand = intake("fresh-attempt", Origin::New);
        cand.mechanism.signature = Some("fresh-attempt".to_string());
        cand.diff_sketch = Some(extract_diff_sketch(cand_patch, None));

        let review = decide_admission(&records, &cand, &AdmissionPolicy::default());
        assert_eq!(review.status, AdmissionStatus::Review, "{review:?}");
        assert!(review
            .warnings
            .iter()
            .any(|w| w == "matches_retired_failure_nogood:noise_floor_saturated"));

        let strict = decide_admission(
            &records,
            &cand,
            &AdmissionPolicy {
                near_threshold: 0.65,
                strict_near: true,
            },
        );
        assert_eq!(strict.status, AdmissionStatus::Reject, "{strict:?}");
        assert!(strict
            .reasons
            .iter()
            .any(|r| r == "matches_retired_failure_nogood:noise_floor_saturated"));

        // Explicit Origin::Repair is allowed to attempt a targeted repair without nogood block.
        let mut repair = cand;
        repair.origin = Origin::Repair;
        repair.parent_id = Some("fail-0".to_string());
        let repaired = decide_admission(&records, &repair, &AdmissionPolicy::default());
        assert!(
            !repaired
                .warnings
                .iter()
                .any(|w| w.starts_with("matches_retired_failure_nogood:")),
            "{repaired:?}"
        );
    }

    #[test]
    fn unedited_template_boilerplate_prose_does_not_trigger_false_description_overlap() {
        let mut prev = current_test_record("c1", "radix-histogram");
        prev.mechanism.signature = Some("radix-histogram".to_string());
        prev.mechanism.description = Some("concrete algorithmic change".to_string());
        prev.mechanism.core_operator = Some("short operator label".to_string());
        prev.mechanism.intervention_point = Some("where it intervenes".to_string());
        prev.mechanism.causal_chain = Some("why it should improve the target metric".to_string());
        prev.mechanism.provenance = MechanismProvenance::Explicit;

        let mut cand = intake("swar-colon-scan", Origin::New);
        cand.mechanism.signature = Some("swar-colon-scan".to_string());
        cand.mechanism.description = Some("concrete algorithmic change".to_string());
        cand.mechanism.core_operator = Some("short operator label".to_string());
        cand.mechanism.intervention_point = Some("where it intervenes".to_string());
        cand.mechanism.causal_chain = Some("why it should improve the target metric".to_string());

        let decision = decide_admission(&[prev], &cand, &AdmissionPolicy::default());
        assert_eq!(decision.status, AdmissionStatus::Allow, "{decision:?}");
        assert!(decision.near_matches.is_empty(), "{decision:?}");
        assert!(decision
            .info
            .iter()
            .any(|msg| msg.contains("ignored_unedited_template_placeholder_prose")));

        // Leaving identity placeholders unedited is rejected with clear actionable guidance.
        let mut bad_placeholder = intake("replace-with-mechanism-name", Origin::New);
        bad_placeholder.mechanism.signature = Some("normalized-mechanism-signature".to_string());
        let rejected = decide_admission(&[], &bad_placeholder, &AdmissionPolicy::default());
        assert_eq!(rejected.status, AdmissionStatus::Reject, "{rejected:?}");
        assert!(rejected
            .reasons
            .iter()
            .any(|r| r.starts_with("unedited_template_placeholder_signature")));
    }
}
