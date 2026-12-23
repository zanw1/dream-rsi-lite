use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::model::{is_generic_placeholder_name, tokens, LedgerRecord, MechanismProvenance};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct DedupReport {
    pub exact_groups: Vec<ExactDuplicateGroup>,
    pub near_pairs: Vec<NearDuplicatePair>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ExactDuplicateGroup {
    pub task_id: String,
    pub signature: String,
    pub generic_placeholder: bool,
    pub members: Vec<MemberSummary>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NearDuplicatePair {
    pub task_id: String,
    pub similarity: f64,
    pub left: MemberSummary,
    pub right: MemberSummary,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MemberSummary {
    pub candidate_id: String,
    pub name: String,
    pub route_family_id: Option<String>,
    pub provenance: MechanismProvenance,
}

/// Group exact normalized signatures and report high-similarity pairs within
/// each task. Similarity is a review aid, never an automatic deletion rule.
pub fn analyze_dedup(records: &[LedgerRecord], threshold: f64) -> DedupReport {
    let threshold = threshold.clamp(0.0, 1.0);
    let mut exact: BTreeMap<(String, String), Vec<MemberSummary>> = BTreeMap::new();
    let mut signalled: Vec<(String, MemberSummary, BTreeSet<String>, BTreeSet<String>)> =
        Vec::new();

    for record in records {
        let Some(signature) = record.mechanism.normalized_signature(&record.name) else {
            continue;
        };
        let member = MemberSummary {
            candidate_id: record.candidate_id.clone(),
            name: record.name.clone(),
            route_family_id: record.route_family_id.clone(),
            provenance: record.mechanism.provenance,
        };
        exact
            .entry((record.task_id.clone(), signature.clone()))
            .or_default()
            .push(member.clone());

        let mut signal_tokens = tokens(&record.name);
        signal_tokens.extend(tokens(
            record
                .mechanism
                .signature
                .as_deref()
                .unwrap_or(record.name.as_str()),
        ));
        if let Some(description) = record.mechanism.description.as_deref() {
            signal_tokens.extend(tokens(description));
        }
        for field in [
            record.mechanism.intervention_point.as_deref(),
            record.mechanism.causal_chain.as_deref(),
            record.mechanism.core_operator.as_deref(),
            record.mechanism.target_bottleneck.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            signal_tokens.extend(tokens(field));
        }
        signal_tokens.extend(
            record
                .mechanism
                .assumptions
                .iter()
                .flat_map(|assumption| tokens(assumption)),
        );
        signal_tokens.extend(record.mechanism.tags.iter().flat_map(|tag| tokens(tag)));
        let mut core_tokens = BTreeSet::new();
        core_tokens.extend(tokens(
            record
                .mechanism
                .signature
                .as_deref()
                .unwrap_or(record.name.as_str()),
        ));
        if let Some(description) = record.mechanism.description.as_deref() {
            core_tokens.extend(tokens(description));
        }
        for field in [
            record.mechanism.intervention_point.as_deref(),
            record.mechanism.causal_chain.as_deref(),
            record.mechanism.core_operator.as_deref(),
            record.mechanism.target_bottleneck.as_deref(),
        ]
        .into_iter()
        .flatten()
        {
            core_tokens.extend(tokens(field));
        }
        core_tokens.extend(
            record
                .mechanism
                .assumptions
                .iter()
                .flat_map(|assumption| tokens(assumption)),
        );
        signalled.push((record.task_id.clone(), member, signal_tokens, core_tokens));
    }

    let mut exact_groups = Vec::new();
    for ((task_id, signature), members) in exact {
        if members.len() > 1 {
            let generic_placeholder = members.iter().all(|member| {
                member.provenance != MechanismProvenance::Explicit
                    && is_generic_placeholder_name(&member.name)
            });
            exact_groups.push(ExactDuplicateGroup {
                task_id,
                signature,
                generic_placeholder,
                members,
            });
        }
    }
    exact_groups.sort_by(|left, right| {
        left.generic_placeholder
            .cmp(&right.generic_placeholder)
            .then_with(|| right.members.len().cmp(&left.members.len()))
            .then_with(|| left.task_id.cmp(&right.task_id))
            .then_with(|| left.signature.cmp(&right.signature))
    });

    // Inverted index avoids comparing every record when histories grow.
    let mut token_index: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (index, (_, _, signal_tokens, _)) in signalled.iter().enumerate() {
        for token in signal_tokens {
            token_index.entry(token.clone()).or_default().push(index);
        }
    }
    let mut candidate_pairs = BTreeSet::new();
    for indices in token_index.values() {
        for left_position in 0..indices.len() {
            for right_position in (left_position + 1)..indices.len() {
                let left_index = indices[left_position];
                let right_index = indices[right_position];
                if signalled[left_index].0 == signalled[right_index].0 {
                    candidate_pairs
                        .insert((left_index.min(right_index), left_index.max(right_index)));
                }
            }
        }
    }

    let mut near_pairs = Vec::new();
    for (left_index, right_index) in candidate_pairs {
        let (left_task, left, left_tokens, left_core) = &signalled[left_index];
        let (_, right, right_tokens, right_core) = &signalled[right_index];
        if left.candidate_id == right.candidate_id {
            continue;
        }
        let similarity = jaccard(left_tokens, right_tokens).max(jaccard(left_core, right_core));
        if similarity >= threshold
            && left_tokens != right_tokens
            && left.route_family_id != right.route_family_id
        {
            near_pairs.push(NearDuplicatePair {
                task_id: left_task.clone(),
                similarity,
                left: left.clone(),
                right: right.clone(),
            });
        }
    }
    near_pairs.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
    near_pairs.truncate(500);

    DedupReport {
        exact_groups,
        near_pairs,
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
    use crate::model::current_test_record;

    fn record(id: &str, name: &str, family: &str) -> LedgerRecord {
        let mut record = current_test_record(id, name);
        record.route_family_id = Some(family.to_string());
        record.mechanism.signature = Some(name.to_string());
        record.mechanism.provenance = MechanismProvenance::Explicit;
        record
    }

    #[test]
    fn groups_normalized_exact_signatures() {
        let records = vec![
            record("a", "Cache- Trie", "f1"),
            record("b", "cache trie", "f2"),
        ];
        let report = analyze_dedup(&records, 0.95);
        assert_eq!(report.exact_groups.len(), 1);
        assert_eq!(report.exact_groups[0].members.len(), 2);
    }

    #[test]
    fn near_duplicates_are_review_candidates() {
        let records = vec![
            record("a", "segment tree range add", "f1"),
            record("b", "segment tree range update", "f2"),
        ];
        let report = analyze_dedup(&records, 0.4);
        assert_eq!(report.near_pairs.len(), 1);
    }
}
