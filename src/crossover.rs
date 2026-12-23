//! Structurally orthogonal diff3 crossover discovery distinguishing mechanical
//! splicing (`G_splice`) from regime-gated conditional dispatch (`G_dispatch`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::diff_sketch::{parse_hunk_header, sorted_jaccard};
use crate::model::{DiffSketch, FailureConstraintKind, HunkLocus, LedgerRecord};
use crate::stats::NoiseModel;

/// Recommended combination strategy for an orthogonal candidate pair.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CrossoverMode {
    MechanicalSplice,
    ConditionalDispatch,
}

/// One discovered structurally orthogonal crossover candidate pair.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CrossoverCandidate {
    pub task_id: String,
    pub world_id: String,
    pub left_candidate_id: String,
    pub left_name: String,
    pub left_family_id: String,
    pub right_candidate_id: String,
    pub right_name: String,
    pub right_family_id: String,
    pub mode: CrossoverMode,
    pub g_splice: f64,
    pub g_dispatch: f64,
    pub synergy_score: f64,
    pub left_mean_delta: f64,
    pub right_mean_delta: f64,
    pub skeleton_jaccard: f64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shared_regimes: Vec<String>,
    pub guidance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synthesized_patch: Option<String>,
}

/// Summary report emitted by `discover_crossovers`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct CrossoverReport {
    pub task_filter: Option<String>,
    pub min_gain: f64,
    pub candidates_considered: usize,
    pub pairs_evaluated: usize,
    pub candidates: Vec<CrossoverCandidate>,
}

const DISPATCH_GUIDANCE: &str =
    "specialists conflict under blind splice; synthesize explicit input-regime dispatch guard";
const SPLICE_GUIDANCE: &str =
    "orthogonal hunks and disjoint Def/Use permit direct mechanical splice";

/// Discover structurally orthogonal crossover pairs within each `(task_id, world_id)`,
/// splitting `G_splice` vs `G_dispatch` so mutually destructive specialists never
/// synthesize a blind mechanical splice.
pub fn discover_crossovers(
    records: &[LedgerRecord],
    patches_by_hash: &BTreeMap<String, String>,
    task_filter: Option<&str>,
    min_gain: f64,
    noise: Option<&NoiseModel>,
    top_k: usize,
) -> CrossoverReport {
    let blocked_by_world = collect_negative_epistasis_pairs(records);
    let mut by_world: BTreeMap<(&str, &str), Vec<(&LedgerRecord, &DiffSketch)>> = BTreeMap::new();
    let mut candidates_considered = 0usize;

    for record in records {
        if task_filter.is_some_and(|task| record.task_id != task) {
            continue;
        }
        if is_hard_broken(record) {
            continue;
        }
        let Some(sketch) = record.diff_sketch.as_ref() else {
            continue;
        };
        if sketch.hunks.is_empty() {
            continue;
        }
        if extract_scalar_mean(record).is_none() && extract_regime_deltas(record).is_empty() {
            continue;
        }
        candidates_considered += 1;
        by_world
            .entry((record.task_id.as_str(), record.world_id.as_str()))
            .or_default()
            .push((record, sketch));
    }

    let bar = noise
        .map(|m| m.noise_band)
        .unwrap_or(0.0)
        .max(0.25 * min_gain);
    let bar_scalar = noise.map(|m| m.stdev).unwrap_or(0.0);

    let mut pairs_evaluated = 0usize;
    let mut discovered = Vec::new();

    for ((task_id, world_id), items) in by_world {
        let blocked = blocked_by_world.get(&(task_id, world_id));
        for i in 0..items.len() {
            let (rec_a, sketch_a) = items[i];
            let fam_a = rec_a.resolved_family();
            let reg_a = extract_regime_deltas(rec_a);
            let cases_a = extract_case_deltas(rec_a);
            let scalar_a = extract_scalar_mean(rec_a);

            for (rec_b, sketch_b) in items.iter().skip(i + 1) {
                pairs_evaluated += 1;

                // Require matching base_artifact_hash when both specify it.
                if let (Some(ha), Some(hb)) = (
                    sketch_a.base_artifact_hash.as_deref(),
                    sketch_b.base_artifact_hash.as_deref(),
                ) {
                    if ha != hb {
                        continue;
                    }
                }

                // 1. Khanna-Kunal-Pierce diff3 strict separation (gap >= 2 baseline lines).
                if !hunks_strictly_separated(&sketch_a.hunks, &sketch_b.hunks) {
                    continue;
                }

                // 2. Horwitz-Prins-Reps global Def/Use disjointness.
                if !def_use_disjoint(sketch_a, sketch_b) {
                    continue;
                }

                // 3. Structural skeleton orthogonality.
                let skel_jac = sorted_jaccard(&sketch_a.winnow_skel, &sketch_b.winnow_skel);
                if skel_jac >= 0.25 {
                    continue;
                }

                // 4. NegativeEpistasis nogood exclusion.
                let fam_b = rec_b.resolved_family();
                if let Some(blocked_set) = blocked {
                    let pair_key = canonical_pair(&fam_a, &fam_b);
                    if blocked_set.contains(&pair_key) {
                        continue;
                    }
                }

                let reg_b = extract_regime_deltas(rec_b);
                let cases_b = extract_case_deltas(rec_b);
                let scalar_b = extract_scalar_mean(rec_b);

                let Some(outcome) = evaluate_pair_synergy(
                    &reg_a, &reg_b, &cases_a, &cases_b, scalar_a, scalar_b, bar, bar_scalar,
                ) else {
                    continue;
                };

                let (guidance, synthesized_patch) = match outcome.mode {
                    CrossoverMode::MechanicalSplice => {
                        let synth = match (
                            patches_by_hash.get(&sketch_a.patch_sha256),
                            patches_by_hash.get(&sketch_b.patch_sha256),
                        ) {
                            (Some(pa), Some(pb)) => synthesize_combined_patch(pa, pb),
                            _ => None,
                        };
                        (SPLICE_GUIDANCE.to_string(), synth)
                    }
                    CrossoverMode::ConditionalDispatch => (DISPATCH_GUIDANCE.to_string(), None),
                };

                discovered.push(CrossoverCandidate {
                    task_id: task_id.to_string(),
                    world_id: world_id.to_string(),
                    left_candidate_id: rec_a.candidate_id.clone(),
                    left_name: rec_a.name.clone(),
                    left_family_id: fam_a.clone(),
                    right_candidate_id: rec_b.candidate_id.clone(),
                    right_name: rec_b.name.clone(),
                    right_family_id: fam_b,
                    mode: outcome.mode,
                    g_splice: outcome.g_splice,
                    g_dispatch: outcome.g_dispatch,
                    synergy_score: outcome.synergy_score,
                    left_mean_delta: outcome.mean_a,
                    right_mean_delta: outcome.mean_b,
                    skeleton_jaccard: skel_jac,
                    shared_regimes: outcome.shared_regimes,
                    guidance,
                    synthesized_patch,
                });
            }
        }
    }

    discovered.sort_by(|left, right| {
        right
            .synergy_score
            .total_cmp(&left.synergy_score)
            .then_with(|| left.left_candidate_id.cmp(&right.left_candidate_id))
            .then_with(|| left.right_candidate_id.cmp(&right.right_candidate_id))
    });
    discovered.truncate(top_k);

    CrossoverReport {
        task_filter: task_filter.map(ToOwned::to_owned),
        min_gain,
        candidates_considered,
        pairs_evaluated,
        candidates: discovered,
    }
}

struct SynergyOutcome {
    mode: CrossoverMode,
    g_splice: f64,
    g_dispatch: f64,
    synergy_score: f64,
    mean_a: f64,
    mean_b: f64,
    shared_regimes: Vec<String>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_pair_synergy(
    reg_a: &BTreeMap<String, f64>,
    reg_b: &BTreeMap<String, f64>,
    cases_a: &[f64],
    cases_b: &[f64],
    scalar_a: Option<f64>,
    scalar_b: Option<f64>,
    bar: f64,
    bar_scalar: f64,
) -> Option<SynergyOutcome> {
    // Prefer overlapping regime_deltas when at least 2 regimes are shared.
    let shared_keys: Vec<String> = reg_a
        .keys()
        .filter(|k| reg_b.contains_key(*k))
        .cloned()
        .collect();
    if shared_keys.len() >= 2 {
        let vec_a: Vec<f64> = shared_keys.iter().map(|k| reg_a[k]).collect();
        let vec_b: Vec<f64> = shared_keys.iter().map(|k| reg_b[k]).collect();
        return classify_vector_synergy(&vec_a, &vec_b, bar, shared_keys);
    }

    // Otherwise use equal-length per-case delta vectors when length >= 2.
    if cases_a.len() >= 2 && cases_a.len() == cases_b.len() {
        return classify_vector_synergy(cases_a, cases_b, bar, Vec::new());
    }

    // Scalar fallback when no per-case/regime vectors are available.
    let (mean_a, mean_b) = (scalar_a?, scalar_b?);
    if mean_a > bar_scalar && mean_b > bar_scalar {
        let synergy = mean_a + mean_b - mean_a.max(mean_b);
        Some(SynergyOutcome {
            mode: CrossoverMode::MechanicalSplice,
            g_splice: synergy,
            g_dispatch: 0.0,
            synergy_score: synergy,
            mean_a,
            mean_b,
            shared_regimes: Vec::new(),
        })
    } else {
        None
    }
}

/// Split additive splice gain (`G_splice`) from regime-gated dispatch gain (`G_dispatch`).
fn classify_vector_synergy(
    d_a: &[f64],
    d_b: &[f64],
    bar: f64,
    shared_regimes: Vec<String>,
) -> Option<SynergyOutcome> {
    let n = d_a.len() as f64;
    let mean_a = d_a.iter().sum::<f64>() / n;
    let mean_b = d_b.iter().sum::<f64>() / n;
    let best_single = mean_a.max(mean_b);

    let splice_mean = d_a.iter().zip(d_b.iter()).map(|(a, b)| a + b).sum::<f64>() / n;
    let dispatch_mean = d_a
        .iter()
        .zip(d_b.iter())
        .map(|(a, b)| a.max(*b))
        .sum::<f64>()
        / n;

    let g_splice = splice_mean - best_single;
    let g_dispatch = dispatch_mean - best_single;

    if g_splice >= bar && g_splice >= g_dispatch - 0.1 {
        Some(SynergyOutcome {
            mode: CrossoverMode::MechanicalSplice,
            g_splice,
            g_dispatch,
            synergy_score: g_splice,
            mean_a,
            mean_b,
            shared_regimes,
        })
    } else if g_dispatch >= bar {
        Some(SynergyOutcome {
            mode: CrossoverMode::ConditionalDispatch,
            g_splice,
            g_dispatch,
            synergy_score: g_dispatch,
            mean_a,
            mean_b,
            shared_regimes,
        })
    } else {
        None
    }
}

/// Khanna-Kunal-Pierce `diff3` strict separation: every same-file hunk pair must
/// be separated by at least 2 untouched baseline lines.
fn hunks_strictly_separated(a: &[HunkLocus], b: &[HunkLocus]) -> bool {
    for ha in a {
        let a_lo = ha.base_start;
        let a_hi = ha.base_start.saturating_add(ha.base_len.max(1));
        for hb in b {
            if ha.file != hb.file {
                continue;
            }
            let b_lo = hb.base_start;
            let b_hi = hb.base_start.saturating_add(hb.base_len.max(1));
            if !(a_lo.saturating_sub(2) >= b_hi || b_lo.saturating_sub(2) >= a_hi) {
                return false;
            }
        }
    }
    true
}

/// Horwitz-Prins-Reps global Def/Use disjointness:
/// `(defs_A ∩ (defs_B ∪ uses_B)) ∪ (defs_B ∩ uses_A) == ∅`.
fn def_use_disjoint(a: &DiffSketch, b: &DiffSketch) -> bool {
    let defs_a: BTreeSet<&str> = a.global_defs.iter().map(String::as_str).collect();
    let uses_a: BTreeSet<&str> = a.global_uses.iter().map(String::as_str).collect();
    let defs_b: BTreeSet<&str> = b.global_defs.iter().map(String::as_str).collect();
    let uses_b: BTreeSet<&str> = b.global_uses.iter().map(String::as_str).collect();

    let a_hits_b = defs_a
        .iter()
        .any(|sym| defs_b.contains(sym) || uses_b.contains(sym));
    let b_hits_a = defs_b.iter().any(|sym| uses_a.contains(sym));
    !a_hits_b && !b_hits_a
}

fn is_hard_broken(record: &LedgerRecord) -> bool {
    if matches!(
        record.fail_class.as_str(),
        "hard_unrecoverable" | "repeated_hopeless" | "broken" | "compile_error" | "crash"
    ) {
        return true;
    }
    record.failure_genealogy.as_ref().is_some_and(|fg| {
        matches!(
            fg.kind,
            FailureConstraintKind::InvariantViolated | FailureConstraintKind::ResourceCeiling
        )
    })
}

fn collect_negative_epistasis_pairs(
    records: &[LedgerRecord],
) -> BTreeMap<(&str, &str), BTreeSet<(String, String)>> {
    let family_by_id: BTreeMap<&str, String> = records
        .iter()
        .map(|r| (r.candidate_id.as_str(), r.resolved_family()))
        .collect();
    let mut blocked: BTreeMap<(&str, &str), BTreeSet<(String, String)>> = BTreeMap::new();

    for record in records {
        let Some(fg) = record.failure_genealogy.as_ref() else {
            continue;
        };
        if fg.kind != FailureConstraintKind::NegativeEpistasis {
            continue;
        }
        let world_key = (record.task_id.as_str(), record.world_id.as_str());
        if let Some(paired) = fg.paired_family.as_deref() {
            let fam = record.resolved_family();
            blocked
                .entry(world_key)
                .or_default()
                .insert(canonical_pair(&fam, paired));
        } else if record.inspiration_ids.len() == 2 {
            if let (Some(f1), Some(f2)) = (
                family_by_id.get(record.inspiration_ids[0].as_str()),
                family_by_id.get(record.inspiration_ids[1].as_str()),
            ) {
                blocked
                    .entry(world_key)
                    .or_default()
                    .insert(canonical_pair(f1, f2));
            }
        }
    }

    blocked
}

fn canonical_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn extract_regime_deltas(record: &LedgerRecord) -> BTreeMap<String, f64> {
    let mut sums: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for eval in &record.evaluations {
        for (regime, &val) in &eval.regime_deltas {
            if val.is_finite() {
                let entry = sums.entry(regime.clone()).or_insert((0.0, 0));
                entry.0 += val;
                entry.1 += 1;
            }
        }
    }
    sums.into_iter()
        .filter(|(_, (_, count))| *count > 0)
        .map(|(k, (sum, count))| (k, sum / count as f64))
        .collect()
}

fn extract_case_deltas(record: &LedgerRecord) -> Vec<f64> {
    let target_len = record
        .evaluations
        .iter()
        .rev()
        .find(|e| e.case_deltas.len() >= 2 && e.case_deltas.iter().all(|v| v.is_finite()))
        .map(|e| e.case_deltas.len());
    let Some(len) = target_len else {
        return Vec::new();
    };
    let mut sums = vec![0.0f64; len];
    let mut count = 0usize;
    for eval in &record.evaluations {
        if eval.case_deltas.len() == len && eval.case_deltas.iter().all(|v| v.is_finite()) {
            for (slot, &v) in sums.iter_mut().zip(eval.case_deltas.iter()) {
                *slot += v;
            }
            count += 1;
        }
    }
    if count == 0 {
        return Vec::new();
    }
    sums.into_iter().map(|s| s / count as f64).collect()
}

fn extract_scalar_mean(record: &LedgerRecord) -> Option<f64> {
    let deltas = record.deltas();
    if !deltas.is_empty() {
        return Some(deltas.iter().sum::<f64>() / deltas.len() as f64);
    }
    let reg = extract_regime_deltas(record);
    if !reg.is_empty() {
        return Some(reg.values().sum::<f64>() / reg.len() as f64);
    }
    None
}

#[derive(Clone, Debug)]
struct ParsedHunk {
    base_start: u32,
    base_len: u32,
    new_len: u32,
    suffix: String,
    body: Vec<String>,
}

#[derive(Clone, Debug)]
struct ParsedFilePatch {
    headers: Vec<String>,
    hunks: Vec<ParsedHunk>,
}

/// Synthesize a deterministic sorted-hunk combined unified diff from two
/// strictly separated patches sharing the same baseline.
fn synthesize_combined_patch(patch_a: &str, patch_b: &str) -> Option<String> {
    let mut merged: BTreeMap<String, ParsedFilePatch> = BTreeMap::new();
    for raw in [patch_a, patch_b] {
        let parsed = parse_unified_patch_files(raw);
        if parsed.is_empty() {
            return None;
        }
        for (file, file_patch) in parsed {
            merged
                .entry(file)
                .and_modify(|existing| existing.hunks.extend(file_patch.hunks.clone()))
                .or_insert(file_patch);
        }
    }

    let mut out = String::new();
    for (file, mut file_patch) in merged {
        if file_patch.hunks.is_empty() {
            continue;
        }
        file_patch
            .hunks
            .sort_by_key(|h| (h.base_start, h.base_len, h.new_len));

        if file_patch.headers.is_empty() {
            out.push_str(&format!(
                "diff --git a/{file} b/{file}\n--- a/{file}\n+++ b/{file}\n"
            ));
        } else {
            for hdr in &file_patch.headers {
                out.push_str(hdr);
                out.push('\n');
            }
        }

        let mut cumulative_delta: i64 = 0;
        for hunk in &file_patch.hunks {
            let new_start = if hunk.base_len == 0 && hunk.new_len > 0 {
                (hunk.base_start as i64 + 1 + cumulative_delta).max(1) as u32
            } else if hunk.new_len == 0 && hunk.base_len > 0 {
                (hunk.base_start as i64 - 1 + cumulative_delta).max(0) as u32
            } else {
                (hunk.base_start as i64 + cumulative_delta).max(1) as u32
            };
            out.push_str(&format!(
                "@@ -{},{} +{},{} @@{}\n",
                hunk.base_start, hunk.base_len, new_start, hunk.new_len, hunk.suffix
            ));
            for line in &hunk.body {
                out.push_str(line);
                out.push('\n');
            }
            cumulative_delta += hunk.new_len as i64 - hunk.base_len as i64;
        }
    }

    (!out.is_empty()).then_some(out)
}

fn parse_unified_patch_files(patch: &str) -> BTreeMap<String, ParsedFilePatch> {
    let mut files: BTreeMap<String, ParsedFilePatch> = BTreeMap::new();
    let mut pending_headers: Vec<String> = Vec::new();
    let mut current_file: Option<String> = None;
    let mut current_hunk: Option<ParsedHunk> = None;

    let flush_hunk = |file_opt: &Option<String>,
                      hunk_opt: &mut Option<ParsedHunk>,
                      files: &mut BTreeMap<String, ParsedFilePatch>| {
        if let (Some(file), Some(hunk)) = (file_opt.as_ref(), hunk_opt.take()) {
            files
                .entry(file.clone())
                .or_insert_with(|| ParsedFilePatch {
                    headers: Vec::new(),
                    hunks: Vec::new(),
                })
                .hunks
                .push(hunk);
        }
    };

    for line in patch.lines() {
        if line.starts_with("diff --git ") {
            flush_hunk(&current_file, &mut current_hunk, &mut files);
            current_file = None;
            pending_headers.clear();
            pending_headers.push(line.to_string());
            continue;
        }
        if line.starts_with("--- ") {
            flush_hunk(&current_file, &mut current_hunk, &mut files);
            if pending_headers
                .last()
                .is_none_or(|h| !h.starts_with("diff --git "))
            {
                pending_headers.clear();
            }
            pending_headers.push(line.to_string());
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            flush_hunk(&current_file, &mut current_hunk, &mut files);
            pending_headers.push(line.to_string());
            let raw_path = rest
                .split('\t')
                .next()
                .unwrap_or(rest)
                .trim()
                .trim_matches('"');
            if raw_path != "/dev/null" && !raw_path.is_empty() {
                let normalized = raw_path.strip_prefix("b/").unwrap_or(raw_path).to_string();
                let entry = files
                    .entry(normalized.clone())
                    .or_insert_with(|| ParsedFilePatch {
                        headers: pending_headers.clone(),
                        hunks: Vec::new(),
                    });
                if entry.headers.is_empty() {
                    entry.headers = pending_headers.clone();
                }
                current_file = Some(normalized);
            } else {
                current_file = None;
            }
            pending_headers.clear();
            continue;
        }
        if line.starts_with("@@ ") {
            flush_hunk(&current_file, &mut current_hunk, &mut files);
            if let Some((base_start, base_len, _new_start, new_len, suffix)) =
                parse_hunk_header(line)
            {
                current_hunk = Some(ParsedHunk {
                    base_start,
                    base_len,
                    new_len,
                    suffix: suffix.to_string(),
                    body: Vec::new(),
                });
            }
            continue;
        }
        if let Some(hunk) = current_hunk.as_mut() {
            if line.starts_with('+')
                || line.starts_with('-')
                || line.starts_with(' ')
                || line.starts_with('\\')
            {
                hunk.body.push(line.to_string());
            } else {
                flush_hunk(&current_file, &mut current_hunk, &mut files);
            }
        } else if !pending_headers.is_empty() && !line.starts_with("index ") {
            pending_headers.push(line.to_string());
        }
    }
    flush_hunk(&current_file, &mut current_hunk, &mut files);
    files
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diff_sketch::extract_diff_sketch;
    use crate::model::{current_test_record, FailureGenealogy};

    const PATCH_TOP_HUNK: &str = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -10,4 +10,7 @@ fn parse_batch() {
 let header = read_header(src);
-let rows = slow_parse(src);
+let rows = simd_parse_blocks(src, 64);
+let mut parsed_count = rows.len();
+if parsed_count > 16 {
+    parsed_count = parsed_count.wrapping_add(0);
+}
 return rows;
"#;

    const PATCH_BOTTOM_HUNK: &str = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -50,4 +50,6 @@ fn flush_output() {
 let out = open_sink(dst);
-write_plain(out, buf);
+let mut cursor = 0usize;
+while cursor < buf.len() {
+    cursor += write_vectored_chunk(out, &buf[cursor..]);
+}
 flush_sink(out);
"#;

    #[test]
    fn mutually_destructive_specialists_route_to_conditional_dispatch_never_splice() {
        let sketch_a = extract_diff_sketch(PATCH_TOP_HUNK, Some("base-sha"));
        let sketch_b = extract_diff_sketch(PATCH_BOTTOM_HUNK, Some("base-sha"));

        let mut rec_a = current_test_record("spec-a", "dense-specialist");
        rec_a.route_family_id = Some("fam:dense".to_string());
        rec_a.rejected = true;
        rec_a.evaluations[0].delta = None;
        rec_a.evaluations[0].regime_deltas =
            BTreeMap::from([("dense".to_string(), 8.0), ("sparse".to_string(), -10.0)]);
        rec_a.diff_sketch = Some(sketch_a.clone());

        let mut rec_b = current_test_record("spec-b", "sparse-specialist");
        rec_b.route_family_id = Some("fam:sparse".to_string());
        rec_b.rejected = true;
        rec_b.evaluations[0].delta = None;
        rec_b.evaluations[0].regime_deltas =
            BTreeMap::from([("dense".to_string(), -10.0), ("sparse".to_string(), 8.0)]);
        rec_b.diff_sketch = Some(sketch_b.clone());

        let patches = BTreeMap::from([
            (sketch_a.patch_sha256.clone(), PATCH_TOP_HUNK.to_string()),
            (sketch_b.patch_sha256.clone(), PATCH_BOTTOM_HUNK.to_string()),
        ]);

        let report = discover_crossovers(&[rec_a, rec_b], &patches, None, 1.0, None, 10);
        assert_eq!(report.candidates.len(), 1);
        let cand = &report.candidates[0];
        assert_eq!(cand.mode, CrossoverMode::ConditionalDispatch);
        assert!(
            cand.g_splice < 0.0,
            "expected g_splice < 0, got {}",
            cand.g_splice
        );
        assert!(
            cand.g_dispatch > 0.0,
            "expected g_dispatch > 0, got {}",
            cand.g_dispatch
        );
        assert!(cand.synthesized_patch.is_none());
        assert_eq!(cand.guidance, DISPATCH_GUIDANCE);
    }

    #[test]
    fn mutually_destructive_case_deltas_also_route_to_conditional_dispatch() {
        let sketch_a = extract_diff_sketch(PATCH_TOP_HUNK, Some("base-sha"));
        let sketch_b = extract_diff_sketch(PATCH_BOTTOM_HUNK, Some("base-sha"));

        let mut rec_a = current_test_record("case-a", "case-spec-a");
        rec_a.evaluations[0].delta = None;
        rec_a.evaluations[0].case_deltas = vec![8.0, -10.0];
        rec_a.diff_sketch = Some(sketch_a);

        let mut rec_b = current_test_record("case-b", "case-spec-b");
        rec_b.evaluations[0].delta = None;
        rec_b.evaluations[0].case_deltas = vec![-10.0, 8.0];
        rec_b.diff_sketch = Some(sketch_b);

        let report = discover_crossovers(&[rec_a, rec_b], &BTreeMap::new(), None, 1.0, None, 10);
        assert_eq!(report.candidates.len(), 1);
        assert_eq!(
            report.candidates[0].mode,
            CrossoverMode::ConditionalDispatch
        );
        assert!(report.candidates[0].g_splice < 0.0);
        assert!(report.candidates[0].g_dispatch > 0.0);
        assert!(report.candidates[0].synthesized_patch.is_none());
    }

    #[test]
    fn orthogonal_positive_hunks_produce_mechanical_splice_with_valid_combined_patch() {
        let sketch_a = extract_diff_sketch(PATCH_TOP_HUNK, Some("base-sha"));
        let sketch_b = extract_diff_sketch(PATCH_BOTTOM_HUNK, Some("base-sha"));

        let mut rec_a = current_test_record("opt-a", "simd-parse");
        rec_a.route_family_id = Some("fam:parse".to_string());
        rec_a.evaluations[0].delta = None;
        rec_a.evaluations[0].regime_deltas =
            BTreeMap::from([("small".to_string(), 4.0), ("large".to_string(), 3.0)]);
        rec_a.diff_sketch = Some(sketch_a.clone());

        let mut rec_b = current_test_record("opt-b", "vectored-flush");
        rec_b.route_family_id = Some("fam:flush".to_string());
        rec_b.evaluations[0].delta = None;
        rec_b.evaluations[0].regime_deltas =
            BTreeMap::from([("small".to_string(), 2.5), ("large".to_string(), 5.0)]);
        rec_b.diff_sketch = Some(sketch_b.clone());

        let patches = BTreeMap::from([
            (sketch_a.patch_sha256.clone(), PATCH_TOP_HUNK.to_string()),
            (sketch_b.patch_sha256.clone(), PATCH_BOTTOM_HUNK.to_string()),
        ]);

        let report = discover_crossovers(&[rec_a, rec_b], &patches, None, 1.0, None, 10);
        assert_eq!(report.candidates.len(), 1);
        let cand = &report.candidates[0];
        assert_eq!(cand.mode, CrossoverMode::MechanicalSplice);
        assert!(cand.g_splice > 0.0);
        assert!(cand.skeleton_jaccard < 0.25);

        let combined = cand
            .synthesized_patch
            .as_deref()
            .expect("mechanical splice should synthesize combined patch");
        assert!(combined.contains("@@ -10,4 +10,7 @@"));
        // First hunk added +3 net lines (7 - 4), so second hunk's new_start shifts 50 -> 53.
        assert!(
            combined.contains("@@ -50,4 +53,6 @@"),
            "combined patch had unexpected hunk offset:\n{combined}"
        );
        // Combined patch must re-parse cleanly into both hunks.
        let combined_sketch = extract_diff_sketch(combined, Some("base-sha"));
        assert_eq!(combined_sketch.hunks.len(), 2);
        assert_eq!(combined_sketch.hunks[0].base_start, 10);
        assert_eq!(combined_sketch.hunks[1].base_start, 50);
    }

    #[test]
    fn rejects_pairs_violating_diff3_gap_def_use_or_negative_epistasis() {
        // 1. Gap < 2 baseline lines: [10, 14) and [15, 19) only have 1 line gap -> rejected.
        let near_patch = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -15,4 +15,6 @@ fn adjacent() {
-let z = old();
+let mut y = 1usize;
+while y < 10 { y = y.wrapping_mul(3); }
"#;
        let sa = extract_diff_sketch(PATCH_TOP_HUNK, Some("base"));
        let sb_near = extract_diff_sketch(near_patch, Some("base"));
        let mut ra = current_test_record("a", "a");
        ra.evaluations[0].delta = Some(4.0);
        ra.diff_sketch = Some(sa.clone());
        let mut rb_near = current_test_record("b-near", "b-near");
        rb_near.evaluations[0].delta = Some(4.0);
        rb_near.diff_sketch = Some(sb_near);
        let rep_near = discover_crossovers(
            &[ra.clone(), rb_near],
            &BTreeMap::new(),
            None,
            1.0,
            None,
            10,
        );
        assert!(rep_near.candidates.is_empty());

        // 2. Def/Use conflict: patch A defines `shared_helper`, patch B calls `shared_helper`.
        let def_patch = "+++ b/src/x.rs\n@@ -10,2 +10,5 @@\n+fn shared_helper(v: u64) -> u64 {\n+    v.wrapping_mul(7) ^ 0x1234\n+}\n";
        let use_patch = "+++ b/src/x.rs\n@@ -80,2 +80,5 @@\n+let mut acc = 0u64;\n+for item in slice { acc += shared_helper(item); }\n";
        let mut r_def = current_test_record("def", "def");
        r_def.evaluations[0].delta = Some(5.0);
        r_def.diff_sketch = Some(extract_diff_sketch(def_patch, Some("base")));
        let mut r_use = current_test_record("use", "use");
        r_use.evaluations[0].delta = Some(5.0);
        r_use.diff_sketch = Some(extract_diff_sketch(use_patch, Some("base")));
        let rep_du = discover_crossovers(&[r_def, r_use], &BTreeMap::new(), None, 1.0, None, 10);
        assert!(rep_du.candidates.is_empty());

        // 3. NegativeEpistasis nogood blocks an otherwise orthogonal pair.
        let sb = extract_diff_sketch(PATCH_BOTTOM_HUNK, Some("base"));
        let mut rb = current_test_record("b", "b");
        rb.route_family_id = Some("fam:b".to_string());
        rb.evaluations[0].delta = Some(4.0);
        rb.diff_sketch = Some(sb);
        ra.route_family_id = Some("fam:a".to_string());
        ra.failure_genealogy = Some(FailureGenealogy {
            kind: FailureConstraintKind::NegativeEpistasis,
            paired_family: Some("fam:b".to_string()),
            ..FailureGenealogy::default()
        });
        let rep_epi = discover_crossovers(&[ra, rb], &BTreeMap::new(), None, 1.0, None, 10);
        assert!(rep_epi.candidates.is_empty());
    }

    #[test]
    fn scalar_fallback_respects_noise_stdev_bar() {
        let mut ra = current_test_record("s-a", "sa");
        ra.evaluations[0].delta = Some(2.0);
        ra.diff_sketch = Some(extract_diff_sketch(PATCH_TOP_HUNK, Some("base")));

        let mut rb = current_test_record("s-b", "sb");
        rb.evaluations[0].delta = Some(3.0);
        rb.diff_sketch = Some(extract_diff_sketch(PATCH_BOTTOM_HUNK, Some("base")));

        let high_noise = NoiseModel {
            n: 5,
            mean: 0.0,
            stdev: 2.5,
            robust_sigma: 2.5,
            ci95_halfwidth: 1.5,
            noise_band: 5.0,
            source_task_id: None,
            source_world_id: None,
            source_candidate_id: None,
            calibration_method: "paired_replicates".to_string(),
            confidence_tier: "calibrated".to_string(),
        };
        let blocked = discover_crossovers(
            &[ra.clone(), rb.clone()],
            &BTreeMap::new(),
            None,
            1.0,
            Some(&high_noise),
            10,
        );
        assert!(blocked.candidates.is_empty());

        let low_noise = NoiseModel {
            stdev: 0.5,
            robust_sigma: 0.5,
            noise_band: 1.0,
            ..high_noise
        };
        let allowed =
            discover_crossovers(&[ra, rb], &BTreeMap::new(), None, 1.0, Some(&low_noise), 10);
        assert_eq!(allowed.candidates.len(), 1);
        assert_eq!(allowed.candidates[0].mode, CrossoverMode::MechanicalSplice);
        assert!((allowed.candidates[0].synergy_score - 2.0).abs() < 1e-9);
    }

    #[test]
    fn synthesized_patch_sorts_out_of_order_hunks_deterministically() {
        // Pass bottom hunk first, top hunk second: combined patch must still sort [10, 50].
        let combined = synthesize_combined_patch(PATCH_BOTTOM_HUNK, PATCH_TOP_HUNK)
            .expect("combined patch should synthesize");
        let pos_top = combined
            .find("@@ -10,4 +10,7 @@")
            .expect("top hunk header missing");
        let pos_bot = combined
            .find("@@ -50,4 +53,6 @@")
            .expect("shifted bottom hunk header missing");
        assert!(pos_top < pos_bot, "hunks were not sorted:\n{combined}");
    }
}
