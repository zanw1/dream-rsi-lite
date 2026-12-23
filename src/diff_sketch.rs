//! Structural diff fingerprinting via Baker p-string normalization, MOSS robust
//! winnowing, Ertl SuperMinHash-64, hunk locus overlap, and failure nogoods.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};

use crate::model::{DiffSketch, FailureConstraintKind, FailureGenealogy, HunkLocus, LedgerRecord};

const K_GRAM: usize = 5;
const MICRO_K_GRAM: usize = 3;
const WINNOW_WINDOW: usize = 4;
const MICRO_TOKEN_THRESHOLD: usize = 8;
const SUPERMINHASH_TRIGGER_LEN: usize = 128;
const SUPERMINHASH_SLOTS: usize = 64;

const FNV_OFFSET_BASIS: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

#[derive(Clone, Debug, PartialEq, Eq)]
enum RawToken {
    /// Constant alphabet Sigma: keywords, operators, punctuation, primitive types, intrinsics.
    Const(String),
    /// Parameter alphabet Pi: local identifiers normalized via window-local Baker p-strings.
    Param(String),
    /// Numeric literal (replaced by `$NUM` in skeleton stream, verbatim in literal stream).
    NumLit(String),
    /// String or character literal (replaced by `$STR` in skeleton stream, verbatim in literal stream).
    StrLit(String),
}

/// Extract a deterministic structural `DiffSketch` from a unified diff patch.
pub fn extract_diff_sketch(patch: &str, base_artifact_hash: Option<&str>) -> DiffSketch {
    let patch_sha256 = format!("{:x}", Sha256::digest(patch.as_bytes()));

    let mut hunks = Vec::new();
    let mut added_tokens = Vec::new();
    let mut global_defs_set = BTreeSet::new();
    let mut global_uses_set = BTreeSet::new();

    let mut current_file: Option<String> = None;
    let mut in_hunk = false;
    let mut in_block_comment = false;

    for line in patch.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            in_hunk = false;
            in_block_comment = false;
            current_file = parse_diff_git_target(rest);
            continue;
        }
        if line.starts_with("--- ") {
            in_hunk = false;
            in_block_comment = false;
            continue;
        }
        if let Some(rest) = line.strip_prefix("+++ ") {
            in_hunk = false;
            in_block_comment = false;
            current_file = parse_plus_header_path(rest);
            continue;
        }
        if line.starts_with("@@ ") {
            in_block_comment = false;
            if let (Some(file), Some((base_start, base_len, _new_start, new_len, _))) =
                (current_file.as_deref(), parse_hunk_header(line))
            {
                hunks.push(HunkLocus {
                    file: file.to_string(),
                    base_start,
                    base_len,
                    add_len: new_len,
                });
                in_hunk = true;
            } else {
                in_hunk = false;
            }
            continue;
        }
        if !in_hunk {
            continue;
        }
        if let Some(added_line) = line.strip_prefix('+') {
            let Some(file) = current_file.as_deref() else {
                continue;
            };
            let line_tokens = lex_added_line(added_line, file, &mut in_block_comment);
            collect_defs_and_uses(
                &line_tokens,
                file,
                &mut global_defs_set,
                &mut global_uses_set,
            );
            added_tokens.extend(line_tokens);
        } else if line.starts_with('-') || line.starts_with(' ') || line.starts_with('\\') {
            // Explicitly ignore deleted lines, context lines, and no-newline markers.
            continue;
        } else {
            in_hunk = false;
            in_block_comment = false;
        }
    }

    let added_tokens_count = u32::try_from(added_tokens.len()).unwrap_or(u32::MAX);
    let (winnow_skel, winnow_lit) = build_winnow_fingerprints(&added_tokens);
    let smh64 = if winnow_skel.len() > SUPERMINHASH_TRIGGER_LEN {
        compute_superminhash64(&winnow_skel)
    } else {
        Vec::new()
    };

    DiffSketch {
        base_artifact_hash: base_artifact_hash.map(ToOwned::to_owned),
        patch_sha256,
        added_tokens_count,
        hunks,
        winnow_skel,
        winnow_lit,
        smh64,
        global_defs: global_defs_set.into_iter().collect(),
        global_uses: global_uses_set.into_iter().collect(),
    }
}

/// Count non-header added (`+`) and deleted (`-`) lines in a unified diff.
pub fn diff_lines_count(patch: &str) -> u32 {
    let mut count = 0u32;
    for line in patch.lines() {
        if line.starts_with("+++ ") || line == "+++" || line.starts_with("--- ") || line == "---" {
            continue;
        }
        if line.starts_with('+') || line.starts_with('-') {
            count = count.saturating_add(1);
        }
    }
    count
}

/// Compute Jaccard overlap over baseline `(file, line)` intervals covered by two hunk lists.
pub fn locus_overlap(a: &[HunkLocus], b: &[HunkLocus]) -> f64 {
    let intervals_a = merged_file_intervals(a);
    let intervals_b = merged_file_intervals(b);

    let area_a = total_interval_len(&intervals_a);
    let area_b = total_interval_len(&intervals_b);
    if area_a == 0 || area_b == 0 {
        return 0.0;
    }

    let mut intersection = 0u64;
    for (file, spans_a) in &intervals_a {
        if let Some(spans_b) = intervals_b.get(file) {
            intersection = intersection.saturating_add(interval_intersection_len(spans_a, spans_b));
        }
    }
    let union = area_a.saturating_add(area_b).saturating_sub(intersection);
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// Compute exact Jaccard similarity over two sorted `u64` fingerprint slices.
pub fn sorted_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (a_owned, b_owned);
    let a_sorted = if is_non_decreasing(a) {
        a
    } else {
        a_owned = sorted_dedup_copy(a);
        &a_owned
    };
    let b_sorted = if is_non_decreasing(b) {
        b
    } else {
        b_owned = sorted_dedup_copy(b);
        &b_owned
    };

    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter, mut union) = (0usize, 0usize);
    while i < a_sorted.len() && j < b_sorted.len() {
        let va = a_sorted[i];
        let vb = b_sorted[j];
        if va == vb {
            inter += 1;
            union += 1;
            i = advance_past_value(a_sorted, i, va);
            j = advance_past_value(b_sorted, j, vb);
        } else if va < vb {
            union += 1;
            i = advance_past_value(a_sorted, i, va);
        } else {
            union += 1;
            j = advance_past_value(b_sorted, j, vb);
        }
    }
    while i < a_sorted.len() {
        union += 1;
        i = advance_past_value(a_sorted, i, a_sorted[i]);
    }
    while j < b_sorted.len() {
        union += 1;
        j = advance_past_value(b_sorted, j, b_sorted[j]);
    }

    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

/// Compute asymmetric containment `|sub ∩ sup| / |sub|` over sorted `u64` slices.
pub fn sorted_containment(sub: &[u64], sup: &[u64]) -> f64 {
    if sub.is_empty() {
        return 0.0;
    }
    let (sub_owned, sup_owned);
    let sub_sorted = if is_non_decreasing(sub) {
        sub
    } else {
        sub_owned = sorted_dedup_copy(sub);
        &sub_owned
    };
    let sup_sorted = if is_non_decreasing(sup) {
        sup
    } else {
        sup_owned = sorted_dedup_copy(sup);
        &sup_owned
    };

    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter, mut sub_unique) = (0usize, 0usize);
    while i < sub_sorted.len() {
        let va = sub_sorted[i];
        sub_unique += 1;
        while j < sup_sorted.len() && sup_sorted[j] < va {
            j += 1;
        }
        if j < sup_sorted.len() && sup_sorted[j] == va {
            inter += 1;
        }
        i = advance_past_value(sub_sorted, i, va);
    }

    if sub_unique == 0 {
        0.0
    } else {
        inter as f64 / sub_unique as f64
    }
}

/// Build an IDF weight map over historical diff sketches.
///
/// Activates only when at least 8 sketches exist, down-weighting fingerprints
/// that appear in more than 25% of sketches (ubiquitous boilerplate).
pub fn build_idf_map(sketches: &[&DiffSketch]) -> BTreeMap<u64, f64> {
    let n = sketches.len();
    if n < 8 {
        return BTreeMap::new();
    }
    let mut doc_freq: BTreeMap<u64, usize> = BTreeMap::new();
    for sketch in sketches {
        let mut seen = BTreeSet::new();
        for &fp in &sketch.winnow_skel {
            if seen.insert(fp) {
                *doc_freq.entry(fp).or_default() += 1;
            }
        }
    }
    let n_f = n as f64;
    let ln4 = 4.0_f64.ln();
    let mut weights = BTreeMap::new();
    for (fp, df) in doc_freq {
        let ratio = df as f64 / n_f;
        if ratio > 0.25 {
            // Continuous at ratio == 0.25 (weight 1.0), decaying smoothly to 0.05 at ratio == 1.0.
            let weight = ((n_f / df as f64).ln() / ln4).clamp(0.05, 1.0);
            weights.insert(fp, weight);
        }
    }
    weights
}

/// Compute IDF-weighted Jaccard similarity using weights from `build_idf_map`.
///
/// Fingerprints absent from `idf_map` receive default weight `1.0`, so an empty
/// map yields exact `sorted_jaccard`.
pub fn weighted_jaccard(a: &[u64], b: &[u64], idf_map: &BTreeMap<u64, f64>) -> f64 {
    if idf_map.is_empty() {
        return sorted_jaccard(a, b);
    }
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let (a_owned, b_owned);
    let a_sorted = if is_non_decreasing(a) {
        a
    } else {
        a_owned = sorted_dedup_copy(a);
        &a_owned
    };
    let b_sorted = if is_non_decreasing(b) {
        b
    } else {
        b_owned = sorted_dedup_copy(b);
        &b_owned
    };

    let weight_of = |fp: u64| -> f64 { idf_map.get(&fp).copied().unwrap_or(1.0) };

    let (mut i, mut j) = (0usize, 0usize);
    let (mut inter_w, mut union_w) = (0.0f64, 0.0f64);
    while i < a_sorted.len() && j < b_sorted.len() {
        let va = a_sorted[i];
        let vb = b_sorted[j];
        if va == vb {
            let w = weight_of(va);
            inter_w += w;
            union_w += w;
            i = advance_past_value(a_sorted, i, va);
            j = advance_past_value(b_sorted, j, vb);
        } else if va < vb {
            union_w += weight_of(va);
            i = advance_past_value(a_sorted, i, va);
        } else {
            union_w += weight_of(vb);
            j = advance_past_value(b_sorted, j, vb);
        }
    }
    while i < a_sorted.len() {
        let va = a_sorted[i];
        union_w += weight_of(va);
        i = advance_past_value(a_sorted, i, va);
    }
    while j < b_sorted.len() {
        let vb = b_sorted[j];
        union_w += weight_of(vb);
        j = advance_past_value(b_sorted, j, vb);
    }

    if union_w <= 0.0 {
        0.0
    } else {
        (inter_w / union_w).clamp(0.0, 1.0)
    }
}

/// Compute a deterministic 64-slot Ertl SuperMinHash sketch for bounded
/// constant-time similarity estimation on large patches.
pub fn compute_superminhash64(fingerprints: &[u64]) -> Vec<u64> {
    if fingerprints.is_empty() {
        return Vec::new();
    }
    let m = SUPERMINHASH_SLOTS;
    let init_val = (m as u64) << 53;
    let mut h = vec![init_val; m];
    let mut q = vec![0u64; m];
    let mut p = vec![0usize; m];
    let mut b = vec![0usize; m + 1];
    b[m] = m;
    let mut a = m;

    let mut unique = sorted_dedup_copy(fingerprints);
    unique.dedup();

    for (idx, &elem) in unique.iter().enumerate() {
        let iter_id = (idx as u64) + 1;
        let mut rng_state = elem ^ 0x9e3779b97f4a7c15;
        for j in 0..m {
            if j > a {
                break;
            }
            let r_bits = next_splitmix64(&mut rng_state) >> 11;
            let k_rand = next_splitmix64(&mut rng_state);
            let k = j + (k_rand % (m - j) as u64) as usize;

            if q[j] != iter_id {
                q[j] = iter_id;
                p[j] = j;
            }
            if q[k] != iter_id {
                q[k] = iter_id;
                p[k] = k;
            }
            p.swap(j, k);

            let c = p[j];
            let candidate = ((j as u64) << 53) | r_bits;
            if candidate < h[c] {
                let old_j = (h[c] >> 53) as usize;
                h[c] = candidate;
                if j < old_j {
                    b[old_j] -= 1;
                    b[j] += 1;
                    while a > 0 && b[a] == 0 {
                        a -= 1;
                    }
                }
            }
        }
    }
    h
}

/// Estimate Jaccard similarity between two equal-length SuperMinHash-64 sketches.
pub fn superminhash_jaccard(a: &[u64], b: &[u64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let matches = a.iter().zip(b.iter()).filter(|(x, y)| x == y).count();
    matches as f64 / a.len() as f64
}

/// Collect explicit failure genealogies and derive `NoiseFloorSaturated` nogoods
/// from route families with at least 3 rejected/failed sketched attempts and no
/// confirmed high gain.
pub fn derive_failure_nogoods(
    records: &[LedgerRecord],
    task_id: &str,
    world_id: &str,
) -> Vec<FailureGenealogy> {
    let mut nogoods = Vec::new();
    let mut by_family: BTreeMap<String, Vec<&LedgerRecord>> = BTreeMap::new();

    for record in records {
        if record.task_id != task_id || record.world_id != world_id {
            continue;
        }
        if let Some(genealogy) = &record.failure_genealogy {
            nogoods.push(genealogy.clone());
        }
        by_family
            .entry(record.resolved_family())
            .or_default()
            .push(record);
    }

    for (family, family_records) in by_family {
        if family_records.iter().any(|r| has_confirmed_high_gain(r)) {
            continue;
        }
        let failed_sketches: Vec<&[u64]> = family_records
            .iter()
            .filter(|r| is_rejected_or_failed(r))
            .filter_map(|r| r.diff_sketch.as_ref())
            .filter(|s| !s.winnow_skel.is_empty())
            .map(|s| s.winnow_skel.as_slice())
            .collect();
        if failed_sketches.len() < 3 {
            continue;
        }
        let winnow_core = intersect_all_sorted(&failed_sketches);
        if !winnow_core.is_empty() {
            nogoods.push(FailureGenealogy {
                kind: FailureConstraintKind::NoiseFloorSaturated,
                paired_family: Some(family.clone()),
                winnow_core,
                summary: Some(format!(
                    "derived from {} rejected/failed sketched attempts in family `{family}`",
                    failed_sketches.len()
                )),
                ..FailureGenealogy::default()
            });
        }
    }

    nogoods
}

/// Parse a unified diff hunk header `@@ -base_start[,base_len] +new_start[,new_len] @@[suffix]`.
pub(crate) fn parse_hunk_header(line: &str) -> Option<(u32, u32, u32, u32, &str)> {
    let rest = line.strip_prefix("@@ ")?;
    let end_marker = rest.find(" @@")?;
    let coords = &rest[..end_marker];
    let suffix = &rest[end_marker + 3..];

    let mut parts = coords.split_whitespace();
    let old_part = parts.next()?.strip_prefix('-')?;
    let new_part = parts.next()?.strip_prefix('+')?;

    let (base_start, base_len) = parse_range_pair(old_part)?;
    let (new_start, new_len) = parse_range_pair(new_part)?;
    Some((base_start, base_len, new_start, new_len, suffix))
}

fn parse_range_pair(spec: &str) -> Option<(u32, u32)> {
    if let Some((start, len)) = spec.split_once(',') {
        Some((start.parse().ok()?, len.parse().ok()?))
    } else {
        Some((spec.parse().ok()?, 1))
    }
}

fn parse_diff_git_target(rest: &str) -> Option<String> {
    let target = rest.split_whitespace().last()?;
    normalize_diff_path(target)
}

fn parse_plus_header_path(rest: &str) -> Option<String> {
    let path_part = rest.split('\t').next().unwrap_or(rest).trim();
    normalize_diff_path(path_part)
}

fn normalize_diff_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('"');
    if trimmed.is_empty() || trimmed == "/dev/null" {
        return None;
    }
    let stripped = trimmed.strip_prefix("b/").unwrap_or(trimmed);
    if stripped.is_empty() || stripped == "/dev/null" {
        None
    } else {
        Some(stripped.to_string())
    }
}

fn is_hash_comment_file(file: &str) -> bool {
    let lower = file.to_ascii_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    matches!(
        ext,
        "py" | "pyi" | "sh" | "bash" | "zsh" | "toml" | "yaml" | "yml" | "rb" | "mk"
    ) || lower.ends_with("/makefile")
        || lower == "makefile"
        || lower.ends_with("/dockerfile")
        || lower == "dockerfile"
}

fn is_single_quote_string_file(file: &str) -> bool {
    let lower = file.to_ascii_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    matches!(
        ext,
        "py" | "pyi" | "sh" | "bash" | "zsh" | "js" | "jsx" | "ts" | "tsx" | "rb" | "sql" | "toml"
    )
}

/// Lex a single added (`+`) line into normalized raw tokens while stripping
/// language-appropriate comments.
fn lex_added_line(line: &str, file: &str, in_block_comment: &mut bool) -> Vec<RawToken> {
    let hash_comments = is_hash_comment_file(file);
    let single_quote_strings = is_single_quote_string_file(file);
    let bytes = line.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < len {
        if *in_block_comment {
            if i + 1 < len && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                *in_block_comment = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }

        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        // Comments (skipped outside strings).
        if hash_comments {
            if b == b'#' {
                break;
            }
        } else {
            if i + 1 < len && b == b'/' && bytes[i + 1] == b'/' {
                break;
            }
            if i + 1 < len && b == b'/' && bytes[i + 1] == b'*' {
                *in_block_comment = true;
                i += 2;
                continue;
            }
        }

        // Double-quoted string literal.
        if b == b'"' {
            let start = i;
            i += 1;
            while i < len {
                if bytes[i] == b'\\' && i + 1 < len {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            out.push(RawToken::StrLit(line[start..i].to_string()));
            continue;
        }

        // Single-quoted string or char literal (preserving Rust lifetimes `'a`).
        if b == b'\'' {
            if single_quote_strings {
                let start = i;
                i += 1;
                while i < len {
                    if bytes[i] == b'\\' && i + 1 < len {
                        i += 2;
                    } else if bytes[i] == b'\'' {
                        i += 1;
                        break;
                    } else {
                        i += 1;
                    }
                }
                out.push(RawToken::StrLit(line[start..i].to_string()));
                continue;
            } else if let Some(end) = try_consume_char_literal(bytes, i) {
                out.push(RawToken::StrLit(line[i..end].to_string()));
                i = end;
                continue;
            }
        }

        // Numeric literal (decimal, hex, binary, octal, float, suffixes).
        if b.is_ascii_digit() {
            let start = i;
            i = consume_numeric_literal(bytes, i);
            out.push(RawToken::NumLit(line[start..i].to_string()));
            continue;
        }

        // Identifier or keyword.
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let ident = &line[start..i];
            let after_dot = matches!(out.last(), Some(RawToken::Const(op)) if op == ".");
            if is_const_alphabet_ident(ident, file, after_dot) {
                out.push(RawToken::Const(ident.to_string()));
            } else {
                out.push(RawToken::Param(ident.to_string()));
            }
            continue;
        }

        // Multi-character operators and punctuation.
        if let Some(op_len) = match_multi_char_op(bytes, i) {
            out.push(RawToken::Const(line[i..i + op_len].to_string()));
            i += op_len;
            continue;
        }

        // Single ASCII punctuation or UTF-8 scalar fallback.
        if b.is_ascii() {
            out.push(RawToken::Const(line[i..i + 1].to_string()));
            i += 1;
        } else {
            let ch = line[i..].chars().next().unwrap_or(' ');
            if ch.is_alphanumeric() {
                out.push(RawToken::Param(ch.to_string()));
            }
            i += ch.len_utf8();
        }
    }

    out
}

fn try_consume_char_literal(bytes: &[u8], start: usize) -> Option<usize> {
    let len = bytes.len();
    if start + 2 >= len || bytes[start] != b'\'' {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        // Escape sequences like `'\n'`, `'\x7f'`, `'\u{1f}'`.
        let mut j = start + 2;
        while j < len && j <= start + 12 {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            if bytes[j].is_ascii_whitespace() {
                return None;
            }
            j += 1;
        }
        None
    } else if bytes[start + 2] == b'\'' {
        Some(start + 3)
    } else {
        None
    }
}

fn consume_numeric_literal(bytes: &[u8], start: usize) -> usize {
    let len = bytes.len();
    let mut i = start;
    if i + 1 < len
        && bytes[i] == b'0'
        && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
    {
        i += 2;
        while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        return i;
    }

    while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
        i += 1;
    }
    // Decimal point only when followed by a digit (avoids swallowing `0..len` or `0.abs()`).
    if i + 1 < len && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
        i += 1;
        while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
            i += 1;
        }
    }
    // Exponent part (e.g. `1e-5`, `2.5E+3`).
    if i < len && matches!(bytes[i], b'e' | b'E') {
        let mut j = i + 1;
        if j < len && matches!(bytes[j], b'+' | b'-') {
            j += 1;
        }
        if j < len && bytes[j].is_ascii_digit() {
            i = j;
            while i < len && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
        }
    }
    // Numeric type suffix (`u64`, `usize`, `f32`, `ULL`, etc.).
    while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    i
}

fn match_multi_char_op(bytes: &[u8], i: usize) -> Option<usize> {
    let rem = &bytes[i..];
    if rem.len() >= 3 {
        let tri = &rem[..3];
        if matches!(tri, b"<<=" | b">>=" | b"..=" | b"...") {
            return Some(3);
        }
    }
    if rem.len() >= 2 {
        let di = &rem[..2];
        if matches!(
            di,
            b"=="
                | b"!="
                | b"<="
                | b">="
                | b"&&"
                | b"||"
                | b"<<"
                | b">>"
                | b"+="
                | b"-="
                | b"*="
                | b"/="
                | b"%="
                | b"&="
                | b"|="
                | b"^="
                | b"->"
                | b"=>"
                | b"::"
                | b".."
                | b"**"
                | b"//"
        ) {
            return Some(2);
        }
    }
    None
}

/// Constant alphabet Sigma: language keywords, primitive/core types, and
/// stdlib/SIMD/syscall intrinsics preserved verbatim in skeleton hashes.
/// Short method names (`sum`, `len`, `min`, `max`, ...) are only treated as
/// constants in method-call position (immediately after `.`) so renaming a
/// local variable to `sum` or `len` cannot evade Baker Type-2 clone detection.
fn is_const_alphabet_ident(ident: &str, file: &str, after_dot: bool) -> bool {
    is_language_keyword(ident, file)
        || is_primitive_or_core_type(ident)
        || is_stdlib_or_simd_intrinsic(ident)
        || (after_dot && is_stdlib_method_name(ident))
}

fn file_extension(file: &str) -> &str {
    file.rsplit('.').next().unwrap_or("")
}

fn is_language_keyword(ident: &str, file: &str) -> bool {
    if matches!(
        ident,
        "as" | "async"
            | "await"
            | "break"
            | "const"
            | "continue"
            | "crate"
            | "dyn"
            | "else"
            | "enum"
            | "extern"
            | "false"
            | "fn"
            | "for"
            | "if"
            | "impl"
            | "in"
            | "let"
            | "loop"
            | "match"
            | "mod"
            | "move"
            | "mut"
            | "pub"
            | "ref"
            | "return"
            | "self"
            | "Self"
            | "static"
            | "struct"
            | "super"
            | "trait"
            | "true"
            | "type"
            | "unsafe"
            | "use"
            | "where"
            | "while"
            | "auto"
            | "case"
            | "catch"
            | "class"
            | "constexpr"
            | "do"
            | "explicit"
            | "friend"
            | "goto"
            | "inline"
            | "namespace"
            | "noexcept"
            | "nullptr"
            | "operator"
            | "private"
            | "protected"
            | "public"
            | "register"
            | "restrict"
            | "sizeof"
            | "switch"
            | "template"
            | "this"
            | "throw"
            | "try"
            | "typedef"
            | "typename"
            | "union"
            | "using"
            | "virtual"
            | "volatile"
            | "__global__"
            | "__device__"
            | "__host__"
            | "__shared__"
            | "__restrict__"
            | "__forceinline__"
            | "def"
            | "func"
            | "function"
            | "nil"
            | "None"
            | "null"
            | "True"
            | "False"
    ) {
        return true;
    }

    let ext = file_extension(file);
    if ext.eq_ignore_ascii_case("py") || ext.eq_ignore_ascii_case("pyi") {
        return matches!(
            ident,
            "and"
                | "assert"
                | "del"
                | "elif"
                | "except"
                | "finally"
                | "from"
                | "global"
                | "import"
                | "is"
                | "lambda"
                | "nonlocal"
                | "not"
                | "or"
                | "pass"
                | "raise"
                | "with"
                | "yield"
        );
    }
    if ext.eq_ignore_ascii_case("go") {
        return matches!(
            ident,
            "chan"
                | "default"
                | "defer"
                | "go"
                | "interface"
                | "map"
                | "package"
                | "range"
                | "select"
                | "var"
        );
    }
    if ext.eq_ignore_ascii_case("js")
        || ext.eq_ignore_ascii_case("jsx")
        || ext.eq_ignore_ascii_case("ts")
        || ext.eq_ignore_ascii_case("tsx")
    {
        return matches!(
            ident,
            "default" | "delete" | "export" | "import" | "interface" | "new" | "undefined" | "var"
        );
    }
    false
}

fn is_stdlib_method_name(ident: &str) -> bool {
    matches!(
        ident,
        "len"
            | "is_empty"
            | "push"
            | "pop"
            | "get"
            | "clear"
            | "fill"
            | "swap"
            | "take"
            | "replace"
            | "reserve"
            | "resize"
            | "extend"
            | "retain"
            | "drain"
            | "dedup"
            | "sort"
            | "chunks"
            | "windows"
            | "iter"
            | "iter_mut"
            | "into_iter"
            | "enumerate"
            | "zip"
            | "filter"
            | "fold"
            | "sum"
            | "min"
            | "max"
            | "clamp"
            | "abs"
            | "sqrt"
            | "fma"
            | "mul_add"
    )
}

fn is_primitive_or_core_type(ident: &str) -> bool {
    matches!(
        ident,
        "u8" | "u16"
            | "u32"
            | "u64"
            | "u128"
            | "usize"
            | "i8"
            | "i16"
            | "i32"
            | "i64"
            | "i128"
            | "isize"
            | "f16"
            | "f32"
            | "f64"
            | "bool"
            | "char"
            | "str"
            | "void"
            | "int"
            | "short"
            | "long"
            | "signed"
            | "unsigned"
            | "float"
            | "double"
            | "size_t"
            | "ssize_t"
            | "ptrdiff_t"
            | "uint8_t"
            | "uint16_t"
            | "uint32_t"
            | "uint64_t"
            | "int8_t"
            | "int16_t"
            | "int32_t"
            | "int64_t"
            | "uintptr_t"
            | "intptr_t"
            | "Vec"
            | "Box"
            | "Option"
            | "Result"
            | "Some"
            | "Ok"
            | "Err"
            | "String"
            | "HashMap"
            | "HashSet"
            | "BTreeMap"
            | "BTreeSet"
            | "VecDeque"
            | "Arc"
            | "Rc"
            | "Cell"
            | "RefCell"
            | "Mutex"
            | "AtomicU64"
            | "AtomicUsize"
            | "Ordering"
            | "std"
            | "core"
            | "alloc"
    )
}

fn is_stdlib_or_simd_intrinsic(ident: &str) -> bool {
    if ident.starts_with("_mm_")
        || ident.starts_with("_mm256_")
        || ident.starts_with("_mm512_")
        || ident.starts_with("__builtin_")
    {
        return true;
    }
    matches!(
        ident,
        "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "wrapping_neg"
            | "saturating_add"
            | "saturating_sub"
            | "saturating_mul"
            | "checked_add"
            | "checked_sub"
            | "checked_mul"
            | "overflowing_add"
            | "rotate_left"
            | "rotate_right"
            | "leading_zeros"
            | "trailing_zeros"
            | "count_ones"
            | "count_zeros"
            | "swap_bytes"
            | "reverse_bits"
            | "next_power_of_two"
            | "is_power_of_two"
            | "sort"
            | "sort_unstable"
            | "sort_by"
            | "sort_unstable_by"
            | "select_nth_unstable"
            | "binary_search"
            | "partition_point"
            | "extend_from_slice"
            | "copy_from_slice"
            | "copy_within"
            | "clone_from_slice"
            | "chunks_exact"
            | "with_capacity"
            | "get_unchecked"
            | "get_unchecked_mut"
            | "as_ptr"
            | "as_mut_ptr"
            | "as_slice"
            | "as_bytes"
            | "from_le_bytes"
            | "from_be_bytes"
            | "from_ne_bytes"
            | "to_le_bytes"
            | "to_be_bytes"
            | "to_ne_bytes"
            | "transmute"
            | "align_to"
            | "pread"
            | "pwrite"
            | "mmap"
            | "munmap"
            | "madvise"
            | "memcpy"
            | "memmove"
            | "memset"
            | "memcmp"
            | "memchr"
            | "memrchr"
            | "strlen"
            | "prefetch"
            | "likely"
            | "unlikely"
            | "simd"
            | "avx"
            | "avx2"
            | "avx512"
            | "sse"
            | "sse2"
            | "sse4"
            | "neon"
            | "sve"
            | "vld1q_u8"
            | "vst1q_u8"
            | "__syncthreads"
            | "threadIdx"
            | "blockIdx"
            | "blockDim"
            | "gridDim"
            | "shfl_sync"
            | "ballot_sync"
            | "atomicAdd"
            | "atomicCAS"
            | "malloc"
            | "calloc"
            | "realloc"
            | "numpy"
            | "torch"
            | "numba"
            | "prange"
    )
}

fn token_ident_str(tok: &RawToken) -> Option<&str> {
    match tok {
        RawToken::Param(s) => Some(s.as_str()),
        RawToken::Const(s)
            if s.bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') =>
        {
            Some(s.as_str())
        }
        _ => None,
    }
}

/// Extract declared global symbols and referenced non-keyword identifiers (`len >= 4`).
fn collect_defs_and_uses(
    tokens: &[RawToken],
    file: &str,
    defs: &mut BTreeSet<String>,
    uses: &mut BTreeSet<String>,
) {
    for (idx, tok) in tokens.iter().enumerate() {
        if let Some(ident) = token_ident_str(tok) {
            if ident.len() >= 4
                && !is_language_keyword(ident, file)
                && !is_primitive_or_core_type(ident)
            {
                uses.insert(ident.to_string());
            }
        }

        let RawToken::Const(kw) = tok else {
            continue;
        };
        if !matches!(
            kw.as_str(),
            "fn" | "struct"
                | "enum"
                | "const"
                | "static"
                | "type"
                | "trait"
                | "def"
                | "class"
                | "pub"
        ) {
            continue;
        }
        // Avoid treating `*const T` pointer qualifiers as `const` declarations.
        if kw == "const"
            && idx > 0
            && matches!(&tokens[idx - 1], RawToken::Const(prev) if prev == "*")
        {
            continue;
        }

        let mut j = idx + 1;
        if kw == "pub" {
            // Skip visibility scope like `pub(crate)` or `pub(super)`.
            if matches!(tokens.get(j), Some(RawToken::Const(op)) if op == "(") {
                j += 1;
                while j < tokens.len() {
                    if matches!(&tokens[j], RawToken::Const(op) if op == ")") {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
            }
            // Skip declaration modifiers following `pub`.
            while j < tokens.len() {
                match &tokens[j] {
                    RawToken::Const(m)
                        if matches!(
                            m.as_str(),
                            "async"
                                | "unsafe"
                                | "const"
                                | "extern"
                                | "default"
                                | "fn"
                                | "struct"
                                | "enum"
                                | "static"
                                | "type"
                                | "trait"
                                | "def"
                                | "class"
                                | "mut"
                        ) =>
                    {
                        j += 1;
                    }
                    RawToken::StrLit(_)
                        if j > 0
                            && matches!(&tokens[j - 1], RawToken::Const(prev) if prev == "extern") =>
                    {
                        j += 1;
                    }
                    _ => break,
                }
            }
        } else {
            while j < tokens.len() {
                match &tokens[j] {
                    RawToken::Const(m) if matches!(m.as_str(), "mut" | "unsafe" | "async") => {
                        j += 1;
                    }
                    // Handle C/C++ `const int NAME` / `static size_t NAME`.
                    RawToken::Const(m)
                        if matches!(kw.as_str(), "const" | "static")
                            && is_primitive_or_core_type(m)
                            && tokens
                                .get(j + 1)
                                .and_then(token_ident_str)
                                .is_some_and(|next| !is_language_keyword(next, file)) =>
                    {
                        j += 1;
                    }
                    _ => break,
                }
            }
        }

        if let Some(name) = tokens.get(j).and_then(token_ident_str) {
            if !is_language_keyword(name, file) && !is_primitive_or_core_type(name) {
                defs.insert(name.to_string());
            }
        }
    }
}

/// Build deduplicated, sorted skeleton and literal fingerprints using Baker
/// window-local p-strings and MOSS Robust Winnowing (`k=5, w=4, t=8`), with
/// direct micro-edit hashing for patches shorter than 8 tokens.
fn build_winnow_fingerprints(tokens: &[RawToken]) -> (Vec<u64>, Vec<u64>) {
    let n = tokens.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }

    if n < MICRO_TOKEN_THRESHOLD {
        let mut skel = Vec::new();
        let mut lit = Vec::new();

        // Always include whole-sequence hash so even 1-2 token tweaks are captured.
        let (ws, wl) = hash_baker_window(tokens, 0x57);
        skel.push(ws);
        lit.push(wl);

        if n >= MICRO_K_GRAM {
            for window in tokens.windows(MICRO_K_GRAM) {
                let (hs, hl) = hash_baker_window(window, 0x33);
                skel.push(hs);
                lit.push(hl);
            }
        }

        skel.sort_unstable();
        skel.dedup();
        lit.sort_unstable();
        lit.dedup();
        return (skel, lit);
    }

    let num_grams = n - K_GRAM + 1;
    let mut skel_hashes = Vec::with_capacity(num_grams);
    let mut lit_hashes = Vec::with_capacity(num_grams);
    for window in tokens.windows(K_GRAM) {
        let (hs, hl) = hash_baker_window(window, 0x53);
        skel_hashes.push(hs);
        lit_hashes.push(hl);
    }

    (
        robust_winnow(&skel_hashes, WINNOW_WINDOW),
        robust_winnow(&lit_hashes, WINNOW_WINDOW),
    )
}

/// Compute window-local Baker p-string hashes for both skeleton and literal streams.
fn hash_baker_window(window: &[RawToken], domain: u8) -> (u64, u64) {
    let mut params: Vec<&str> = Vec::with_capacity(window.len());
    let mut h_skel = fnv1a_byte(FNV_OFFSET_BASIS, domain);
    let mut h_lit = fnv1a_byte(FNV_OFFSET_BASIS, domain ^ 0xa5);

    for tok in window {
        match tok {
            RawToken::Const(s) => {
                h_skel = fnv1a_tagged(h_skel, 0x01, s.as_bytes());
                h_lit = fnv1a_tagged(h_lit, 0x01, s.as_bytes());
            }
            RawToken::Param(name) => {
                let ord = if let Some(pos) = params.iter().position(|p| *p == name.as_str()) {
                    pos
                } else {
                    params.push(name.as_str());
                    params.len() - 1
                };
                let ord_bytes = [ord as u8];
                h_skel = fnv1a_tagged(h_skel, 0x02, &ord_bytes);
                h_lit = fnv1a_tagged(h_lit, 0x02, &ord_bytes);
            }
            RawToken::NumLit(raw) => {
                h_skel = fnv1a_tagged(h_skel, 0x03, b"$NUM");
                h_lit = fnv1a_tagged(h_lit, 0x03, raw.as_bytes());
            }
            RawToken::StrLit(raw) => {
                h_skel = fnv1a_tagged(h_skel, 0x04, b"$STR");
                h_lit = fnv1a_tagged(h_lit, 0x04, raw.as_bytes());
            }
        }
    }

    (splitmix64(h_skel), splitmix64(h_lit))
}

/// MOSS Robust Winnowing (Schleimer, Wilkerson, Aiken, SIGMOD 2003).
fn robust_winnow(hashes: &[u64], window_size: usize) -> Vec<u64> {
    if hashes.is_empty() {
        return Vec::new();
    }
    if hashes.len() < window_size {
        let mut out = hashes.to_vec();
        out.sort_unstable();
        out.dedup();
        return out;
    }

    let mut selected = Vec::new();
    let mut prev_pos: Option<usize> = None;

    for start in 0..=(hashes.len() - window_size) {
        let end = start + window_size;
        let mut min_val = u64::MAX;
        for &val in &hashes[start..end] {
            if val < min_val {
                min_val = val;
            }
        }
        // Robust tie-break: retain previous minimum position if still in window and tied.
        if let Some(pos) = prev_pos {
            if pos >= start && hashes[pos] == min_val {
                continue;
            }
        }
        // Otherwise pick the rightmost minimum in the window.
        let mut best_pos = start;
        for (offset, &val) in hashes[start..end].iter().enumerate() {
            if val == min_val {
                best_pos = start + offset;
            }
        }
        prev_pos = Some(best_pos);
        selected.push(hashes[best_pos]);
    }

    selected.sort_unstable();
    selected.dedup();
    selected
}

fn fnv1a_byte(mut h: u64, b: u8) -> u64 {
    h ^= b as u64;
    h.wrapping_mul(FNV_PRIME)
}

fn fnv1a_tagged(mut h: u64, tag: u8, bytes: &[u8]) -> u64 {
    h = fnv1a_byte(h, tag);
    for &b in bytes {
        h = fnv1a_byte(h, b);
    }
    fnv1a_byte(h, 0xff)
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

fn next_splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}

fn merged_file_intervals(hunks: &[HunkLocus]) -> BTreeMap<&str, Vec<(u64, u64)>> {
    let mut by_file: BTreeMap<&str, Vec<(u64, u64)>> = BTreeMap::new();
    for hunk in hunks {
        let lo = hunk.base_start as u64;
        let hi = lo.saturating_add(hunk.base_len.max(1) as u64);
        by_file
            .entry(hunk.file.as_str())
            .or_default()
            .push((lo, hi));
    }
    for spans in by_file.values_mut() {
        spans.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for (lo, hi) in spans.drain(..) {
            if let Some(last) = merged.last_mut() {
                if lo <= last.1 {
                    last.1 = last.1.max(hi);
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        *spans = merged;
    }
    by_file
}

fn total_interval_len(by_file: &BTreeMap<&str, Vec<(u64, u64)>>) -> u64 {
    by_file
        .values()
        .flat_map(|spans| spans.iter())
        .map(|(lo, hi)| hi.saturating_sub(*lo))
        .sum()
}

fn interval_intersection_len(a: &[(u64, u64)], b: &[(u64, u64)]) -> u64 {
    let (mut i, mut j) = (0usize, 0usize);
    let mut total = 0u64;
    while i < a.len() && j < b.len() {
        let lo = a[i].0.max(b[j].0);
        let hi = a[i].1.min(b[j].1);
        if lo < hi {
            total = total.saturating_add(hi - lo);
        }
        if a[i].1 <= b[j].1 {
            i += 1;
        } else {
            j += 1;
        }
    }
    total
}

fn is_non_decreasing(slice: &[u64]) -> bool {
    slice.windows(2).all(|pair| pair[0] <= pair[1])
}

fn sorted_dedup_copy(slice: &[u64]) -> Vec<u64> {
    let mut copy = slice.to_vec();
    copy.sort_unstable();
    copy.dedup();
    copy
}

fn advance_past_value(slice: &[u64], mut idx: usize, val: u64) -> usize {
    while idx < slice.len() && slice[idx] == val {
        idx += 1;
    }
    idx
}

fn intersect_all_sorted(sets: &[&[u64]]) -> Vec<u64> {
    let Some((first, rest)) = sets.split_first() else {
        return Vec::new();
    };
    let mut acc = sorted_dedup_copy(first);
    for &next in rest {
        if acc.is_empty() {
            break;
        }
        let next_sorted = sorted_dedup_copy(next);
        let mut inter = Vec::new();
        let (mut i, mut j) = (0usize, 0usize);
        while i < acc.len() && j < next_sorted.len() {
            if acc[i] == next_sorted[j] {
                inter.push(acc[i]);
                i += 1;
                j += 1;
            } else if acc[i] < next_sorted[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        acc = inter;
    }
    acc
}

fn has_confirmed_high_gain(record: &LedgerRecord) -> bool {
    if record.submitted || record.fail_class == "adopted_candidate" {
        return true;
    }
    if record.rejected {
        return false;
    }
    let deltas = record.deltas();
    if deltas.is_empty() {
        return false;
    }
    let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
    mean >= 3.0 || (deltas.len() >= 2 && mean >= 2.0)
}

fn is_rejected_or_failed(record: &LedgerRecord) -> bool {
    record.rejected
        || record.failure_genealogy.is_some()
        || matches!(
            record.fail_class.as_str(),
            "hard_unrecoverable" | "repeated_hopeless" | "weak_underexplored" | "fixable"
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::current_test_record;

    #[test]
    fn type2_full_variable_rename_and_comments_yield_identical_winnow_sketches() {
        let patch_a = r#"diff --git a/src/solver.rs b/src/solver.rs
--- a/src/solver.rs
+++ b/src/solver.rs
@@ -40,12 +40,15 @@ fn aggregate() {
 // unchanged context
-let old_val = fallback(x);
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

        let patch_b = r#"diff --git a/src/solver.rs b/src/solver.rs
--- a/src/solver.rs
+++ b/src/solver.rs
@@ -40,12 +40,18 @@ fn aggregate() {
 // completely different context line
-let old_val = something_else(y);
+/* Open-addressing hash lookup with different variable names */
+let m = cap - 1; // bitmask
+let mut idx = (k.wrapping_mul(0x9e3779b97f4a7c15) >> 32) as usize & m;
+while keys[idx] != 0 {
+    // linear probe step
+    if keys[idx] == k {
+        freq[idx] += 1;
+        return idx;
+    }
+    idx = (idx + 1) & m;
+}
+keys[idx] = k;
+freq[idx] = 1;
"#;

        let sa = extract_diff_sketch(patch_a, Some("base-1"));
        let sb = extract_diff_sketch(patch_b, Some("base-1"));

        assert_ne!(sa.patch_sha256, sb.patch_sha256);
        assert_eq!(locus_overlap(&sa.hunks, &sb.hunks), 1.0);
        assert!(!sa.winnow_skel.is_empty());
        assert_eq!(sorted_jaccard(&sa.winnow_skel, &sb.winnow_skel), 1.0);
        assert_eq!(sorted_jaccard(&sa.winnow_lit, &sb.winnow_lit), 1.0);
    }

    #[test]
    fn parameter_sweep_keeps_skeleton_identical_while_separating_literals() {
        let patch_a = r#"diff --git a/src/tune.rs b/src/tune.rs
--- a/src/tune.rs
+++ b/src/tune.rs
@@ -12,4 +12,4 @@
-const BLOCK: usize = 32;
+const BLOCK: usize = 64;
+const PREFETCH_DIST: usize = 16;
+const UNROLL: usize = 4;
"#;
        let patch_b = r#"diff --git a/src/tune.rs b/src/tune.rs
--- a/src/tune.rs
+++ b/src/tune.rs
@@ -12,4 +12,4 @@
-const BLOCK: usize = 32;
+const BLOCK: usize = 128;
+const PREFETCH_DIST: usize = 32;
+const UNROLL: usize = 8;
"#;
        let sa = extract_diff_sketch(patch_a, None);
        let sb = extract_diff_sketch(patch_b, None);

        assert_eq!(sorted_jaccard(&sa.winnow_skel, &sb.winnow_skel), 1.0);
        assert!(
            sorted_jaccard(&sa.winnow_lit, &sb.winnow_lit) < 0.85,
            "lit jaccard was {}",
            sorted_jaccard(&sa.winnow_lit, &sb.winnow_lit)
        );
    }

    #[test]
    fn micro_edit_below_eight_tokens_supports_constant_tweak_and_rename() {
        let p1 =
            "+++ b/src/cfg.rs\n@@ -5,1 +5,1 @@\n-const N: usize = 8;\n+const STEP: usize = 64;\n";
        let p2 =
            "+++ b/src/cfg.rs\n@@ -5,1 +5,1 @@\n-const N: usize = 8;\n+const STRIDE: usize = 64;\n";
        let p3 =
            "+++ b/src/cfg.rs\n@@ -5,1 +5,1 @@\n-const N: usize = 8;\n+const STEP: usize = 128;\n";

        let s1 = extract_diff_sketch(p1, None);
        let s2 = extract_diff_sketch(p2, None);
        let s3 = extract_diff_sketch(p3, None);

        assert!(s1.added_tokens_count < 8);
        assert!(!s1.winnow_skel.is_empty());
        assert_eq!(sorted_jaccard(&s1.winnow_skel, &s2.winnow_skel), 1.0);
        assert_eq!(sorted_jaccard(&s1.winnow_lit, &s2.winnow_lit), 1.0);
        assert_eq!(sorted_jaccard(&s1.winnow_skel, &s3.winnow_skel), 1.0);
        assert!(sorted_jaccard(&s1.winnow_lit, &s3.winnow_lit) < 0.85);
    }

    #[test]
    fn python_hash_comments_are_stripped_while_floor_div_is_preserved() {
        let py_a = r#"diff --git a/solve.py b/solve.py
--- a/solve.py
+++ b/solve.py
@@ -1,3 +1,5 @@
+def fast_scan(items, step):
+    # accumulate floor-divided buckets
+    total = 0
+    for x in items:
+        total += x // step
+    return total
"#;
        let py_b = r#"diff --git a/solve.py b/solve.py
--- a/solve.py
+++ b/solve.py
@@ -1,3 +1,5 @@
+def quick_walk(arr, stride):
+    # different comment text
+    acc = 0
+    for v in arr:
+        acc += v // stride
+    return acc
"#;
        let sa = extract_diff_sketch(py_a, None);
        let sb = extract_diff_sketch(py_b, None);
        assert_eq!(sorted_jaccard(&sa.winnow_skel, &sb.winnow_skel), 1.0);
        assert!(sa.global_defs.contains(&"fast_scan".to_string()));
        assert!(sb.global_defs.contains(&"quick_walk".to_string()));
    }

    #[test]
    fn giant_patch_populates_superminhash64_and_approximates_jaccard() {
        let intrinsics = [
            "wrapping_mul",
            "wrapping_add",
            "wrapping_sub",
            "saturating_add",
            "saturating_sub",
            "rotate_left",
            "rotate_right",
            "trailing_zeros",
            "leading_zeros",
            "count_ones",
        ];
        let binops = ["^", "&", "|", "+", "-", "*", ">>", "<<"];
        let mut lines_a = vec![
            "diff --git a/src/big.rs b/src/big.rs".to_string(),
            "--- a/src/big.rs".to_string(),
            "+++ b/src/big.rs".to_string(),
            "@@ -1,10 +1,260 @@".to_string(),
        ];
        let mut lines_b = lines_a.clone();
        for idx in 0..220usize {
            let op1 = intrinsics[idx % intrinsics.len()];
            let op2 = intrinsics[(idx / intrinsics.len()) % intrinsics.len()];
            let bop1 = binops[idx % binops.len()];
            let bop2 = binops[(idx / 3) % binops.len()];
            let shared = match idx % 4 {
                0 => format!("+acc = acc.{op1}(buf[{idx}]) {bop1} (state.{op2}(3) {bop2} 7);"),
                1 => format!(
                    "+if buf[{idx}] > limit {{ acc = acc.{op1}(1) {bop1} buf[{idx}].{op2}(2); }}"
                ),
                2 => format!(
                    "+for k in 0..4 {{ acc = (acc {bop1} k as u64).{op1}(buf[{idx}] {bop2} 1); }}"
                ),
                _ => format!(
                    "+let tmp = buf[{idx}].{op1}(9) {bop1} acc.{op2}(5); out.push(tmp {bop2} acc);"
                ),
            };
            lines_a.push(shared.clone());
            if idx < 165 {
                lines_b.push(shared);
            } else {
                lines_b.push(format!(
                    "+while rem > 0 {{ rem = rem.saturating_sub(1); alt = alt.{op2}(extra[{idx}]) {bop2} (rem {bop1} 11); }}"
                ));
            }
        }
        let sa = extract_diff_sketch(&lines_a.join("\n"), None);
        let sb = extract_diff_sketch(&lines_b.join("\n"), None);

        assert!(
            sa.winnow_skel.len() > 128,
            "expected > 128 winnow fingerprints, got {}",
            sa.winnow_skel.len()
        );
        assert_eq!(sa.smh64.len(), 64);
        assert_eq!(sb.smh64.len(), 64);
        assert_eq!(superminhash_jaccard(&sa.smh64, &sa.smh64), 1.0);

        let exact = sorted_jaccard(&sa.winnow_skel, &sb.winnow_skel);
        let est = superminhash_jaccard(&sa.smh64, &sb.smh64);
        assert!(
            (exact - est).abs() < 0.25,
            "exact={exact:.3} est={est:.3} diverged too far"
        );
    }

    #[test]
    fn idf_map_activates_at_eight_sketches_and_downweights_boilerplate() {
        let mut sketches = Vec::new();
        for i in 0..8 {
            let patch = format!(
                "+++ b/src/f.rs\n@@ -1,2 +1,10 @@\n\
                 +let mut out = Vec::with_capacity(n);\n\
                 +for idx in 0..n {{ out.push(data[idx]); }}\n\
                 +let unique_val = data[0].wrapping_mul({}) ^ (data[1].rotate_left({}));\n",
                i * 101 + 7,
                (i % 7) + 1
            );
            sketches.push(extract_diff_sketch(&patch, None));
        }
        let refs_7: Vec<&DiffSketch> = sketches.iter().take(7).collect();
        assert!(build_idf_map(&refs_7).is_empty());

        let refs_8: Vec<&DiffSketch> = sketches.iter().collect();
        let idf = build_idf_map(&refs_8);
        assert!(!idf.is_empty());
        assert!(idf.values().all(|&w| (0.05..=1.0).contains(&w)));
    }

    #[test]
    fn derives_noise_floor_saturated_nogood_after_three_failed_sketches() {
        let mut records = Vec::new();
        for i in 0..3 {
            let mut rec = current_test_record(&format!("r{i}"), &format!("probe-{i}"));
            rec.route_family_id = Some("fam:bad-hash".to_string());
            rec.rejected = true;
            rec.evaluations[0].delta = Some(0.05);
            let patch = format!(
                "+++ b/src/h.rs\n@@ -10,4 +10,8 @@\n\
                 +let mut slot = key.wrapping_mul(0x9e3779b9) & mask;\n\
                 +while slots[slot] != 0 {{ slot = (slot + 1) & mask; }}\n\
                 +let tweak_{i} = slot + {i};\n"
            );
            rec.diff_sketch = Some(extract_diff_sketch(&patch, None));
            records.push(rec);
        }

        let nogoods = derive_failure_nogoods(&records, "task", "world");
        let saturated: Vec<&FailureGenealogy> = nogoods
            .iter()
            .filter(|ng| ng.kind == FailureConstraintKind::NoiseFloorSaturated)
            .collect();
        assert_eq!(saturated.len(), 1);
        assert!(!saturated[0].winnow_core.is_empty());

        // Adding a confirmed submitted winner in the same family prevents retirement.
        let mut winner = current_test_record("win", "probe-win");
        winner.route_family_id = Some("fam:bad-hash".to_string());
        winner.submitted = true;
        winner.evaluations[0].delta = Some(8.5);
        records.push(winner);

        let after_win = derive_failure_nogoods(&records, "task", "world");
        assert!(after_win
            .iter()
            .all(|ng| ng.kind != FailureConstraintKind::NoiseFloorSaturated));
    }

    #[test]
    fn diff_lines_count_ignores_headers_and_context() {
        let patch = "\
diff --git a/src/a.rs b/src/a.rs
--- a/src/a.rs
+++ b/src/a.rs
@@ -1,3 +1,4 @@
 unchanged
-removed_one
+added_one
+added_two
";
        assert_eq!(diff_lines_count(patch), 3);
    }

    #[test]
    fn renaming_locals_to_common_method_names_preserves_type2_invariance() {
        let p1 = "+++ b/src/agg.rs\n@@ -1,4 +1,6 @@\n\
            +let mut acc = 0u64;\n\
            +for step in 0..tbl.len() {\n\
            +    acc = acc.wrapping_add(tbl[step]);\n\
            +}\n";
        let p2 = "+++ b/src/agg.rs\n@@ -1,4 +1,6 @@\n\
            +let mut sum = 0u64;\n\
            +for pass in 0..map.len() {\n\
            +    sum = sum.wrapping_add(map[pass]);\n\
            +}\n";
        let s1 = extract_diff_sketch(p1, None);
        let s2 = extract_diff_sketch(p2, None);
        assert_eq!(sorted_jaccard(&s1.winnow_skel, &s2.winnow_skel), 1.0);
        assert_eq!(sorted_jaccard(&s1.winnow_lit, &s2.winnow_lit), 1.0);
    }
}
