use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::model::{
    is_generic_placeholder_name, stable_id, EvaluationRecord, LedgerRecord, MechanismProvenance,
    MechanismRecord, Origin, CURRENT_SCHEMA_VERSION,
};

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BackfillReport {
    pub task_id: String,
    pub world_id: String,
    pub scanned_reports: usize,
    pub skipped_existing_rounds: usize,
    pub extracted_records: usize,
    pub records: Vec<LedgerRecord>,
    pub warnings: Vec<String>,
}

/// Scan `round*/REPORT.md` files under `report_dir` and emit draft canonical
/// v2 records for rounds not yet present in `existing`.
pub fn extract_backfill_drafts(
    report_dir: &Path,
    task_id: &str,
    world_id: &str,
    existing: &[LedgerRecord],
    from_round: Option<u32>,
) -> Result<BackfillReport> {
    let existing_rounds: BTreeSet<u32> = existing
        .iter()
        .filter(|record| record.task_id == task_id)
        .map(|record| record.round)
        .collect();

    let mut reports = Vec::new();
    collect_report_files(report_dir, &mut reports)?;
    reports.sort_by_key(|(round, path)| (*round, path.clone()));

    let mut scanned_reports = 0usize;
    let mut skipped_existing_rounds = 0usize;
    let mut records = Vec::new();
    let mut warnings = Vec::new();

    for (round, path) in reports {
        if from_round.is_some_and(|start| round < start) {
            continue;
        }
        scanned_reports += 1;
        if existing_rounds.contains(&round) {
            skipped_existing_rounds += 1;
            continue;
        }
        let text =
            fs::read_to_string(&path).with_context(|| format!("read report {}", path.display()))?;
        let mut ordinal = 0u32;
        let submitted_names = extract_submitted_names(&text);
        for line in text.lines() {
            let trimmed = line.trim();
            let Some(name) = extract_probe_name(trimmed) else {
                continue;
            };
            let delta = extract_delta(trimmed);
            let rejected = contains_any(
                trimmed,
                &[
                    "否决",
                    "封口",
                    "淘汰",
                    "回退",
                    "噪声",
                    "更慢",
                    "灾难",
                    "NO-GO",
                    "不采纳",
                    "放弃",
                ],
            );
            let submitted = submitted_names.contains(&name);
            let fail_class = classify_line(trimmed, delta);
            let source = path.to_string_lossy().to_string();
            let candidate_id = stable_id(
                "bf",
                &[
                    task_id,
                    world_id,
                    &round.to_string(),
                    &ordinal.to_string(),
                    &name,
                ],
            );
            let mut notes =
                vec!["backfilled_draft_from_report_md_review_before_append".to_string()];
            if delta.is_none() {
                notes.push("delta_missing_in_report_md".to_string());
            }
            if is_generic_placeholder_name(&name) {
                notes.push("generic_placeholder_probe_name".to_string());
            }
            let record = LedgerRecord {
                schema_version: CURRENT_SCHEMA_VERSION,
                candidate_id: candidate_id.clone(),
                task_id: task_id.to_string(),
                world_id: world_id.to_string(),
                round,
                day_index: None,
                ordinal,
                name: name.clone(),
                parent_id: None,
                route_family_id: Some(format!("backfill:{task_id}:{}", slug(&name))),
                origin: Origin::Unknown,
                mechanism: MechanismRecord {
                    signature: Some(name.clone()),
                    description: Some(trimmed.chars().take(160).collect()),
                    provenance: MechanismProvenance::LegacyName,
                    ..MechanismRecord::default()
                },
                evaluations: vec![EvaluationRecord {
                    id: format!("{candidate_id}:eval-0"),
                    metric_name: "gain_pct".to_string(),
                    seed: None,
                    round: Some(round),
                    day_index: None,
                    value: None,
                    baseline_value: None,
                    delta,
                    cost_units: 1.0,
                    input_tokens: None,
                    cache_read_input_tokens: None,
                    output_tokens: None,
                    reasoning_output_tokens: None,
                    eval_calls_attempted: None,
                    eval_calls_billed: None,
                    failed_calls: None,
                    wall_seconds: None,
                    gpu_seconds: None,
                }],
                submitted,
                rejected,
                fail_class,
                source: Some(source),
                artifact_hash: None,
                seq: None,
                prev_hash: None,
                record_hash: None,
                actor: Some("backfill".to_string()),
                recorded_at: None,
                migration_notes: notes,
            };
            record.validate()?;
            records.push(record);
            ordinal += 1;
        }
    }

    if records.is_empty() {
        warnings.push("no unrecorded probe bullets extracted from REPORT.md files".to_string());
    } else {
        warnings.push(
            "draft records use legacy_name provenance; review mechanism signatures and delta signs before running append"
                .to_string(),
        );
    }

    Ok(BackfillReport {
        task_id: task_id.to_string(),
        world_id: world_id.to_string(),
        scanned_reports,
        skipped_existing_rounds,
        extracted_records: records.len(),
        records,
        warnings,
    })
}

fn collect_report_files(dir: &Path, out: &mut Vec<(u32, PathBuf)>) -> Result<()> {
    if !dir.exists() {
        anyhow::bail!("report directory does not exist: {}", dir.display());
    }
    for entry in fs::read_dir(dir).with_context(|| format!("read dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_report_files(&path, out)?;
        } else if path.file_name().is_some_and(|name| name == "REPORT.md") {
            if let Some(round) = path
                .parent()
                .and_then(|parent| parent.file_name())
                .and_then(|name| name.to_str())
                .and_then(parse_round_dir)
            {
                out.push((round, path));
            }
        }
    }
    Ok(())
}

fn parse_round_dir(name: &str) -> Option<u32> {
    let lower = name.to_lowercase();
    let rest = lower.strip_prefix("round")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        None
    } else {
        digits.parse::<u32>().ok()
    }
}

fn extract_probe_name(trimmed: &str) -> Option<String> {
    if !trimmed.starts_with("- ") {
        return None;
    }
    let body = trimmed[2..].trim();
    if let Some(after_bold) = body.strip_prefix("**") {
        let end = after_bold.find("**")?;
        let name = after_bold[..end].trim();
        return (!name.is_empty()).then(|| name.to_string());
    }
    // Plain bullet format: `- probeName（...）` or `- probeName (...)`
    let end = body.find(['（', '(', ' ', ':']).unwrap_or(body.len());
    let candidate = body[..end].trim();
    let valid = candidate.chars().count() >= 3
        && candidate.chars().next().is_some_and(char::is_alphabetic)
        && candidate
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-');
    valid.then(|| candidate.to_string())
}

fn extract_submitted_names(text: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    for line in text.lines() {
        if contains_any(
            line,
            &["已提交", "已推库提交", "stage submitted", "提交 **"],
        ) {
            let mut rest = line;
            while let Some(start) = rest.find("**") {
                rest = &rest[start + 2..];
                if let Some(end) = rest.find("**") {
                    let name = rest[..end].trim();
                    if !name.is_empty() {
                        set.insert(name.to_string());
                    }
                    rest = &rest[end + 2..];
                } else {
                    break;
                }
            }
        }
    }
    set
}

fn extract_delta(line: &str) -> Option<f64> {
    // Prefer ratio tokens like 0.9420 -> +5.80% gain.
    let mut ratios = Vec::new();
    for raw in line.split(|c: char| !c.is_ascii_digit() && c != '.') {
        if (raw.starts_with("0.") || raw.starts_with("1.")) && raw.len() >= 5 && raw.len() <= 7 {
            if let Ok(val) = raw.parse::<f64>() {
                if val > 0.5 && val < 1.5 && val.is_finite() {
                    ratios.push(val);
                }
            }
        }
    }
    if !ratios.is_empty() {
        ratios.sort_by(f64::total_cmp);
        let med = ratios[ratios.len() / 2];
        return Some(((1.0 - med) * 100.0 * 100.0).round() / 100.0);
    }

    // Fallback: explicit negative time percentage `-3.5%` -> `+3.5` gain.
    let chars: Vec<char> = line.chars().collect();
    for (idx, ch) in chars.iter().enumerate() {
        if *ch == '%' && idx > 0 {
            let mut start = idx;
            while start > 0
                && (chars[start - 1].is_ascii_digit()
                    || chars[start - 1] == '.'
                    || chars[start - 1] == '-'
                    || chars[start - 1] == '+')
            {
                start -= 1;
            }
            let num_str: String = chars[start..idx].iter().collect();
            if num_str.starts_with('-') {
                if let Ok(pct) = num_str.parse::<f64>() {
                    if pct.is_finite() {
                        return Some((-pct * 100.0).round() / 100.0);
                    }
                }
            }
        }
    }
    None
}

fn classify_line(line: &str, delta: Option<f64>) -> String {
    if contains_any(line, &["灾难", "错答", "不正确", "假捷径", "P0"]) {
        "hard_unrecoverable".to_string()
    } else if contains_any(line, &["bug", "修复", "守卫"]) {
        "fixable".to_string()
    } else if delta.is_some_and(|value| value >= 3.0) {
        "adopted_candidate".to_string()
    } else {
        "weak_underexplored".to_string()
    }
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn slug(name: &str) -> String {
    let mut out = String::new();
    for ch in name.chars().flat_map(char::to_lowercase) {
        if ch.is_alphanumeric() {
            out.push(ch);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "unnamed".to_string()
    } else {
        trimmed.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::current_test_record;
    use tempfile::tempdir;

    #[test]
    fn extracts_unrecorded_rounds_and_preserves_missing_delta_as_null() {
        let dir = tempdir().unwrap();
        let r116 = dir.path().join("round116");
        let r117 = dir.path().join("round117");
        fs::create_dir_all(&r116).unwrap();
        fs::create_dir_all(&r117).unwrap();
        fs::write(r116.join("REPORT.md"), "- **oldProbe** 0.9900 淘汰\n").unwrap();
        fs::write(
            r117.join("REPORT.md"),
            "- **fastHash** 0.9450 已提交\n- **mysteryProbe** 无数值记录 否决\n",
        )
        .unwrap();

        let mut existing = current_test_record("old", "oldProbe");
        existing.task_id = "jsonl-groupby".to_string();
        existing.round = 116;

        let report =
            extract_backfill_drafts(dir.path(), "jsonl-groupby", "w1", &[existing], None).unwrap();
        assert_eq!(report.scanned_reports, 2);
        assert_eq!(report.skipped_existing_rounds, 1);
        assert_eq!(report.extracted_records, 2);
        assert_eq!(report.records[0].name, "fastHash");
        assert!((report.records[0].evaluations[0].delta.unwrap() - 5.5).abs() < 0.01);
        assert!(report.records[0].submitted);
        assert_eq!(report.records[1].name, "mysteryProbe");
        assert_eq!(report.records[1].evaluations[0].delta, None);
        assert!(report.records[1].rejected);
    }
}
