use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::model::{
    is_generic_placeholder_name, stable_id, EvaluationRecord, LedgerRecord, MechanismProvenance,
    MechanismRecord, CURRENT_SCHEMA_VERSION,
};

/// Convert one legacy flat attempt row into a canonical v2 record.
///
/// Missing legacy fields stay missing (`delta: None`, `parent_id: None`).
/// The importer never turns `unknown` into zero and never invents lineage.
pub fn convert_legacy_line(value: &Value, row_index: u32, line_no: usize) -> Result<LedgerRecord> {
    let object = value
        .as_object()
        .with_context(|| format!("legacy line {line_no} is not an object"))?;
    let field = required_string(object.get("field"), "field", line_no)?;
    let probe = required_string(object.get("probe"), "probe", line_no)?;
    let round = object
        .get("round")
        .and_then(Value::as_u64)
        .with_context(|| format!("legacy line {line_no} has no integer `round`"))?
        as u32;
    let source = object
        .get("source")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    let rejected = object
        .get("rejected")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let submitted = object
        .get("submitted")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let fail_class = object
        .get("fail_class")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();

    let mut notes = vec!["migrated_from_legacy_flat_ledger".to_string()];
    if is_generic_placeholder_name(probe) {
        notes.push("generic_placeholder_probe_name".to_string());
    }
    let mut delta = None;
    match object.get("gain_pct") {
        Some(Value::Number(number)) => {
            let number = number
                .as_f64()
                .with_context(|| format!("legacy line {line_no} has non-f64 gain"))?;
            if !number.is_finite() {
                bail!("legacy line {line_no} has non-finite gain");
            }
            delta = Some(number);
        }
        Some(Value::String(text)) if text == "unknown" => {
            notes.push("gain_pct_unknown_in_source".to_string());
        }
        Some(Value::Null) | None => {
            notes.push("gain_pct_missing_in_source".to_string());
        }
        Some(other) => {
            notes.push(format!("gain_pct_unparsed:{other}"));
        }
    }

    let parent_id = match object.get("parent") {
        Some(Value::String(parent)) if parent == "unknown" => {
            notes.push("parent_unknown_in_source".to_string());
            None
        }
        Some(Value::String(parent)) if !parent.trim().is_empty() => {
            notes.push(format!("unresolved_parent_reference:{parent}"));
            None
        }
        _ => {
            notes.push("parent_missing_in_source".to_string());
            None
        }
    };

    let ordinal = row_index;
    let candidate_id = stable_id(
        "legacy",
        &[
            field,
            &round.to_string(),
            &ordinal.to_string(),
            probe,
            source.as_deref().unwrap_or(""),
        ],
    );
    let mechanism = MechanismRecord {
        signature: Some(probe.to_string()),
        description: Some(probe.to_string()),
        intervention_point: None,
        causal_chain: None,
        core_operator: None,
        assumptions: Vec::new(),
        target_bottleneck: None,
        tags: Vec::new(),
        provenance: MechanismProvenance::LegacyName,
    };
    let evaluation = EvaluationRecord {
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
    };

    Ok(LedgerRecord {
        schema_version: CURRENT_SCHEMA_VERSION,
        candidate_id,
        task_id: field.to_string(),
        world_id: format!("legacy-unversioned:{field}"),
        round,
        day_index: None,
        ordinal,
        name: probe.to_string(),
        parent_id,
        route_family_id: Some(format!("legacy:{field}:{}", slug_name(probe))),
        origin: Default::default(),
        mechanism,
        evaluations: vec![evaluation],
        submitted,
        rejected,
        fail_class,
        source,
        artifact_hash: None,
        seq: None,
        prev_hash: None,
        record_hash: None,
        actor: None,
        recorded_at: None,
        migration_notes: notes,
    })
}

/// Read a required non-empty string field from a legacy row.
fn required_string<'a>(value: Option<&'a Value>, field: &str, line_no: usize) -> Result<&'a str> {
    value
        .and_then(Value::as_str)
        .filter(|text| !text.trim().is_empty())
        .with_context(|| format!("legacy line {line_no} has no string `{field}`"))
}

/// Normalize a legacy probe name into a conservative inferred family suffix.
fn slug_name(name: &str) -> String {
    let mut out = String::new();
    for character in name.chars().flat_map(char::to_lowercase) {
        if character.is_alphanumeric() {
            out.push(character);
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
    use crate::model::{MechanismProvenance, CURRENT_SCHEMA_VERSION};
    use serde_json::json;

    #[test]
    fn unknown_gain_becomes_none_not_zero() {
        let record = convert_legacy_line(
            &json!({
                "field": "task",
                "round": 7,
                "probe": "candidate",
                "parent": "unknown",
                "gain_pct": "unknown",
                "rejected": false,
                "submitted": false,
                "fail_class": "weak_underexplored",
                "source": "report.md"
            }),
            3,
            9,
        )
        .unwrap();
        assert_eq!(record.schema_version, CURRENT_SCHEMA_VERSION);
        assert_eq!(record.parent_id, None);
        assert_eq!(record.evaluations[0].delta, None);
        assert_eq!(record.evaluations[0].cost_units, 1.0);
        assert_eq!(record.mechanism.provenance, MechanismProvenance::LegacyName);
        assert!(record
            .migration_notes
            .contains(&"gain_pct_unknown_in_source".to_string()));
    }

    #[test]
    fn numeric_gain_is_preserved() {
        let record = convert_legacy_line(
            &json!({
                "field": "task",
                "round": 8,
                "probe": "candidate",
                "gain_pct": 4.25
            }),
            0,
            1,
        )
        .unwrap();
        assert_eq!(record.evaluations[0].delta, Some(4.25));
    }
}
