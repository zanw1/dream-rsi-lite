use std::fs;

use assert_cmd::Command;
use serde_json::Value;
use tempfile::tempdir;

#[test]
fn legacy_import_and_replay_detect_partial_submission_miss() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("legacy.jsonl");
    let canonical = directory.path().join("ledger.jsonl");
    fs::write(
        &input,
        [
            r#"{"field":"task","round":1,"probe":"first","parent":"unknown","gain_pct":1.0,"rejected":false,"submitted":false,"fail_class":"weak_underexplored","source":"r1"}"#,
            r#"{"field":"task","round":1,"probe":"second","parent":"unknown","gain_pct":"unknown","rejected":false,"submitted":false,"fail_class":"weak_underexplored","source":"r1"}"#,
            r#"{"field":"task","round":1,"probe":"third","parent":"unknown","gain_pct":12.0,"rejected":false,"submitted":true,"fail_class":"adopted_candidate","source":"r1"}"#,
        ]
        .join("\n"),
    )
    .unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "import",
            input.to_str().unwrap(),
            "--output",
            canonical.to_str().unwrap(),
        ])
        .assert()
        .success();

    let canonical_text = fs::read_to_string(&canonical).unwrap();
    let rows: Vec<Value> = canonical_text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[1]["evaluations"][0]["delta"], Value::Null);
    assert_eq!(rows[1]["parent_id"], Value::Null);

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["replay", canonical.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("submitted misses: third@r1[task]"));
    assert!(stdout.contains("high-gain misses: third@r1[task]"));
}

#[test]
fn audit_reports_missing_values_and_round_gaps_as_warnings() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("legacy.jsonl");
    fs::write(
        &input,
        [
            r#"{"field":"task","round":1,"probe":"a","gain_pct":"unknown","rejected":false,"submitted":false,"fail_class":"unknown","source":"r1"}"#,
            r#"{"field":"task","round":4,"probe":"b","gain_pct":2.0,"rejected":false,"submitted":false,"fail_class":"unknown","source":"r4"}"#,
        ]
        .join("\n"),
    )
    .unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["audit", input.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["missing_rounds"], 2);
    assert_eq!(report["missing_delta_candidates"], 1);
    assert!(report["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .any(|warning| warning.as_str().unwrap().contains("remain unknown")));
}

#[test]
fn calibrate_writes_a_reusable_noise_model() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("ledger.jsonl");
    let noise = directory.path().join("noise.json");
    let row = serde_json::json!({
        "schema_version": 2,
        "candidate_id": "champ",
        "task_id": "task",
        "world_id": "world",
        "round": 1,
        "ordinal": 0,
        "name": "champ",
        "mechanism": {"signature": "champ", "provenance": "explicit"},
        "evaluations": [
            {"id":"e0","delta":-1.0,"cost_units":1.0},
            {"id":"e1","delta":0.0,"cost_units":1.0},
            {"id":"e2","delta":1.0,"cost_units":1.0}
        ]
    });
    fs::write(
        &input,
        format!("{}\n", serde_json::to_string(&row).unwrap()),
    )
    .unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "calibrate",
            input.to_str().unwrap(),
            "--candidate-id",
            "champ",
            "--output",
            noise.to_str().unwrap(),
        ])
        .assert()
        .success();

    let model: Value = serde_json::from_str(&fs::read_to_string(noise).unwrap()).unwrap();
    assert_eq!(model["n"], 3);
    assert!(model["stdev"].as_f64().unwrap() > 0.0);
}

#[test]
fn brief_produces_a_bounded_agent_packet() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("legacy.jsonl");
    fs::write(
        &input,
        [
            r#"{"field":"task","round":1,"probe":"route-a","gain_pct":5.0,"rejected":false,"submitted":false,"fail_class":"adopted_candidate","source":"r1"}"#,
            r#"{"field":"task","round":2,"probe":"route-b","gain_pct":1.0,"rejected":true,"submitted":false,"fail_class":"weak_underexplored","source":"r2"}"#,
        ]
        .join("\n"),
    )
    .unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["brief", input.to_str().unwrap(), "--max-families", "2"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("Exploration state packet"));
    assert!(stdout.contains("route-a"));
    assert!(stdout.contains("retired families hidden"));
}

#[test]
fn show_returns_one_candidate_with_its_lineage_and_evidence() {
    let directory = tempdir().unwrap();
    let input = directory.path().join("ledger.jsonl");
    fs::write(
        &input,
        fs::read_to_string("examples/sample_ledger.jsonl").unwrap(),
    )
    .unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["show", input.to_str().unwrap(), "--candidate-id", "demo-c"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("prefetch-v2"));
    assert!(stdout.contains("prefetch-v1 (demo-b)"));
    assert!(stdout.contains("delta=8.0000"));
}

#[test]
fn admission_gate_rejects_exact_signature_and_reviews_fuzzy_match() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    fs::write(
        &ledger,
        fs::read_to_string("examples/sample_ledger.jsonl").unwrap(),
    )
    .unwrap();

    let exact = directory.path().join("exact.json");
    fs::write(
        &exact,
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id": "demo-task",
            "world_id": "demo-world",
            "round": 2,
            "name": "cache-copy",
            "origin": "new",
            "mechanism": {
                "signature": "baseline-cache-layout",
                "provenance": "explicit"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["admit", ledger.to_str().unwrap(), exact.to_str().unwrap()])
        .assert()
        .code(2)
        .stdout(predicates::str::contains("Reject"));

    let fuzzy = directory.path().join("fuzzy.json");
    fs::write(
        &fuzzy,
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id": "demo-task",
            "world_id": "demo-world",
            "round": 2,
            "name": "prefetch next line v2",
            "origin": "new",
            "mechanism": {
                "signature": "prefetch next line v2",
                "description": "prefetch next line",
                "provenance": "explicit"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            ledger.to_str().unwrap(),
            fuzzy.to_str().unwrap(),
            "--near-threshold",
            "0.4",
        ])
        .assert()
        .code(3)
        .stdout(predicates::str::contains("Review"));
}

#[test]
fn append_extends_a_valid_hash_chain() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    fs::write(&ledger, "").unwrap();
    let record = directory.path().join("record.json");
    let row = serde_json::json!({
        "schema_version": 2,
        "candidate_id": "append-1",
        "task_id": "task",
        "world_id": "world",
        "round": 1,
        "name": "candidate",
        "mechanism": {"signature": "candidate", "provenance": "explicit"},
        "evaluations": [{"id":"append-1:e0","delta":1.0,"cost_units":1.0}],
        "submitted": false,
        "rejected": false,
        "fail_class": "unknown"
    });
    fs::write(&record, serde_json::to_string(&row).unwrap()).unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "append",
            ledger.to_str().unwrap(),
            record.to_str().unwrap(),
            "--actor",
            "pi",
            "--recorded-at",
            "2026-12-23T00:00:00Z",
        ])
        .assert()
        .success();
    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", ledger.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("chain=Valid"));
    let saved: Value = serde_json::from_str(fs::read_to_string(&ledger).unwrap().trim()).unwrap();
    assert_eq!(saved["seq"], 1);
    assert_eq!(saved["actor"], "pi");
    assert!(saved["record_hash"].as_str().unwrap().len() == 64);
}

#[test]
fn replay_uses_weighted_real_usage_cost() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    let costs = directory.path().join("costs.json");
    let row = serde_json::json!({
        "schema_version": 2,
        "candidate_id": "costed",
        "task_id": "task",
        "world_id": "world",
        "round": 1,
        "name": "costed",
        "mechanism": {"signature": "costed", "provenance": "explicit"},
        "evaluations": [{
            "id": "costed:e0",
            "delta": 10.0,
            "cost_units": 9.0,
            "input_tokens": 100,
            "cache_read_input_tokens": 20,
            "output_tokens": 50,
            "eval_calls_billed": 2,
            "wall_seconds": 10.0,
            "gpu_seconds": 1.0
        }],
        "submitted": true
    });
    fs::write(
        &ledger,
        format!("{}\n", serde_json::to_string(&row).unwrap()),
    )
    .unwrap();
    fs::write(
        &costs,
        serde_json::to_string_pretty(&serde_json::json!({
            "input_token_weight": 0.01,
            "cache_read_input_weight": 0.001,
            "output_token_weight": 0.02,
            "eval_call_weight": 0.1,
            "wall_second_weight": 0.01,
            "gpu_second_weight": 0.05,
            "fallback_cost_unit_weight": 1.0,
            "unit_scale": 1.0,
            "price_table_id": "unit-test-prices",
            "as_of": "2026-12-23",
            "require_complete_usage": true
        }))
        .unwrap(),
    )
    .unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "replay",
            ledger.to_str().unwrap(),
            "--cost-config",
            costs.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    let fixed = report["policies"]
        .as_array()
        .unwrap()
        .iter()
        .find(|policy| policy["policy"] == "fixed")
        .unwrap();
    assert!((fixed["cost_units"].as_f64().unwrap() - 2.17).abs() < 1e-9);
}

#[test]
fn brief_enforces_a_hard_byte_limit() {
    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "brief",
            "examples/sample_ledger.jsonl",
            "--max-bytes",
            "220",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(output.stdout.len() <= 220);
    assert!(String::from_utf8_lossy(&output.stdout).contains("[truncated by max_bytes]"));
}
