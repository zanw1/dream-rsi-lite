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
    assert!(stdout.contains("Retired / Saturated Mechanism Index"));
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

#[test]
fn triage_distinguishes_promote_confirm_park_reject_and_repair() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    let noise = directory.path().join("noise.json");
    let noise_model = serde_json::json!({
        "n": 30,
        "mean": 0.0,
        "stdev": 1.0,
        "robust_sigma": 1.0,
        "ci95_halfwidth": 0.37,
        "noise_band": 2.05,
        "source_task_id": "task",
        "source_world_id": "world",
        "source_candidate_id": "champ"
    });
    fs::write(&noise, serde_json::to_string(&noise_model).unwrap()).unwrap();

    let rows = vec![
        serde_json::json!({
            "schema_version": 2, "candidate_id": "win", "task_id": "task", "world_id": "world",
            "round": 1, "name": "win", "route_family_id": "f-win",
            "mechanism": {"signature": "win", "provenance": "explicit"},
            "evaluations": [
                {"id":"w0","delta":8.0,"cost_units":1.0},
                {"id":"w1","delta":8.2,"cost_units":1.0},
                {"id":"w2","delta":7.9,"cost_units":1.0}
            ]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "mid1", "task_id": "task", "world_id": "world",
            "round": 1, "name": "mid1", "route_family_id": "f-mid1",
            "mechanism": {"signature": "mid1", "provenance": "explicit"},
            "evaluations": [{"id":"m0","delta":3.2,"cost_units":1.0}]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "mid3", "task_id": "task", "world_id": "world",
            "round": 1, "name": "mid3", "route_family_id": "f-mid3",
            "mechanism": {"signature": "mid3", "provenance": "explicit"},
            "evaluations": [
                {"id":"p0","delta":3.0,"cost_units":1.0},
                {"id":"p1","delta":3.1,"cost_units":1.0},
                {"id":"p2","delta":2.9,"cost_units":1.0}
            ]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "bad", "task_id": "task", "world_id": "world",
            "round": 1, "name": "bad", "route_family_id": "f-bad",
            "mechanism": {"signature": "bad", "provenance": "explicit"},
            "evaluations": [
                {"id":"b0","delta":-2.0,"cost_units":1.0},
                {"id":"b1","delta":-1.8,"cost_units":1.0}
            ]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "rep", "task_id": "task", "world_id": "world",
            "round": 2, "parent_id": "win", "origin": "repair", "name": "rep",
            "route_family_id": "f-win", "fail_class": "fixable",
            "mechanism": {"signature": "win-fix", "provenance": "explicit"},
            "evaluations": [{"id":"r0","delta":-0.5,"cost_units":1.0}]
        }),
    ];
    let content = rows
        .into_iter()
        .map(|row| serde_json::to_string(&row).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&ledger, content).unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "triage",
            ledger.to_str().unwrap(),
            "--noise-model",
            noise.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["summary"]["promote"], 1);
    assert_eq!(report["summary"]["confirm"], 1);
    assert_eq!(report["summary"]["park"], 1);
    assert_eq!(report["summary"]["reject"], 1);
    assert_eq!(report["summary"]["repair"], 1);
}

#[test]
fn dream_runs_chronological_holdout_and_emits_next_round_plan() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    let rows = vec![
        serde_json::json!({
            "schema_version": 2, "candidate_id": "d1-a", "task_id": "opt", "world_id": "w1",
            "day_index": 1, "round": 1, "ordinal": 0, "name": "a", "submitted": true,
            "mechanism": {"signature": "sig-a", "provenance": "explicit"},
            "evaluations": [{"id":"d1-a:0","delta":5.0,"cost_units":1.0}]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "d1-b", "task_id": "opt", "world_id": "w1",
            "day_index": 1, "round": 2, "ordinal": 0, "name": "b",
            "mechanism": {"signature": "sig-b", "provenance": "explicit"},
            "evaluations": [{"id":"d1-b:0","delta":0.1,"cost_units":1.0}]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "d2-a", "task_id": "opt", "world_id": "w2",
            "day_index": 2, "round": 1, "ordinal": 0, "name": "c", "submitted": true,
            "mechanism": {"signature": "sig-c", "provenance": "explicit"},
            "evaluations": [{"id":"d2-a:0","delta":6.0,"cost_units":1.0}]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "d2-b", "task_id": "opt", "world_id": "w2",
            "day_index": 2, "round": 2, "ordinal": 0, "name": "d",
            "mechanism": {"signature": "sig-d", "provenance": "explicit"},
            "evaluations": [{"id":"d2-b:0","delta":0.2,"cost_units":1.0}]
        }),
    ];
    fs::write(
        &ledger,
        rows.into_iter()
            .map(|r| serde_json::to_string(&r).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();

    let output = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "dream",
            ledger.to_str().unwrap(),
            "--train-fraction",
            "0.5",
            "--permutations",
            "10",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["validation_mode"], "chronological_holdout");
    assert_eq!(report["train_worlds"], 1);
    assert_eq!(report["test_worlds"], 1);
    assert_eq!(report["next_round_plans"].as_array().unwrap().len(), 1);
}

#[test]
fn admit_flags_chinese_near_duplicate_for_review() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    let row = serde_json::json!({
        "schema_version": 2, "candidate_id": "zh-old", "task_id": "task", "world_id": "world",
        "round": 1, "name": "哈希表增量去重", "route_family_id": "fam-zh",
        "mechanism": {
            "signature": "hash-dedup-v1",
            "description": "用哈希表做增量去重",
            "core_operator": "哈希表增量去重",
            "provenance": "explicit"
        },
        "evaluations": [{"id":"zh-old:0","delta":1.0,"cost_units":1.0}]
    });
    fs::write(
        &ledger,
        format!("{}\n", serde_json::to_string(&row).unwrap()),
    )
    .unwrap();

    let candidate = directory.path().join("cand.json");
    fs::write(
        &candidate,
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id": "task",
            "world_id": "world",
            "round": 2,
            "name": "哈希表增量去重优化",
            "origin": "new",
            "mechanism": {
                "signature": "hash-dedup-v2",
                "description": "哈希表增量去重优化",
                "core_operator": "哈希表增量去重",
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
            candidate.to_str().unwrap(),
            "--near-threshold",
            "0.4",
        ])
        .assert()
        .code(3)
        .stdout(predicates::str::contains("Review"));
}

#[test]
fn multi_world_example_passes_full_pipeline() {
    let directory = tempdir().unwrap();
    let noise = directory.path().join("noise.json");
    let ledger = "examples/multi_world_noisy_ledger.jsonl";
    let costs = "examples/sample_cost_config.json";

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", ledger])
        .assert()
        .success()
        .stdout(predicates::str::contains("chain=Valid"));

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["audit", ledger])
        .assert()
        .success();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "calibrate",
            ledger,
            "--candidate-id",
            "kv-d1-champ",
            "--output",
            noise.to_str().unwrap(),
        ])
        .assert()
        .success();

    for cmd in [
        vec!["triage", ledger, "--noise-model", noise.to_str().unwrap()],
        vec![
            "replay",
            ledger,
            "--noise-model",
            noise.to_str().unwrap(),
            "--cost-config",
            costs,
        ],
        vec![
            "dream",
            ledger,
            "--noise-model",
            noise.to_str().unwrap(),
            "--cost-config",
            costs,
            "--permutations",
            "15",
        ],
        vec![
            "backtest",
            ledger,
            "--noise-model",
            noise.to_str().unwrap(),
            "--cost-config",
            costs,
            "--permutations",
            "15",
        ],
        vec!["drift", ledger, "--noise-model", noise.to_str().unwrap()],
        vec!["brief", ledger, "--noise-model", noise.to_str().unwrap()],
    ] {
        Command::cargo_bin("dream-rsi")
            .unwrap()
            .args(&cmd)
            .assert()
            .success();
    }
}

#[test]
fn admit_reviews_legacy_exact_match_and_seenba_rename_and_rejects_under_strict_near() {
    let directory = tempdir().unwrap();
    let legacy = directory.path().join("legacy.jsonl");
    let ledger = directory.path().join("ledger.jsonl");
    fs::write(
        &legacy,
        [
            r#"{"field":"grid-path","round":77,"probe":"holdout77","gain_pct":6.05,"rejected":false,"submitted":false,"fail_class":"adopted_candidate","source":"r77"}"#,
            r#"{"field":"grid-path","round":108,"probe":"seenBA","gain_pct":-1.7,"rejected":true,"submitted":false,"fail_class":"weak_underexplored","source":"r108"}"#,
        ]
        .join("\n"),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "import",
            legacy.to_str().unwrap(),
            "--output",
            ledger.to_str().unwrap(),
        ])
        .assert()
        .success();

    let exact_cand = directory.path().join("exact_legacy.json");
    fs::write(
        &exact_cand,
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id": "grid-path",
            "world_id": "legacy-unversioned:grid-path",
            "round": 121,
            "name": "holdout77",
            "origin": "new",
            "mechanism": {"signature": "holdout77", "provenance": "explicit"}
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            ledger.to_str().unwrap(),
            exact_cand.to_str().unwrap(),
        ])
        .assert()
        .code(3)
        .stdout(predicates::str::contains("Review"))
        .stdout(predicates::str::contains(
            "legacy_signature_match_review_required",
        ));
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            ledger.to_str().unwrap(),
            exact_cand.to_str().unwrap(),
            "--strict-near",
        ])
        .assert()
        .code(2)
        .stdout(predicates::str::contains("Reject"));

    let rename_cand = directory.path().join("seenba_rename.json");
    fs::write(
        &rename_cand,
        serde_json::to_string_pretty(&serde_json::json!({
            "task_id": "grid-path",
            "world_id": "legacy-unversioned:grid-path",
            "round": 121,
            "name": "seenBACache",
            "origin": "new",
            "mechanism": {"signature": "seenBACache", "description": "cache seen BA", "provenance": "explicit"}
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            ledger.to_str().unwrap(),
            rename_cand.to_str().unwrap(),
        ])
        .assert()
        .code(3)
        .stdout(predicates::str::contains("identifier_rename"))
        .stdout(predicates::str::contains("[rejected]"));
}

#[test]
fn append_accepts_null_fail_class_and_reports_field_path_on_type_error() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    fs::write(&ledger, "").unwrap();
    let ok_rec = directory.path().join("ok.json");
    fs::write(
        &ok_rec,
        serde_json::json!({
            "schema_version": 2,
            "candidate_id": "null-fc-1",
            "task_id": "task",
            "world_id": "world",
            "round": 1,
            "name": "cand-null",
            "fail_class": null,
            "evaluations": [{"id": "null-fc-1:e0", "delta": 1.2}]
        })
        .to_string(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["append", ledger.to_str().unwrap(), ok_rec.to_str().unwrap()])
        .assert()
        .success();

    let bad_rec = directory.path().join("bad.json");
    fs::write(
        &bad_rec,
        serde_json::json!({
            "schema_version": 2,
            "candidate_id": "bad-fc-2",
            "task_id": "task",
            "world_id": "world",
            "round": 2,
            "name": "cand-bad",
            "fail_class": 123,
            "evaluations": [{"id": "bad-fc-2:e0", "delta": "bad"}]
        })
        .to_string(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "append",
            ledger.to_str().unwrap(),
            bad_rec.to_str().unwrap(),
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("field 'fail_class'"))
        .stderr(predicates::str::contains("field 'evaluations[0].delta'"));
}

#[test]
fn calibrate_guides_user_when_no_replicates_and_supports_proxy_fallback() {
    let directory = tempdir().unwrap();
    let legacy = directory.path().join("legacy.jsonl");
    let noise = directory.path().join("proxy.json");
    fs::write(
        &legacy,
        [
            r#"{"field":"grid-path","round":1,"probe":"rbitPhase","gain_pct":0.0}"#,
            r#"{"field":"grid-path","round":2,"probe":"rbitPhase","gain_pct":0.3}"#,
            r#"{"field":"grid-path","round":3,"probe":"seenBA","gain_pct":-1.7}"#,
            r#"{"field":"grid-path","round":4,"probe":"seenBA","gain_pct":-1.5}"#,
        ]
        .join("\n"),
    )
    .unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["calibrate", legacy.to_str().unwrap()])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("candidates_with_replicates=0"))
        .stderr(predicates::str::contains("--fallback-repeated-probes"));

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "calibrate",
            legacy.to_str().unwrap(),
            "--fallback-repeated-probes",
            "--output",
            noise.to_str().unwrap(),
        ])
        .assert()
        .success();
    let saved: Value = serde_json::from_str(&fs::read_to_string(&noise).unwrap()).unwrap();
    assert_eq!(saved["confidence_tier"], "low_confidence_proxy");
}

#[test]
fn template_outputs_valid_minimal_record_that_appends_cleanly() {
    let directory = tempdir().unwrap();
    let ledger = directory.path().join("ledger.jsonl");
    let rec = directory.path().join("min.json");
    fs::write(&ledger, "").unwrap();

    let tpl = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "template",
            "--profile",
            "minimal",
            "--task",
            "t1",
            "--round",
            "3",
        ])
        .output()
        .unwrap();
    assert!(tpl.status.success());
    fs::write(&rec, &tpl.stdout).unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["append", ledger.to_str().unwrap(), rec.to_str().unwrap()])
        .assert()
        .success();
}

#[test]
fn backfill_extracts_missing_rounds_into_valid_v2_drafts() {
    let directory = tempdir().unwrap();
    let r117 = directory.path().join("round117");
    fs::create_dir_all(&r117).unwrap();
    fs::write(
        r117.join("REPORT.md"),
        "- **fastHash** 0.9450 已提交\n- **slowProbe** 1.0300 否决\n",
    )
    .unwrap();
    let out = directory.path().join("drafts.jsonl");

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "backfill",
            directory.path().to_str().unwrap(),
            "--task",
            "jsonl-groupby",
            "--output",
            out.to_str().unwrap(),
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("extracted=2"));

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", out.to_str().unwrap()])
        .assert()
        .success();
}

#[test]
fn drift_strict_exits_nonzero_when_insufficient_and_show_missing_exits_nonzero() {
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["drift", "examples/sample_ledger.jsonl", "--strict"])
        .assert()
        .code(1);

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "show",
            "examples/sample_ledger.jsonl",
            "--candidate-id",
            "does-not-exist",
        ])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("not found"));
}
