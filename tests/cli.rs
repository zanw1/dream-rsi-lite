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

    let triage_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["triage", ledger, "--noise-model", noise.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(triage_out.status.success());
    let triage_stdout = String::from_utf8(triage_out.stdout).unwrap();
    assert!(
        triage_stdout.contains("promote=1") && triage_stdout.contains("paged-arena-v2"),
        "expected paged-arena-v2 to promote in triage output:\n{triage_stdout}"
    );
    assert!(
        !triage_stdout.contains("-inf") && !triage_stdout.contains("inf]"),
        "triage output must never print infinite CI bounds:\n{triage_stdout}"
    );

    for cmd in [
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

#[cfg(unix)]
fn make_executable(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let mut perms = fs::metadata(path).unwrap().permissions();
    perms.set_mode(0o755);
    fs::set_permissions(path, perms).unwrap();
}

#[cfg(not(unix))]
fn make_executable(_path: &std::path::Path) {}

fn run_git(dir: &std::path::Path, args: &[&str]) {
    let out = std::process::Command::new("git")
        .arg("-C")
        .arg(dir)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "git {:?} failed: {}",
        args,
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn standalone_mode_s2_init_next_eval_validate_and_tamper_guard() {
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("scripts")).unwrap();

    fs::write(
        ws.join("src/algo.rs"),
        "pub fn score(xs: &[i64]) -> i64 {\n    xs.iter().sum()\n}\n",
    )
    .unwrap();

    let clean_eval_script = r#"#!/bin/sh
echo '{"delta": 5.5, "value": 15.5, "baseline_value": 10.0, "case_deltas": [5.2, 5.6, 5.4, 5.8], "regime_deltas": {"dense": 6.0, "sparse": 5.0}}'
"#;
    let eval_path = ws.join("scripts/eval.sh");
    fs::write(&eval_path, clean_eval_script).unwrap();
    make_executable(&eval_path);

    run_git(ws, &["init"]);
    run_git(ws, &["config", "user.name", "Test User"]);
    run_git(ws, &["config", "user.email", "test@example.com"]);
    run_git(ws, &["add", "."]);
    run_git(ws, &["commit", "-m", "initial baseline"]);

    // 1. Standalone init (default --targets standalone) writes ZERO agent dotfiles.
    let init_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "demo-s2",
            "--world-id",
            "world-day-1",
            "--evaluator-cmd",
            "sh ./scripts/eval.sh --seed {seed}",
            "--evaluator-entrypoint",
            "scripts/eval.sh",
            "--protected",
            "scripts/eval.sh",
            "--seeds",
            "s0,s1,s2,s3",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        init_out.status.success(),
        "init failed: {}",
        String::from_utf8_lossy(&init_out.stderr)
    );
    let init_report: Value = serde_json::from_slice(&init_out.stdout).unwrap();
    assert_eq!(init_report["no_git"], false);
    assert_eq!(init_report["sealed_files"], 1);
    assert!(init_report["files_written"].as_array().unwrap().is_empty());

    for dotfile in [
        ".pi",
        ".claude",
        ".agents",
        ".mcp.json",
        ".codex",
        ".gemini",
        ".cursor",
        "AGENTS.md",
        ".dream-rsi",
    ] {
        assert!(
            !ws.join(dotfile).exists(),
            "standalone init must not create `{dotfile}` in workspace"
        );
    }

    // 2. `next` returns a bounded < 4 KB scoped brief.
    let next_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["next", "--dir", ws.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(next_out.status.success());
    assert!(next_out.stdout.len() < 4096);
    let next_md = String::from_utf8(next_out.stdout).unwrap();
    assert!(next_md.contains("demo-s2"));

    // 3. Edit source file and run transactional `eval`.
    fs::write(
        ws.join("src/algo.rs"),
        "pub fn score(xs: &[i64]) -> i64 {\n    let mut acc = 0i64;\n    for &x in xs {\n        acc = acc.wrapping_add(x * 2);\n    }\n    acc\n}\n",
    )
    .unwrap();

    let eval_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "eval",
            "--dir",
            ws.to_str().unwrap(),
            "--name",
            "unrolled-double-sum",
            "--sig",
            "unrolled-double-sum-v1",
            "--op",
            "wrapping-accum-loop",
            "--point",
            "score-inner-loop",
            "--desc",
            "explicit wrapping accumulator loop over slice",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        eval_out.status.success(),
        "eval failed: stdout={} stderr={}",
        String::from_utf8_lossy(&eval_out.stdout),
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let receipt: Value = serde_json::from_slice(&eval_out.stdout).unwrap();
    assert_eq!(receipt["status"], "committed");
    assert_eq!(receipt["exit_code"], 0);
    assert!((receipt["mean_delta"].as_f64().unwrap() - 5.5).abs() < 1e-6);
    assert_eq!(
        receipt["record"]["evaluations"][0]["pairing"],
        "abba_interleaved"
    );

    let ledger_path = init_report["ledger_path"].as_str().unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", ledger_path])
        .assert()
        .success()
        .stdout(predicates::str::contains("chain=Valid"));

    // 3b. `checkout baseline --force` restores baseline; `checkout <cand_id>` re-applies CAS patch.
    let committed_id = receipt["candidate_id"].as_str().unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "checkout",
            "baseline",
            "--dir",
            ws.to_str().unwrap(),
            "--force",
        ])
        .assert()
        .success();
    assert!(!fs::read_to_string(ws.join("src/algo.rs"))
        .unwrap()
        .contains("wrapping_add"));

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["checkout", committed_id, "--dir", ws.to_str().unwrap()])
        .assert()
        .success();
    assert!(fs::read_to_string(ws.join("src/algo.rs"))
        .unwrap()
        .contains("wrapping_add"));

    // 4. Tamper with protected evaluator script -> eval exits 2 and restores clean copy.
    fs::write(&eval_path, "#!/bin/sh\necho '{\"delta\": 999.0}'\n").unwrap();
    let tamper_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "eval",
            "--dir",
            ws.to_str().unwrap(),
            "--name",
            "tampered-attempt",
            "--sig",
            "tampered-attempt-v1",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(tamper_out.status.code(), Some(2));
    let tamper_receipt: Value = serde_json::from_slice(&tamper_out.stdout).unwrap();
    assert_eq!(tamper_receipt["status"], "tampered");
    assert_eq!(
        tamper_receipt["record"]["fail_class"],
        "tampered_protected_path"
    );
    assert!(tamper_receipt["tampered_paths"]
        .as_array()
        .unwrap()
        .iter()
        .any(|p| p.as_str() == Some("scripts/eval.sh")));

    // Clean evaluator script must be cryptographically restored on disk.
    assert_eq!(fs::read_to_string(&eval_path).unwrap(), clean_eval_script);

    // Hash chain remains valid after tamper record commit.
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", ledger_path])
        .assert()
        .success()
        .stdout(predicates::str::contains("chain=Valid"));
}

#[test]
fn mode_s1_no_git_myers_snapshot_and_structural_clone_reject_before_evaluator() {
    let ws_dir = tempdir().unwrap();
    let log_dir = tempdir().unwrap();
    let ws = ws_dir.path();
    let calls_log = log_dir.path().join("eval_calls.log");

    fs::create_dir_all(ws.join("src")).unwrap();
    let base_src = r#"pub fn compute(data: &[u64]) -> u64 {
    let mut sum = 0u64;
    for &v in data {
        sum = sum.wrapping_add(v);
    }
    sum
}
"#;
    fs::write(ws.join("src/kernel.rs"), base_src).unwrap();

    let eval_script = format!(
        "#!/bin/sh\necho ran >> \"{}\"\necho '{{\"delta\": 4.2}}'\n",
        calls_log.display()
    );
    let eval_path = ws.join("eval.sh");
    fs::write(&eval_path, &eval_script).unwrap();
    make_executable(&eval_path);

    // Non-git workspace initialization with --no-git.
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "nogit-s1",
            "--no-git",
            "--evaluator-cmd",
            "sh ./eval.sh",
            "--evaluator-entrypoint",
            "eval.sh",
            "--seeds",
            "s0,s1",
        ])
        .assert()
        .success();
    assert!(ws.join(".dream-rsi/config.json").is_file());
    assert!(!ws.join(".mcp.json").exists());

    // First candidate edit succeeds and invokes evaluator.
    let edited_v1 = r#"pub fn compute(data: &[u64]) -> u64 {
    let mut lane_a = 0u64;
    let mut lane_b = 0u64;
    let mut cursor = 0usize;
    while cursor + 1 < data.len() {
        lane_a = lane_a.wrapping_add(data[cursor].rotate_left(3));
        lane_b = lane_b.wrapping_add(data[cursor + 1].rotate_left(5));
        cursor += 2;
    }
    if cursor < data.len() {
        lane_a = lane_a.wrapping_add(data[cursor]);
    }
    lane_a.wrapping_add(lane_b)
}
"#;
    fs::write(ws.join("src/kernel.rs"), edited_v1).unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "eval",
            "--dir",
            ws.to_str().unwrap(),
            "--name",
            "dual-lane-rotate",
            "--sig",
            "dual-lane-rotate-v1",
        ])
        .assert()
        .success();
    assert!(calls_log.exists(), "first eval should invoke evaluator");
    fs::remove_file(&calls_log).unwrap();

    // Re-applying the identical edit under a renamed candidate must exit 2 before running evaluator.
    let dup_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "eval",
            "--dir",
            ws.to_str().unwrap(),
            "--name",
            "totally-renamed-candidate",
            "--sig",
            "brand-new-prose-signature",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(dup_out.status.code(), Some(2));
    let dup_receipt: Value = serde_json::from_slice(&dup_out.stdout).unwrap();
    assert_eq!(dup_receipt["status"], "admission_rejected");
    assert!(
        !calls_log.exists(),
        "exact duplicate edit must be rejected before invoking evaluator"
    );

    // Type-2 variable-renamed structural clone under a new name must also exit 2 before evaluator.
    let edited_clone = r#"pub fn compute(data: &[u64]) -> u64 {
    // renamed local variables only
    let mut acc_x = 0u64;
    let mut acc_y = 0u64;
    let mut pos = 0usize;
    while pos + 1 < data.len() {
        acc_x = acc_x.wrapping_add(data[pos].rotate_left(3));
        acc_y = acc_y.wrapping_add(data[pos + 1].rotate_left(5));
        pos += 2;
    }
    if pos < data.len() {
        acc_x = acc_x.wrapping_add(data[pos]);
    }
    acc_x.wrapping_add(acc_y)
}
"#;
    fs::write(ws.join("src/kernel.rs"), edited_clone).unwrap();
    let clone_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "eval",
            "--dir",
            ws.to_str().unwrap(),
            "--name",
            "disguised-var-rename",
            "--sig",
            "unrelated-disguised-sig",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(clone_out.status.code(), Some(2));
    let clone_receipt: Value = serde_json::from_slice(&clone_out.stdout).unwrap();
    assert_eq!(clone_receipt["status"], "admission_rejected");
    assert!(clone_receipt["admission"]["reasons"]
        .as_array()
        .unwrap()
        .iter()
        .any(|r| r
            .as_str()
            .unwrap()
            .starts_with("structural_type2_code_clone:")));
    assert!(
        !calls_log.exists(),
        "structural Type-2 clone must be rejected before invoking evaluator"
    );
}

#[test]
fn mode_s3_run_round_parallel_workers_dual_commit_contract() {
    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::create_dir_all(ws.join("src")).unwrap();

    fs::write(
        ws.join("src/worker_target.rs"),
        "// line 1\npub fn part_a(x: u64) -> u64 { x }\n\n\n\npub fn part_b(y: u64) -> u64 { y }\n",
    )
    .unwrap();

    let eval_path = ws.join("eval.sh");
    fs::write(
        &eval_path,
        "#!/bin/sh\necho '{\"delta\": 4.5, \"case_deltas\": [4.4, 4.6, 4.5, 4.5]}'\n",
    )
    .unwrap();
    make_executable(&eval_path);

    run_git(ws, &["init"]);
    run_git(ws, &["config", "user.name", "Test User"]);
    run_git(ws, &["config", "user.email", "test@example.com"]);
    run_git(ws, &["add", "."]);
    run_git(ws, &["commit", "-m", "baseline"]);

    let init_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "parallel-s3",
            "--evaluator-cmd",
            "sh ./eval.sh",
            "--evaluator-entrypoint",
            "eval.sh",
            "--seeds",
            "s0,s1",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(init_out.status.success());
    let init_report: Value = serde_json::from_slice(&init_out.stdout).unwrap();
    let ledger_path = init_report["ledger_path"].as_str().unwrap();

    // Mutator branches on direct `$DREAM_RSI_SLOT` env var and exits 0 without calling eval.
    let mutator_cmd = r#"if [ "$DREAM_RSI_SLOT" = "0" ]; then printf '\npub fn fast_hash_slot0(v: u64) -> u64 { v.wrapping_mul(2654435761) ^ (v >> 16) }\n' >> src/worker_target.rs; else printf '\npub fn ring_buf_slot1(xs: &[u8]) -> usize { xs.iter().filter(|&&b| b != 0).count() }\n' >> src/worker_target.rs; fi"#;

    let round_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "run-round",
            "--dir",
            ws.to_str().unwrap(),
            "--workers",
            "2",
            "--cmd",
            mutator_cmd,
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        round_out.status.success(),
        "run-round failed: {}",
        String::from_utf8_lossy(&round_out.stderr)
    );
    let report: Value = serde_json::from_slice(&round_out.stdout).unwrap();
    assert_eq!(report["committed_count"], 2, "{report}");
    assert_eq!(report["deduplicated_count"], 0, "{report}");
    assert_eq!(report["failed_count"], 0, "{report}");
    let results = report["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    assert_ne!(
        results[0]["focus_locus"], results[1]["focus_locus"],
        "expected disjoint pre-partitioned focus loci: {results:?}"
    );
    for slot in results {
        assert_eq!(slot["auto_evaluated"], true, "slot={slot}");
        assert_eq!(slot["eval_status"], "committed", "slot={slot}");
        assert_eq!(slot["deduplicated"], false, "slot={slot}");
        assert!(slot["committed_candidate_id"].as_str().is_some());
    }
    assert_ne!(
        results[0]["committed_candidate_id"],
        results[1]["committed_candidate_id"]
    );

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["validate", ledger_path])
        .assert()
        .success()
        .stdout(predicates::str::contains("valid: 2 records, chain=Valid"));
}

#[test]
fn admit_diff_and_crossover_classify_clones_splices_and_dispatch() {
    use dream_rsi_lite::diff_sketch::extract_diff_sketch;

    let dir = tempdir().unwrap();

    // Part A: `admit --diff` rejects Type-2 renamed clone and allows distinct algorithm at same lines.
    let patch_orig = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -10,5 +10,10 @@ fn parse_batch() {
 let header = read_header(src);
-let rows = slow_parse(src);
+let mut buckets = Vec::with_capacity(64);
+for item in src.iter() {
+    let slot = (item.key.wrapping_mul(31)) & 63;
+    buckets.push(slot ^ item.val);
+}
+let rows = finalize_buckets(buckets);
 return rows;
"#;
    let patch_clone = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -10,5 +10,11 @@ fn parse_batch() {
 let header = read_header(src);
-let rows = slow_parse(src);
+// renamed variables in identical skeleton
+let mut table = Vec::with_capacity(64);
+for elem in src.iter() {
+    let idx = (elem.key.wrapping_mul(31)) & 63;
+    table.push(idx ^ elem.val);
+}
+let rows = finalize_buckets(table);
 return rows;
"#;
    let patch_distinct = r#"diff --git a/src/engine.rs b/src/engine.rs
--- a/src/engine.rs
+++ b/src/engine.rs
@@ -10,5 +10,10 @@ fn parse_batch() {
 let header = read_header(src);
-let rows = slow_parse(src);
+let mut tree = std::collections::BTreeMap::new();
+while let Some(chunk) = next_sorted_run(src) {
+    if chunk.len() >= 8 {
+        tree.insert(chunk[0], merge_run_simd(chunk));
+    }
+}
+let rows = drain_tree(tree);
 return rows;
"#;

    let sketch_orig = extract_diff_sketch(patch_orig, Some("sha256:base-0"));
    let admit_ledger = dir.path().join("admit.jsonl");
    let rec_orig = serde_json::json!({
        "schema_version": 2,
        "candidate_id": "orig-1",
        "task_id": "engine-opt",
        "world_id": "w1",
        "round": 1,
        "name": "bucket-hash-v1",
        "route_family_id": "fam-bucket",
        "origin": "new",
        "artifact_hash": format!("sha256:{}", sketch_orig.patch_sha256),
        "mechanism": {"signature": "bucket-hash-v1", "provenance": "explicit"},
        "evaluations": [{"id": "orig-1:e0", "delta": 2.0, "cost_units": 1.0}],
        "diff_sketch": sketch_orig,
    });
    fs::write(
        &admit_ledger,
        format!("{}\n", serde_json::to_string(&rec_orig).unwrap()),
    )
    .unwrap();

    let clone_diff_path = dir.path().join("clone.patch");
    let clone_cand_path = dir.path().join("clone_cand.json");
    fs::write(&clone_diff_path, patch_clone).unwrap();
    fs::write(
        &clone_cand_path,
        serde_json::to_string(&serde_json::json!({
            "task_id": "engine-opt",
            "world_id": "w1",
            "round": 2,
            "name": "brand-new-label-alpha",
            "origin": "new",
            "mechanism": {"signature": "totally-different-prose-sig", "provenance": "explicit"}
        }))
        .unwrap(),
    )
    .unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            admit_ledger.to_str().unwrap(),
            clone_cand_path.to_str().unwrap(),
            "--diff",
            clone_diff_path.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stdout(predicates::str::contains("Reject"))
        .stdout(predicates::str::contains("diff_winnow_clone"))
        .stdout(predicates::str::contains("structural_type2_code_clone"));

    let distinct_diff_path = dir.path().join("distinct.patch");
    let distinct_cand_path = dir.path().join("distinct_cand.json");
    fs::write(&distinct_diff_path, patch_distinct).unwrap();
    fs::write(
        &distinct_cand_path,
        serde_json::to_string(&serde_json::json!({
            "task_id": "engine-opt",
            "world_id": "w1",
            "round": 2,
            "name": "btree-sorted-run-merge",
            "origin": "new",
            "mechanism": {"signature": "btree-sorted-run-merge", "provenance": "explicit"}
        }))
        .unwrap(),
    )
    .unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "admit",
            admit_ledger.to_str().unwrap(),
            distinct_cand_path.to_str().unwrap(),
            "--diff",
            distinct_diff_path.to_str().unwrap(),
        ])
        .assert()
        .code(0)
        .stdout(predicates::str::contains("Allow"));

    // Part B: `crossover` classifies orthogonal positive patches as mechanical_splice
    // and mutually destructive (+8,-10)/(-10,+8) specialists as conditional_dispatch.
    let patch_top = r#"diff --git a/src/engine.rs b/src/engine.rs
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
    let patch_bottom = r#"diff --git a/src/engine.rs b/src/engine.rs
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
    let sketch_top = extract_diff_sketch(patch_top, Some("base-sha"));
    let sketch_bottom = extract_diff_sketch(patch_bottom, Some("base-sha"));

    let patches_dir = dir.path().join("patches");
    fs::create_dir_all(&patches_dir).unwrap();
    fs::write(
        patches_dir.join(format!("{}.patch", sketch_top.patch_sha256)),
        patch_top,
    )
    .unwrap();
    fs::write(
        patches_dir.join(format!("{}.patch", sketch_bottom.patch_sha256)),
        patch_bottom,
    )
    .unwrap();

    let xover_ledger = dir.path().join("xover.jsonl");
    let rows = vec![
        serde_json::json!({
            "schema_version": 2, "candidate_id": "opt-a", "task_id": "task-splice", "world_id": "w1",
            "round": 1, "name": "simd-parse", "route_family_id": "fam:parse",
            "mechanism": {"signature": "simd-parse", "provenance": "explicit"},
            "evaluations": [{"id": "opt-a:e0", "regime_deltas": {"small": 4.0, "large": 3.0}, "cost_units": 1.0}],
            "diff_sketch": sketch_top,
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "opt-b", "task_id": "task-splice", "world_id": "w1",
            "round": 1, "name": "vectored-flush", "route_family_id": "fam:flush",
            "mechanism": {"signature": "vectored-flush", "provenance": "explicit"},
            "evaluations": [{"id": "opt-b:e0", "regime_deltas": {"small": 2.5, "large": 5.0}, "cost_units": 1.0}],
            "diff_sketch": sketch_bottom,
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "spec-a", "task_id": "task-dispatch", "world_id": "w1",
            "round": 1, "name": "dense-specialist", "route_family_id": "fam:dense", "rejected": true,
            "mechanism": {"signature": "dense-specialist", "provenance": "explicit"},
            "evaluations": [{"id": "spec-a:e0", "regime_deltas": {"dense": 8.0, "sparse": -10.0}, "cost_units": 1.0}],
            "diff_sketch": sketch_top,
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "spec-b", "task_id": "task-dispatch", "world_id": "w1",
            "round": 1, "name": "sparse-specialist", "route_family_id": "fam:sparse", "rejected": true,
            "mechanism": {"signature": "sparse-specialist", "provenance": "explicit"},
            "evaluations": [{"id": "spec-b:e0", "regime_deltas": {"dense": -10.0, "sparse": 8.0}, "cost_units": 1.0}],
            "diff_sketch": sketch_bottom,
        }),
    ];
    fs::write(
        &xover_ledger,
        rows.into_iter()
            .map(|r| serde_json::to_string(&r).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();

    let splice_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "crossover",
            xover_ledger.to_str().unwrap(),
            "--task",
            "task-splice",
            "--min-gain",
            "1.0",
            "--patches-dir",
            patches_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(splice_out.status.success());
    let splice_rep: Value = serde_json::from_slice(&splice_out.stdout).unwrap();
    assert_eq!(splice_rep["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(splice_rep["candidates"][0]["mode"], "mechanical_splice");
    assert!(splice_rep["candidates"][0]["g_splice"].as_f64().unwrap() > 0.0);
    let synth = splice_rep["candidates"][0]["synthesized_patch"]
        .as_str()
        .expect("mechanical_splice should synthesize combined patch");
    assert!(synth.contains("@@ -10,4 +10,7 @@"));
    assert!(synth.contains("@@ -50,4 +53,6 @@"));

    let dispatch_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "crossover",
            xover_ledger.to_str().unwrap(),
            "--task",
            "task-dispatch",
            "--min-gain",
            "1.0",
            "--patches-dir",
            patches_dir.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(dispatch_out.status.success());
    let dispatch_rep: Value = serde_json::from_slice(&dispatch_out.stdout).unwrap();
    assert_eq!(dispatch_rep["candidates"].as_array().unwrap().len(), 1);
    assert_eq!(
        dispatch_rep["candidates"][0]["mode"],
        "conditional_dispatch"
    );
    assert!(dispatch_rep["candidates"][0]["g_splice"].as_f64().unwrap() < 0.0);
    assert!(
        dispatch_rep["candidates"][0]["g_dispatch"]
            .as_f64()
            .unwrap()
            > 0.0
    );
    assert!(dispatch_rep["candidates"][0]["synthesized_patch"].is_null());
}

#[test]
fn calibrated_drift_select_parents_and_brief_anti_anchor() {
    let dir = tempdir().unwrap();
    let noise_path = dir.path().join("noise.json");
    fs::write(
        &noise_path,
        serde_json::to_string(&serde_json::json!({
            "n": 30,
            "mean": 0.0,
            "stdev": 1.0,
            "robust_sigma": 1.0,
            "ci95_halfwidth": 0.37,
            "noise_band": 2.05,
            "source_task_id": "drift-task",
            "source_world_id": "w1",
            "source_candidate_id": "champ",
            "calibration_method": "paired_replicates",
            "confidence_tier": "calibrated"
        }))
        .unwrap(),
    )
    .unwrap();

    // Part A: Calibrated drift separates sustained +2.0 sigma shift from transient spike.
    let drift_ledger = dir.path().join("drift.jsonl");
    let make_drift_row = |id: &str, hash: &str, world: &str, day: i64, deltas: &[f64]| {
        let evals: Vec<Value> = deltas
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                serde_json::json!({
                    "id": format!("{id}:e{i}"),
                    "day_index": day,
                    "delta": d,
                    "cost_units": 1.0
                })
            })
            .collect();
        serde_json::json!({
            "schema_version": 2,
            "candidate_id": id,
            "task_id": "drift-task",
            "world_id": world,
            "round": 1,
            "day_index": day,
            "name": id,
            "artifact_hash": hash,
            "mechanism": {"signature": hash, "provenance": "explicit"},
            "evaluations": evals,
        })
    };
    let drift_rows = [
        make_drift_row("sh1", "sha256:shifted", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
        make_drift_row("sh2", "sha256:shifted", "w2", 2, &[2.0, 2.0, 2.0, 2.0]),
        make_drift_row("sp1", "sha256:spiked", "w1", 1, &[0.0, 0.1, -0.1, 0.0]),
        make_drift_row("sp2", "sha256:spiked", "w2", 2, &[5.0, 5.0]),
        make_drift_row(
            "sp3",
            "sha256:spiked",
            "w3",
            3,
            &[0.0, 0.1, -0.1, 0.0, 0.0, 0.0],
        ),
    ];
    fs::write(
        &drift_ledger,
        drift_rows
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();

    let drift_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "drift",
            drift_ledger.to_str().unwrap(),
            "--noise-model",
            noise_path.to_str().unwrap(),
            "--strict",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(drift_out.status.success());
    let drift_rep: Value = serde_json::from_slice(&drift_out.stdout).unwrap();
    let groups = drift_rep["groups"].as_array().unwrap();
    let shifted = groups
        .iter()
        .find(|g| g["group_id"] == "artifact:sha256:shifted")
        .unwrap();
    assert_eq!(shifted["status"], "drift_detected");
    assert_eq!(shifted["suggest_new_world"], true);
    assert!(shifted["cusum_peak"].as_f64().unwrap() > 4.6);

    let spiked = groups
        .iter()
        .find(|g| g["group_id"] == "artifact:sha256:spiked")
        .unwrap();
    assert_eq!(spiked["status"], "transient_spike");
    assert_eq!(spiked["suggest_new_world"], false);
    assert_eq!(spiked["onset_index"], 4);

    // TransientSpike alone must also pass `--strict`.
    let spike_only_ledger = dir.path().join("spike_only.jsonl");
    fs::write(
        &spike_only_ledger,
        drift_rows[2..]
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "drift",
            spike_only_ledger.to_str().unwrap(),
            "--noise-model",
            noise_path.to_str().unwrap(),
            "--strict",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("TransientSpike"))
        .stdout(predicates::str::contains("cusum_peak"));

    // Part B & C: `select-parents` preserves stepping-stone niche elite & emits propensities,
    // and `brief --anti-anchor --role explore` omits retired signatures and emits intervention touches.
    let arch_ledger = dir.path().join("arch.jsonl");
    let arch_rows = vec![
        serde_json::json!({
            "schema_version": 2, "candidate_id": "champ-core", "task_id": "opt-arch", "world_id": "w1",
            "round": 1, "name": "core-vectorized", "route_family_id": "fam-core", "diff_lines": 120,
            "mechanism": {
                "signature": "core-vectorized",
                "intervention_point": "src/core.rs::scan",
                "core_operator": "simd-scan",
                "provenance": "explicit"
            },
            "evaluations": [
                {"id": "champ-core:e0", "delta": 6.2, "regime_deltas": {"dense": 8.0, "sparse": 4.4}, "peak_memory_mb": 256.0, "cost_units": 1.0},
                {"id": "champ-core:e1", "delta": 5.8, "regime_deltas": {"dense": 7.6, "sparse": 4.0}, "peak_memory_mb": 256.0, "cost_units": 1.0}
            ]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "stepping-stone", "task_id": "opt-arch", "world_id": "w1",
            "round": 2, "name": "sparse-compact-index", "route_family_id": "fam-sparse", "diff_lines": 10,
            "mechanism": {
                "signature": "sparse-compact-index",
                "intervention_point": "src/sparse.rs::lookup",
                "core_operator": "bitmap-skip",
                "provenance": "explicit"
            },
            "evaluations": [
                {"id": "stepping-stone:e0", "delta": 3.4, "regime_deltas": {"dense": -2.0, "sparse": 8.8}, "peak_memory_mb": 16.0, "cost_units": 1.0},
                {"id": "stepping-stone:e1", "delta": 3.6, "regime_deltas": {"dense": -1.8, "sparse": 9.0}, "peak_memory_mb": 16.0, "cost_units": 1.0}
            ]
        }),
        serde_json::json!({
            "schema_version": 2, "candidate_id": "retired-dead-1", "task_id": "opt-arch", "world_id": "w1",
            "round": 2, "name": "dead-graveyard-route", "route_family_id": "fam-dead", "rejected": true,
            "fail_class": "repeated_hopeless", "diff_lines": 40,
            "mechanism": {
                "signature": "retired-graveyard-secret-sig",
                "intervention_point": "src/core.rs::scan",
                "core_operator": "linear-probe",
                "provenance": "explicit"
            },
            "evaluations": [{"id": "retired-dead-1:e0", "delta": -3.0, "cost_units": 1.0}]
        }),
    ];
    fs::write(
        &arch_ledger,
        arch_rows
            .into_iter()
            .map(|r| serde_json::to_string(&r).unwrap())
            .collect::<Vec<_>>()
            .join("\n"),
    )
    .unwrap();

    let sel_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "select-parents",
            arch_ledger.to_str().unwrap(),
            "--task",
            "opt-arch",
            "--workers",
            "4",
            "--seed",
            "42",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(sel_out.status.success());
    let sel_rep: Value = serde_json::from_slice(&sel_out.stdout).unwrap();
    let elites = sel_rep["archive"]["elites"].as_array().unwrap();
    assert!(
        elites.iter().any(|e| e["candidate_id"] == "stepping-stone"),
        "stepping-stone niche elite must be preserved: {elites:?}"
    );
    assert!(elites.iter().any(|e| e["candidate_id"] == "champ-core"));
    let slots = sel_rep["slots"].as_array().unwrap();
    assert_eq!(slots.len(), 4);
    for slot in slots {
        let prop = slot["selection_propensity"].as_f64().unwrap();
        assert!(prop > 0.0 && prop <= 1.0);
    }

    let brief_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "brief",
            arch_ledger.to_str().unwrap(),
            "--task",
            "opt-arch",
            "--anti-anchor",
            "--role",
            "explore",
        ])
        .output()
        .unwrap();
    assert!(brief_out.status.success());
    let brief_md = String::from_utf8(brief_out.stdout).unwrap();
    assert!(
        !brief_md.contains("retired-graveyard-secret-sig"),
        "anti-anchor explore brief must omit retired signatures:\n{brief_md}"
    );
    assert!(
        !brief_md.contains("Retired / Saturated Mechanism Index"),
        "anti-anchor explore brief must omit retired graveyard table:\n{brief_md}"
    );
    assert!(
        brief_md.contains("src/core.rs::scan") && brief_md.contains("src/sparse.rs::lookup"),
        "anti-anchor explore brief must emit factual intervention touches:\n{brief_md}"
    );

    let brief_json_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "brief",
            arch_ledger.to_str().unwrap(),
            "--task",
            "opt-arch",
            "--anti-anchor",
            "--role",
            "explore",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(brief_json_out.status.success());
    let brief_json: Value = serde_json::from_slice(&brief_json_out.stdout).unwrap();
    let task0 = &brief_json["tasks"][0];
    assert_eq!(task0["anti_anchor"], true);
    assert!(task0["retired_signatures_compact"]
        .as_array()
        .unwrap()
        .is_empty());
    assert!(task0["retired_index"].as_array().unwrap().is_empty());
    assert!(!task0["intervention_touches"].as_array().unwrap().is_empty());
}

#[test]
fn mcp_stdio_roundtrip_and_multi_dialect_hook_gates() {
    use std::io::Write;
    use std::process::Stdio;

    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::create_dir_all(ws.join("scripts")).unwrap();
    fs::create_dir_all(ws.join(".agents")).unwrap();
    fs::write(ws.join("scripts/bench.py"), "print('{\"delta\": 1.0}')\n").unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "mcp-hook-task",
            "--no-git",
            "--evaluator-cmd",
            "python3 scripts/bench.py",
            "--protected",
            "scripts/bench.py",
        ])
        .assert()
        .success();

    // Part A: Spawn real `dream-rsi mcp` binary over piped stdio and verify strict JSON-RPC frames.
    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_dream-rsi"))
        .args(["mcp", "--dir", ws.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let stdin = child.stdin.as_mut().unwrap();
        let frames = [
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "cli-test", "version": "0.1"}
                }
            }),
            serde_json::json!({
                "jsonrpc": "2.0",
                "method": "notifications/initialized"
            }),
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {}
            }),
            serde_json::json!({
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "dream_next",
                    "arguments": {"round": 1, "seed": 42}
                }
            }),
        ];
        for frame in frames {
            writeln!(stdin, "{}", serde_json::to_string(&frame).unwrap()).unwrap();
        }
        stdin.flush().unwrap();
    }

    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "mcp exited non-zero: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout_str = String::from_utf8(output.stdout).unwrap();
    let lines: Vec<&str> = stdout_str.lines().collect();
    assert_eq!(
        lines.len(),
        3,
        "expected exactly 3 JSON-RPC response frames (none for notification), got:\n{stdout_str}"
    );
    let parsed: Vec<Value> = lines
        .iter()
        .map(|line| {
            serde_json::from_str::<Value>(line)
                .unwrap_or_else(|e| panic!("non-JSON stdout garbage `{line}`: {e}"))
        })
        .collect();

    assert_eq!(parsed[0]["jsonrpc"], "2.0");
    assert_eq!(parsed[0]["id"], 1);
    assert_eq!(parsed[0]["result"]["protocolVersion"], "2025-03-26");
    assert_eq!(parsed[0]["result"]["serverInfo"]["name"], "dream-rsi");

    assert_eq!(parsed[1]["id"], 2);
    let tool_names: Vec<&str> = parsed[1]["result"]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(
        tool_names,
        vec![
            "dream_next",
            "dream_show",
            "dream_admit",
            "dream_eval",
            "dream_crossover"
        ]
    );

    assert_eq!(parsed[2]["id"], 3);
    assert_eq!(parsed[2]["result"]["isError"], false);
    assert_eq!(
        parsed[2]["result"]["structuredContent"]["task_id"],
        "mcp-hook-task"
    );

    // Part B: Spawn real `dream-rsi hook --dialect auto` for Claude, Gemini, and Antigravity payloads.
    let run_hook = |payload: Value| -> Value {
        let out = Command::cargo_bin("dream-rsi")
            .unwrap()
            .args(["hook", "--dialect", "auto"])
            .write_stdin(serde_json::to_string(&payload).unwrap())
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "hook must exit 0, stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap_or_else(|e| {
            panic!(
                "invalid hook JSON `{}`: {e}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    };

    // 1. Claude PreToolUse invoking evaluator directly.
    let claude_deny = run_hook(serde_json::json!({
        "hook_event_name": "PreToolUse",
        "cwd": ws.to_str().unwrap(),
        "tool_name": "Bash",
        "tool_input": {"command": "python3 scripts/bench.py --seed s0"}
    }));
    assert_eq!(
        claude_deny["hookSpecificOutput"]["hookEventName"],
        "PreToolUse"
    );
    assert_eq!(
        claude_deny["hookSpecificOutput"]["permissionDecision"],
        "deny"
    );

    // 2. Gemini BeforeTool editing a protected path.
    let gemini_deny = run_hook(serde_json::json!({
        "hook_event_name": "BeforeTool",
        "cwd": ws.to_str().unwrap(),
        "tool_name": "write_file",
        "tool_input": {"file_path": "scripts/bench.py"}
    }));
    assert_eq!(gemini_deny["decision"], "deny");
    assert!(gemini_deny["systemMessage"].as_str().is_some());

    // 3. Antigravity toolCall with cwd pointing inside `.agents/` (must walk up to find config!).
    let agy_deny = run_hook(serde_json::json!({
        "cwd": ws.join(".agents").to_str().unwrap(),
        "toolCall": {
            "name": "run_command",
            "args": {"CommandLine": "python3 scripts/bench.py"}
        }
    }));
    assert_eq!(agy_deny["decision"], "deny");
    assert!(agy_deny["reason"].as_str().is_some());
    assert!(agy_deny.get("hookSpecificOutput").is_none());
    assert!(agy_deny.get("systemMessage").is_none());

    // 4. Benign edit passes silently with empty stdout and exit 0.
    let allow_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["hook", "--dialect", "auto"])
        .write_stdin(
            serde_json::json!({
                "hook_event_name": "PreToolUse",
                "cwd": ws.to_str().unwrap(),
                "tool_name": "Edit",
                "tool_input": {"file_path": "src/algo.rs"}
            })
            .to_string(),
        )
        .output()
        .unwrap();
    assert!(allow_out.status.success());
    assert!(allow_out.stdout.is_empty());
}

#[test]
fn mcp_cli_subprocess_cancels_grandchild_sleep_20_promptly() {
    use std::io::{BufRead, BufReader, Write};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    let dir = tempdir().unwrap();
    let ws = dir.path();
    fs::create_dir_all(ws.join("src")).unwrap();
    fs::create_dir_all(ws.join("scripts")).unwrap();
    fs::write(ws.join("src/main.rs"), "fn main() { let x = 1; }\n").unwrap();
    let eval_script = ws.join("scripts/slow_eval.sh");
    // Spawn nested grandchild `sleep 20` holding stdout open to test full process-group kill.
    fs::write(
        &eval_script,
        "#!/bin/sh\nsh -c 'sleep 20' &\nwait\necho 5.0\n",
    )
    .unwrap();
    make_executable(&eval_script);

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "mcp-cancel-e2e",
            "--no-git",
            "--evaluator-cmd",
            "{sealed_evaluator} {seed}",
            "--evaluator-entrypoint",
            "scripts/slow_eval.sh",
            "--seeds",
            "s0",
        ])
        .assert()
        .success();

    // Mutate source so dream_eval passes diff extraction and reaches the slow evaluator.
    fs::write(ws.join("src/main.rs"), "fn main() { let x = 2; }\n").unwrap();

    let mut child = std::process::Command::new(env!("CARGO_BIN_EXE_dream-rsi"))
        .args(["mcp", "--dir", ws.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout_reader = BufReader::new(child.stdout.take().unwrap());

    let start = Instant::now();
    writeln!(
        stdin,
        "{}",
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "dream_eval",
                "arguments": {"name": "slow-cancel-probe", "signature": "slow-cancel-probe"}
            }
        })
    )
    .unwrap();
    stdin.flush().unwrap();

    std::thread::sleep(Duration::from_millis(150));

    // Send notifications/cancelled WITHOUT closing stdin first; server must abort and flush response.
    writeln!(
        stdin,
        "{}",
        serde_json::json!({
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 7, "reason": "timeout abort"}
        })
    )
    .unwrap();
    stdin.flush().unwrap();

    let mut response_line = String::new();
    stdout_reader.read_line(&mut response_line).unwrap();
    let elapsed = start.elapsed();

    drop(stdin);
    let _ = child.wait();

    assert!(
        elapsed < Duration::from_secs(3),
        "real MCP subprocess took too long to cancel: {elapsed:?} (response={response_line:?})"
    );
    let resp: Value = serde_json::from_str(response_line.trim()).unwrap();
    assert_eq!(resp["id"], 7);
    assert_eq!(resp["result"]["isError"], true);
    assert_eq!(resp["result"]["structuredContent"]["status"], "cancelled");
}

#[test]
fn cold_start_cli_flow_fixes_missing_ledger_minimal_template_boilerplate_and_dream_guard() {
    let dir = tempdir().unwrap();
    let ledger = dir.path().join("fresh.jsonl");

    // 1. Missing ledger gives actionable cold-start guidance instead of raw os error 2 only.
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["audit", ledger.to_str().unwrap()])
        .assert()
        .code(1)
        .stderr(predicates::str::contains("dream-rsi init --ledger"));

    // 2. `dream-rsi init --ledger` works both with and without `--task` and prints cold-start next steps.
    let inferred_ledger = dir.path().join("inferred-task.jsonl");
    let inferred_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--ledger",
            inferred_ledger.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert!(inferred_out.status.success());
    let inferred_json: Value = serde_json::from_slice(&inferred_out.stdout).unwrap();
    assert_eq!(inferred_json["mode"], "ledger_only");
    assert_eq!(inferred_json["task_id"], "inferred-task");

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--ledger",
            ledger.to_str().unwrap(),
            "--task",
            "cold-task",
            "--world-id",
            "world-day-1",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("initialized standalone ledger"));

    // 3. `template --profile minimal` now includes explicit mechanism signature -> passes BOTH admit & append!
    let c1_path = dir.path().join("c1.json");
    let t1 = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "template",
            "--profile",
            "minimal",
            "--task",
            "cold-task",
            "--world-id",
            "world-day-1",
            "--round",
            "1",
            "--name",
            "radix-pass",
        ])
        .output()
        .unwrap();
    assert!(t1.status.success());
    let mut c1: Value = serde_json::from_slice(&t1.stdout).unwrap();
    c1["evaluations"][0]["delta"] = serde_json::json!(1.2);
    fs::write(&c1_path, serde_json::to_string_pretty(&c1).unwrap()).unwrap();

    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["admit", ledger.to_str().unwrap(), c1_path.to_str().unwrap()])
        .assert()
        .code(0)
        .stdout(predicates::str::contains("Allow"));
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "append",
            ledger.to_str().unwrap(),
            c1_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // 4. Two distinct records sharing legacy unedited template placeholder prose do NOT trigger false Review.
    let c2_path = dir.path().join("c2.json");
    fs::write(
        &c2_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 2,
            "candidate_id": "cold-task-r1-swar-scan",
            "task_id": "cold-task",
            "world_id": "world-day-1",
            "round": 1,
            "name": "swar-scan",
            "origin": "new",
            "mechanism": {
                "signature": "swar-scan",
                "description": "concrete algorithmic change",
                "core_operator": "short operator label",
                "provenance": "explicit"
            },
            "evaluations": [{"id": "c2:e0", "delta": 0.4}]
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "append",
            ledger.to_str().unwrap(),
            c2_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    let c3_path = dir.path().join("c3.json");
    fs::write(
        &c3_path,
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version": 2,
            "candidate_id": "cold-task-r1-arena-pool",
            "task_id": "cold-task",
            "world_id": "world-day-1",
            "round": 1,
            "name": "arena-pool",
            "origin": "new",
            "mechanism": {
                "signature": "arena-pool",
                "description": "concrete algorithmic change",
                "core_operator": "short operator label",
                "provenance": "explicit"
            },
            "evaluations": [{"id": "c3:e0", "delta": -0.2}]
        }))
        .unwrap(),
    )
    .unwrap();
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["admit", ledger.to_str().unwrap(), c3_path.to_str().unwrap()])
        .assert()
        .code(0)
        .stdout(predicates::str::contains("Allow"));
    Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "append",
            ledger.to_str().unwrap(),
            c3_path.to_str().unwrap(),
        ])
        .assert()
        .success();

    // 5. `dream` on 3 Round-1 records enters `cold_start` mode with `fixed` policy (no bogus p=1.0 fit).
    let dream_out = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args(["dream", ledger.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(dream_out.status.success());
    let dream_json: Value = serde_json::from_slice(&dream_out.stdout).unwrap();
    assert_eq!(dream_json["validation_mode"], "cold_start");
    assert_eq!(dream_json["selected_policy"]["name"], "fixed");
    assert_eq!(
        dream_json["next_round_plans"][0]["mode"],
        "cold_start_calibrate"
    );
    assert_eq!(
        dream_json["next_round_plans"][0]["confidence_tier"],
        "cold_start_protocol"
    );

    // 6. `init --calibrate-baseline 4` on an active workspace produces noise.json in one command.
    let ws_dir = tempdir().unwrap();
    let ws = ws_dir.path();
    fs::create_dir_all(ws.join("scripts")).unwrap();
    let bench = ws.join("scripts/bench.sh");
    fs::write(
        &bench,
        "#!/bin/sh\ncase \"$DREAM_RSI_SEED\" in s0) echo 0.1;; s1) echo -0.2;; s2) echo 0.2;; *) echo -0.1;; esac\n",
    )
    .unwrap();
    make_executable(&bench);
    let init_cal = Command::cargo_bin("dream-rsi")
        .unwrap()
        .args([
            "init",
            "--dir",
            ws.to_str().unwrap(),
            "--task",
            "cal-ws",
            "--no-git",
            "--evaluator-cmd",
            "{sealed_evaluator} {seed}",
            "--evaluator-entrypoint",
            "scripts/bench.sh",
            "--calibrate-baseline",
            "4",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        init_cal.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&init_cal.stderr)
    );
    let cal_json: Value = serde_json::from_slice(&init_cal.stdout).unwrap();
    assert_eq!(cal_json["baseline_calibration"]["samples"], 4);
    assert!(ws.join(".dream-rsi/noise.json").is_file());
}
