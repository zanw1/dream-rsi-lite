use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{stdin, stdout, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::str::FromStr;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};

use dream_rsi_lite::archive::{
    allocate_parents, NicheArchive, ParentSelectionReport, SndrDiagnostic,
};
use dream_rsi_lite::audit::audit_with_expected_round;
use dream_rsi_lite::backfill::extract_backfill_drafts;
use dream_rsi_lite::backtest::{run_backtest, BacktestConfig, BacktestReport};
use dream_rsi_lite::brief::{
    build_brief, build_scoped_brief, render_markdown, BriefOptions, ScopedBriefOptions,
};
use dream_rsi_lite::cas::append_record_locked;
use dream_rsi_lite::chain::{stamp_chain, verify_chain, ChainStatus};
use dream_rsi_lite::cost::CostConfig;
use dream_rsi_lite::crossover::{discover_crossovers, CrossoverMode, CrossoverReport};
use dream_rsi_lite::dedup::analyze_dedup;
use dream_rsi_lite::diff_sketch::extract_diff_sketch;
use dream_rsi_lite::dream::{run_dream, DreamConfig, DreamReport};
use dream_rsi_lite::drift::{analyze_drift, DriftReport, DriftStatus};
use dream_rsi_lite::harness::{
    calibrate_baseline_noise, checkout_candidate, eval_workspace, init_workspace, next_assignment,
    run_round, BaselineCalibrationReport, CheckoutReport, DriverKind, EvalReceipt, EvalRequest,
    HarnessConfig, InitReport, InitTarget, RunRoundOptions, RunRoundReport, TokenUsage,
};
use dream_rsi_lite::hook::{evaluate_hook_payload, HookDialect};
use dream_rsi_lite::intake::{
    decide_admission, AdmissionDecision, AdmissionPolicy, AdmissionStatus, CandidateIntake,
};
use dream_rsi_lite::load_ledger;
use dream_rsi_lite::mcp::serve_mcp_stdio;
use dream_rsi_lite::model::{
    parse_json_with_field_diagnostics, parse_ledger_record_json, validate_parent_links, DiffSketch,
    LedgerRecord, Origin,
};
use dream_rsi_lite::replay::{replay_all, PolicyReport, ReplayConfig};
use dream_rsi_lite::stats::{
    calibrate_noise, estimate_proxy_noise_from_repeated_signatures,
    estimate_proxy_noise_from_task_distribution, NoiseModel,
};
use dream_rsi_lite::triage::{analyze_triage, TriageReport};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum TemplateProfile {
    Minimal,
    Recommended,
    Intake,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum HookDialectArg {
    Auto,
    Claude,
    Gemini,
    Antigravity,
}

impl From<HookDialectArg> for HookDialect {
    fn from(value: HookDialectArg) -> Self {
        match value {
            HookDialectArg::Auto => HookDialect::Auto,
            HookDialectArg::Claude => HookDialect::Claude,
            HookDialectArg::Gemini => HookDialect::Gemini,
            HookDialectArg::Antigravity => HookDialect::Antigravity,
        }
    }
}

#[derive(Serialize)]
struct SelectParentsJson<'a> {
    #[serde(flatten)]
    selection: &'a ParentSelectionReport,
    min_gain: f64,
    archive: &'a NicheArchive,
}

#[derive(Debug, Parser)]
#[command(
    name = "dream-rsi",
    version,
    about = "Audit, deduplicate, calibrate, and replay single-task exploration histories"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Convert legacy v1 JSONL into canonical v2 JSONL.
    Import {
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Append one fully evaluated canonical record with a hash-chain position.
    Append {
        input: PathBuf,
        record: PathBuf,
        #[arg(long)]
        actor: Option<String>,
        #[arg(long)]
        recorded_at: Option<String>,
    },
    /// Report missing values, gaps, lineage, freshness, and label coverage.
    Audit {
        input: PathBuf,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long)]
        expected_latest_round: Option<u32>,
        #[arg(long)]
        json: bool,
    },
    /// Print minimal, recommended, or intake JSON record templates.
    Template {
        #[arg(long, value_enum, default_value_t = TemplateProfile::Minimal)]
        profile: TemplateProfile,
        #[arg(long, default_value = "my-task")]
        task: String,
        #[arg(long, default_value = "world-day-1")]
        world_id: String,
        #[arg(long, default_value_t = 1)]
        round: u32,
        #[arg(long)]
        name: Option<String>,
        #[arg(long)]
        sig: Option<String>,
    },
    /// Extract unrecorded REPORT.md rounds into draft canonical v2 JSONL.
    Backfill {
        report_dir: PathBuf,
        #[arg(long)]
        task: String,
        #[arg(long, default_value = "backfill-world")]
        world_id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
        #[arg(long)]
        from_round: Option<u32>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Check canonical invariants and parent links.
    Validate { input: PathBuf },
    /// Group exact and high-similarity mechanism signatures.
    Dedup {
        input: PathBuf,
        #[arg(long, default_value_t = 0.7)]
        threshold: f64,
        #[arg(long)]
        json: bool,
    },
    /// Render a bounded factual state packet for an exploration agent.
    Brief {
        input: PathBuf,
        #[arg(long)]
        task: Option<String>,
        #[arg(long, default_value_t = 12)]
        max_families: usize,
        #[arg(long, default_value_t = 8)]
        max_retired: usize,
        #[arg(long, default_value_t = 120)]
        max_retired_signatures: usize,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long, default_value_t = 12_000)]
        max_bytes: usize,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        parent: Option<String>,
        #[arg(long)]
        role: Option<String>,
        #[arg(long)]
        inspiration: Option<String>,
        #[arg(long)]
        anti_anchor: bool,
        #[arg(long)]
        json: bool,
    },
    /// Classify candidates into deterministic post-evaluation noise-band actions.
    Triage {
        input: PathBuf,
        #[arg(long)]
        task: Option<String>,
        #[arg(long)]
        candidate_id: Option<String>,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Search parametric exploration policies offline and plan the next round.
    Dream {
        input: PathBuf,
        #[arg(long)]
        task: Option<String>,
        #[arg(long, default_value_t = 0.7)]
        train_fraction: f64,
        #[arg(long, default_value_t = 100)]
        permutations: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long, default_value_t = 0.05)]
        parallelism_penalty: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long, default_value_t = 5)]
        fallback_width: usize,
        #[arg(long, default_value_t = 8)]
        hard_max_width: usize,
        #[arg(long, default_value_t = 5)]
        protocol_widen_min: usize,
        #[arg(long)]
        cost_config: Option<PathBuf>,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Show one candidate with its parent, evaluations, and direct children.
    Show {
        input: PathBuf,
        #[arg(long)]
        candidate_id: String,
        #[arg(long)]
        json: bool,
    },
    /// Enforce the pre-execution schema, lineage, and duplicate gate.
    Admit {
        input: PathBuf,
        candidate: PathBuf,
        #[arg(long)]
        diff: Option<PathBuf>,
        #[arg(long, default_value_t = 0.65)]
        near_threshold: f64,
        #[arg(long)]
        strict_near: bool,
        #[arg(long)]
        quiet: bool,
        #[arg(long)]
        json: bool,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Calibrate repeat-measurement noise from one candidate's deltas.
    Calibrate {
        input: PathBuf,
        #[arg(long)]
        candidate_id: Option<String>,
        #[arg(long)]
        task: Option<String>,
        #[arg(long)]
        fallback_repeated_probes: bool,
        #[arg(long)]
        fallback_task_band: bool,
        #[arg(short, long)]
        output: Option<PathBuf>,
    },
    /// Replay fixed and adaptive prefix-only policies.
    Replay {
        input: PathBuf,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long, default_value_t = 0.05)]
        parallelism_penalty: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long)]
        cost_config: Option<PathBuf>,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Run chronological holdout selection and permutation negative controls.
    Backtest {
        input: PathBuf,
        #[arg(long, default_value_t = 0.7)]
        train_fraction: f64,
        #[arg(long, default_value_t = 100)]
        permutations: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 8)]
        workers: usize,
        #[arg(long, default_value_t = 0.05)]
        parallelism_penalty: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long)]
        cost_config: Option<PathBuf>,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Detect repeated-measurement drift and recommend a new world version.
    Drift {
        input: PathBuf,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        strict: bool,
        #[arg(long)]
        json: bool,
    },
    /// Discover structurally orthogonal mechanical splice vs conditional dispatch crossover pairs.
    Crossover {
        input: PathBuf,
        #[arg(long)]
        task: Option<String>,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 5)]
        top: usize,
        #[arg(long)]
        patches_dir: Option<PathBuf>,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Build a zero-embedding Niche-Elites archive and allocate parent/role slots.
    SelectParents {
        input: PathBuf,
        #[arg(long)]
        task: String,
        #[arg(long)]
        world_id: Option<String>,
        #[arg(long, default_value_t = 4)]
        workers: usize,
        #[arg(long)]
        niches: Option<usize>,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        noise_model: Option<PathBuf>,
        #[arg(long)]
        json: bool,
    },
    /// Initialize a standalone or multi-agent Dream-RSI workspace (or a standalone empty ledger via `--ledger`).
    Init {
        #[arg(long, default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        task: Option<String>,
        #[arg(long, default_value = "world-day-1")]
        world_id: String,
        #[arg(long)]
        ledger: Option<PathBuf>,
        #[arg(long)]
        evaluator_cmd: Option<String>,
        #[arg(long)]
        evaluator_entrypoint: Option<String>,
        #[arg(long)]
        build_cmd: Option<String>,
        #[arg(long, default_value = "s0,s1,s2,s3")]
        seeds: String,
        #[arg(long)]
        protected: Option<String>,
        #[arg(long, default_value_t = 3.0)]
        min_gain: f64,
        #[arg(long, default_value_t = 2)]
        max_confirmations: usize,
        #[arg(long, default_value = "maximize")]
        direction: String,
        #[arg(long, default_value_t = 0)]
        calibrate_baseline: usize,
        #[arg(long)]
        no_git: bool,
        #[arg(long, default_value = "standalone")]
        targets: String,
        #[arg(long)]
        json: bool,
    },
    /// Select the next parent/role slot and render a bounded (<4 KB) anti-anchored brief.
    Next {
        #[arg(long, default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long)]
        checkout: bool,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Materialize a historical candidate (or baseline) into the workspace.
    Checkout {
        candidate_id: String,
        #[arg(long, default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        force: bool,
        #[arg(long)]
        json: bool,
    },
    /// Execute transactional anti-tamper check, diff-gate admission, AB-BA evaluation, and atomic commit.
    Eval {
        #[arg(long, default_value = ".")]
        dir: PathBuf,
        #[arg(long)]
        name: String,
        #[arg(long)]
        sig: Option<String>,
        #[arg(long)]
        op: Option<String>,
        #[arg(long)]
        point: Option<String>,
        #[arg(long)]
        desc: Option<String>,
        #[arg(long, default_value = "new")]
        origin: String,
        #[arg(long)]
        parent: Option<String>,
        #[arg(long)]
        family: Option<String>,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long, default_value_t = 0.65)]
        near_threshold: f64,
        #[arg(long)]
        strict_near: bool,
        #[arg(long)]
        allow_review: bool,
        #[arg(long)]
        lease_token: Option<String>,
        #[arg(long)]
        usage_tokens: Option<String>,
        #[arg(long)]
        actor: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Supervise parallel isolated worker worktrees for one exploration round.
    RunRound {
        #[arg(long, default_value = ".")]
        dir: PathBuf,
        #[arg(long, default_value_t = 2)]
        workers: usize,
        #[arg(long)]
        cmd: Option<String>,
        #[arg(long, default_value = "standalone")]
        driver: String,
        #[arg(long)]
        round: Option<u32>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
    /// Serve the zero-dependency newline-delimited JSON-RPC 2.0 MCP server over stdio.
    Mcp {
        #[arg(long, default_value = ".")]
        dir: PathBuf,
    },
    /// Evaluate a coding-agent pre-tool hook JSON payload on stdin and emit dialect-native deny JSON.
    Hook {
        #[arg(long, value_enum, default_value_t = HookDialectArg::Auto)]
        dialect: HookDialectArg,
    },
}

fn main() {
    if let Err(error) = run(Cli::parse()) {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}

/// Dispatch one CLI command and propagate errors to the process exit code.
fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Import { input, output } => import_ledger(&input, &output),
        Command::Append {
            input,
            record,
            actor,
            recorded_at,
        } => append_record(&input, &record, actor.as_deref(), recorded_at.as_deref()),
        Command::Audit {
            input,
            min_gain,
            expected_latest_round,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let report = audit_with_expected_round(&records, min_gain, expected_latest_round);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_audit(&report);
            }
            Ok(())
        }
        Command::Template {
            profile,
            task,
            world_id,
            round,
            name,
            sig,
        } => {
            print_template(
                profile,
                &task,
                &world_id,
                round,
                name.as_deref(),
                sig.as_deref(),
            )?;
            Ok(())
        }
        Command::Backfill {
            report_dir,
            task,
            world_id,
            ledger,
            from_round,
            output,
            json,
        } => {
            let existing = match ledger.as_deref() {
                Some(path) => load_ledger(path)?,
                None => Vec::new(),
            };
            let report =
                extract_backfill_drafts(&report_dir, &task, &world_id, &existing, from_round)?;
            if let Some(out_path) = output {
                let mut file = BufWriter::new(
                    File::create(&out_path)
                        .with_context(|| format!("create {}", out_path.display()))?,
                );
                for record in &report.records {
                    serde_json::to_writer(&mut file, record)?;
                    file.write_all(b"\n")?;
                }
                file.flush()?;
                if !json {
                    println!(
                        "backfill: scanned={} skipped_existing_rounds={} extracted={} -> {}",
                        report.scanned_reports,
                        report.skipped_existing_rounds,
                        report.extracted_records,
                        out_path.display()
                    );
                }
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else if report.records.is_empty() || !report.warnings.is_empty() {
                for warning in &report.warnings {
                    println!("warning: {warning}");
                }
            }
            Ok(())
        }
        Command::Validate { input } => {
            let records = load_ledger(&input)?;
            validate_parent_links(&records)?;
            let chain = verify_chain(&records);
            if chain.status == ChainStatus::Invalid {
                bail!("hash chain is invalid: {}", chain.errors.join("; "));
            }
            println!(
                "valid: {} records, chain={:?}, tip={}",
                records.len(),
                chain.status,
                chain.tip.as_deref().unwrap_or("-")
            );
            Ok(())
        }
        Command::Dedup {
            input,
            threshold,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let report = analyze_dedup(&records, threshold);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_dedup(&report);
            }
            Ok(())
        }
        Command::Brief {
            input,
            task,
            max_families,
            max_retired,
            max_retired_signatures,
            min_gain,
            max_confirmations,
            max_bytes,
            noise_model,
            parent,
            role,
            inspiration,
            anti_anchor,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let base = BriefOptions {
                task_filter: task.as_deref(),
                max_families,
                max_retired,
                max_retired_signatures,
                min_gain,
                max_confirmations,
                noise: noise.as_ref(),
            };
            let use_scoped =
                parent.is_some() || role.is_some() || inspiration.is_some() || anti_anchor;
            let brief = if use_scoped {
                let parsed_role = role.as_deref().map(parse_role_or_origin).transpose()?;
                build_scoped_brief(
                    &records,
                    &ScopedBriefOptions {
                        base,
                        parent_id: parent.as_deref(),
                        role: parsed_role,
                        inspiration_id: inspiration.as_deref(),
                        anti_anchor: true,
                    },
                )
            } else {
                build_brief(&records, &base)
            };
            if json {
                println!("{}", serde_json::to_string_pretty(&brief)?);
            } else if max_bytes > 0 {
                println!(
                    "{}",
                    bound_markdown(&render_markdown(&brief), max_bytes.saturating_sub(1))
                );
            }
            Ok(())
        }
        Command::Triage {
            input,
            task,
            candidate_id,
            min_gain,
            max_confirmations,
            noise_model,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let report = analyze_triage(
                &records,
                task.as_deref(),
                candidate_id.as_deref(),
                min_gain,
                max_confirmations,
                noise.as_ref(),
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_triage(&report);
            }
            Ok(())
        }
        Command::Dream {
            input,
            task,
            train_fraction,
            permutations,
            seed,
            min_gain,
            workers,
            parallelism_penalty,
            max_confirmations,
            fallback_width,
            hard_max_width,
            protocol_widen_min,
            cost_config,
            noise_model,
            output,
            json,
        } => {
            let records = load_and_require_parent_links(&input, true)?;
            let replay = build_replay_config(
                min_gain,
                workers,
                parallelism_penalty,
                max_confirmations,
                cost_config.as_deref(),
                noise_model.as_deref(),
            )?;
            validate_cost_completeness(&records, replay.cost_config.as_ref())?;
            let report = run_dream(
                &records,
                task.as_deref(),
                &replay,
                &DreamConfig {
                    train_fraction,
                    permutations,
                    seed,
                    fallback_width,
                    hard_max_width,
                    protocol_widen_min,
                },
            );
            let serialized = serde_json::to_string_pretty(&report)?;
            if let Some(path) = output {
                fs::write(&path, format!("{serialized}\n"))
                    .with_context(|| format!("write dream report {}", path.display()))?;
            }
            if json {
                println!("{serialized}");
            } else {
                print_dream(&report);
            }
            Ok(())
        }
        Command::Show {
            input,
            candidate_id,
            json,
        } => {
            let records = load_ledger(&input)?;
            let candidate = records
                .iter()
                .find(|record| record.candidate_id == candidate_id)
                .with_context(|| format!("candidate `{candidate_id}` not found"))?;
            let parent = candidate.parent_id.as_deref().and_then(|parent_id| {
                records
                    .iter()
                    .find(|record| record.candidate_id == parent_id)
            });
            let children: Vec<_> = records
                .iter()
                .filter(|record| record.parent_id.as_deref() == Some(candidate_id.as_str()))
                .collect();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "candidate": candidate,
                        "parent": parent,
                        "children": children,
                    }))?
                );
            } else {
                print_candidate(candidate, parent, &children);
            }
            Ok(())
        }
        Command::Admit {
            input,
            candidate,
            diff,
            near_threshold,
            strict_near,
            quiet,
            json,
            output,
        } => {
            let records = load_and_require_parent_links(&input, true)?;
            let raw = fs::read_to_string(&candidate)
                .with_context(|| format!("read candidate {}", candidate.display()))?;
            let mut intake: CandidateIntake =
                parse_json_with_field_diagnostics(&raw, "candidate intake")
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("parse candidate {}", candidate.display()))?;
            if let Some(diff_path) = diff.as_deref() {
                let patch = fs::read_to_string(diff_path)
                    .with_context(|| format!("read diff {}", diff_path.display()))?;
                let sketch = extract_diff_sketch(&patch, intake.artifact_hash.as_deref());
                let patch_sha = sketch.patch_sha256.clone();
                intake.diff_sketch = Some(sketch);
                if intake.artifact_hash.is_none() {
                    intake.artifact_hash = Some(format!("sha256:{patch_sha}"));
                }
            }
            let decision = decide_admission(
                &records,
                &intake,
                &AdmissionPolicy {
                    near_threshold,
                    strict_near,
                },
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&decision)?);
            } else {
                print_admission(&decision, intake.diff_sketch.as_ref(), quiet);
            }
            if let Some(path) = output {
                fs::write(
                    &path,
                    format!("{}\n", serde_json::to_string_pretty(&decision)?),
                )
                .with_context(|| format!("write admission decision {}", path.display()))?;
            }
            stdout().flush()?;
            match decision.status {
                AdmissionStatus::Allow => Ok(()),
                AdmissionStatus::Review => std::process::exit(3),
                AdmissionStatus::Reject => std::process::exit(2),
            }
        }
        Command::Calibrate {
            input,
            candidate_id,
            task,
            fallback_repeated_probes,
            fallback_task_band,
            output,
        } => calibrate_command(
            &input,
            candidate_id.as_deref(),
            task.as_deref(),
            fallback_repeated_probes,
            fallback_task_band,
            output.as_deref(),
        ),
        Command::Replay {
            input,
            min_gain,
            workers,
            parallelism_penalty,
            max_confirmations,
            cost_config,
            noise_model,
            json,
        } => {
            let records = load_and_require_parent_links(&input, true)?;
            let config = build_replay_config(
                min_gain,
                workers,
                parallelism_penalty,
                max_confirmations,
                cost_config.as_deref(),
                noise_model.as_deref(),
            )?;
            validate_cost_completeness(&records, config.cost_config.as_ref())?;
            let report = replay_all(&records, &config);
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_replay(&report);
            }
            Ok(())
        }
        Command::Backtest {
            input,
            train_fraction,
            permutations,
            seed,
            min_gain,
            workers,
            parallelism_penalty,
            max_confirmations,
            cost_config,
            noise_model,
            json,
        } => {
            let records = load_and_require_parent_links(&input, true)?;
            let replay = build_replay_config(
                min_gain,
                workers,
                parallelism_penalty,
                max_confirmations,
                cost_config.as_deref(),
                noise_model.as_deref(),
            )?;
            validate_cost_completeness(&records, replay.cost_config.as_ref())?;
            let report = run_backtest(
                &records,
                &replay,
                &BacktestConfig {
                    train_fraction,
                    permutations,
                    seed,
                },
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_backtest(&report);
            }
            Ok(())
        }
        Command::Drift {
            input,
            noise_model,
            strict,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let report = analyze_drift(&records, noise.as_ref());
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_drift(&report);
            }
            if strict
                && !report.groups.iter().any(|group| {
                    matches!(
                        group.status,
                        DriftStatus::Stable
                            | DriftStatus::DriftDetected
                            | DriftStatus::TransientSpike
                    )
                })
            {
                std::process::exit(1);
            }
            Ok(())
        }
        Command::Crossover {
            input,
            task,
            min_gain,
            top,
            patches_dir,
            noise_model,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let patches = match patches_dir.as_deref() {
                Some(dir) => load_patches_dir(dir, &records)?,
                None => BTreeMap::new(),
            };
            let report = discover_crossovers(
                &records,
                &patches,
                task.as_deref(),
                min_gain,
                noise.as_ref(),
                top.max(1),
            );
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_crossover(&report);
            }
            Ok(())
        }
        Command::SelectParents {
            input,
            task,
            world_id,
            workers,
            niches,
            min_gain,
            round,
            seed,
            noise_model,
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let archive =
                NicheArchive::build(&records, &task, world_id.as_deref(), niches, noise.as_ref());
            let resolved_round = round.unwrap_or_else(|| {
                records
                    .iter()
                    .filter(|r| {
                        r.task_id == task && world_id.as_deref().is_none_or(|w| r.world_id == w)
                    })
                    .map(|r| r.round)
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1)
                    .max(1)
            });
            let selection = allocate_parents(
                &archive,
                &records,
                workers.max(1),
                resolved_round,
                seed,
                noise.as_ref(),
            );
            if json {
                let payload = SelectParentsJson {
                    selection: &selection,
                    min_gain,
                    archive: &archive,
                };
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                print_select_parents(&archive, &selection, min_gain);
            }
            Ok(())
        }
        Command::Init {
            dir,
            task,
            world_id,
            ledger,
            evaluator_cmd,
            evaluator_entrypoint,
            build_cmd,
            seeds,
            protected,
            min_gain,
            max_confirmations,
            direction,
            calibrate_baseline,
            no_git,
            targets,
            json,
        } => {
            let has_eval = evaluator_cmd
                .as_deref()
                .map(str::trim)
                .is_some_and(|s| !s.is_empty())
                || evaluator_entrypoint
                    .as_deref()
                    .map(str::trim)
                    .is_some_and(|s| !s.is_empty());

            if let Some(ledger_path) = ledger.as_deref().filter(|_| !has_eval) {
                let resolved_task = task
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        ledger_path
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .filter(|s| !s.is_empty())
                            .unwrap_or("my-task")
                            .to_string()
                    });
                if let Some(parent) = ledger_path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).with_context(|| {
                            format!("create ledger parent dir {}", parent.display())
                        })?;
                    }
                }
                let created = if !ledger_path.exists() {
                    File::create(ledger_path)
                        .with_context(|| format!("create ledger {}", ledger_path.display()))?;
                    true
                } else {
                    false
                };
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "mode": "ledger_only",
                            "task_id": resolved_task,
                            "world_id": world_id,
                            "ledger_path": ledger_path,
                            "created": created,
                        }))?
                    );
                } else {
                    println!(
                        "initialized standalone ledger: {} (created={created})",
                        ledger_path.display()
                    );
                    println!("cold-start next steps:");
                    println!(
                        "  1. dream-rsi template --profile minimal --task {resolved_task} --world-id {world_id} --round 1 --name <mech> > cand.json"
                    );
                    println!("  2. dream-rsi admit {} cand.json", ledger_path.display());
                    println!("  3. dream-rsi append {} cand.json", ledger_path.display());
                    println!(
                        "  4. repeat baseline >=3x and run: dream-rsi calibrate {} --output noise.json",
                        ledger_path.display()
                    );
                }
                return Ok(());
            }

            let task = task
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "--task <task_id> is required for workspace init (or pass --ledger <path> for standalone ledger-only cold start)"
                    )
                })?;

            let resolved_eval_cmd = match evaluator_cmd
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                Some(cmd) => cmd.to_string(),
                None => {
                    if evaluator_entrypoint
                        .as_deref()
                        .map(str::trim)
                        .is_some_and(|s| !s.is_empty())
                    {
                        "{sealed_evaluator}".to_string()
                    } else {
                        bail!(
                            "--evaluator-cmd is required for workspace init (or pass --evaluator-entrypoint <relpath>, or --ledger <path> for standalone ledger-only cold start)"
                        );
                    }
                }
            };
            let parsed_seeds: Vec<String> = seeds
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            let parsed_protected: Vec<String> = protected
                .as_deref()
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect()
                })
                .unwrap_or_default();
            let mut parsed_targets = Vec::new();
            for item in targets.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                parsed_targets.push(InitTarget::from_str(item)?);
            }
            if parsed_targets.is_empty() {
                parsed_targets.push(InitTarget::Standalone);
            }
            let cfg = HarnessConfig {
                task_id: task,
                world_id,
                direction,
                min_gain,
                max_confirmations,
                build_cmd,
                evaluator_cmd: resolved_eval_cmd,
                evaluator_entrypoint,
                seeds: parsed_seeds,
                protected_paths: parsed_protected,
                no_git,
                ..HarnessConfig::default()
            };
            let report = init_workspace(&dir, cfg, &parsed_targets)?;
            let calibration: Option<BaselineCalibrationReport> = if calibrate_baseline > 0 {
                Some(calibrate_baseline_noise(&dir, calibrate_baseline)?)
            } else {
                None
            };
            if json {
                if let Some(cal) = calibration {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&json!({
                            "workspace_root": report.workspace_root,
                            "state_dir": report.state_dir,
                            "config_path": report.config_path,
                            "ledger_path": report.ledger_path,
                            "no_git": report.no_git,
                            "sealed_files": report.sealed_files,
                            "baseline_snapshot_files": report.baseline_snapshot_files,
                            "targets_applied": report.targets_applied,
                            "files_written": report.files_written,
                            "notes": report.notes,
                            "baseline_calibration": cal,
                        }))?
                    );
                } else {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                }
            } else {
                print_init_report(&report);
                if let Some(cal) = calibration {
                    println!(
                        "baseline_calibration: {} samples, stdev={:.4}, noise_band={:.4} -> {}",
                        cal.samples,
                        cal.noise_model.stdev,
                        cal.noise_model.noise_band,
                        cal.noise_model_path.display()
                    );
                }
            }
            Ok(())
        }
        Command::Next {
            dir,
            round,
            checkout,
            seed,
            json,
        } => {
            let report = next_assignment(&dir, round, checkout, seed)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", report.brief_markdown);
            }
            Ok(())
        }
        Command::Checkout {
            candidate_id,
            dir,
            force,
            json,
        } => {
            let report = checkout_candidate(&dir, &candidate_id, force)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_checkout_report(&report);
            }
            Ok(())
        }
        Command::Eval {
            dir,
            name,
            sig,
            op,
            point,
            desc,
            origin,
            parent,
            family,
            round,
            near_threshold,
            strict_near,
            allow_review,
            lease_token,
            usage_tokens,
            actor,
            json,
        } => {
            let parsed_origin = parse_role_or_origin(&origin)?;
            let parsed_usage = usage_tokens
                .as_deref()
                .map(parse_usage_tokens)
                .transpose()?;
            let resolved_lease = lease_token.or_else(|| {
                std::env::var("DREAM_RSI_LEASE_TOKEN")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
            let req = EvalRequest {
                name,
                signature: sig,
                description: desc,
                core_operator: op,
                intervention_point: point,
                origin: parsed_origin,
                parent_id: parent,
                route_family_id: family,
                round,
                actor,
                lease_token: resolved_lease,
                near_threshold,
                strict_near,
                allow_review,
                usage: parsed_usage,
                ..EvalRequest::default()
            };
            let receipt = eval_workspace(&dir, req, None, None)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&receipt)?);
            } else {
                print_eval_receipt(&receipt);
            }
            stdout().flush()?;
            if receipt.exit_code != 0 {
                std::process::exit(receipt.exit_code);
            }
            Ok(())
        }
        Command::RunRound {
            dir,
            workers,
            cmd,
            driver,
            round,
            seed,
            json,
        } => {
            let opts = RunRoundOptions {
                workers: workers.max(1),
                round,
                seed,
                driver: DriverKind::from_str(&driver)?,
                cmd,
                ..RunRoundOptions::default()
            };
            let report = run_round(&dir, opts)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print_run_round(&report);
            }
            Ok(())
        }
        Command::Mcp { dir } => serve_mcp_stdio(&dir),
        Command::Hook { dialect } => {
            let mut raw = String::new();
            stdin()
                .read_to_string(&mut raw)
                .context("read hook payload from stdin")?;
            let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
            let outcome = evaluate_hook_payload(&raw, dialect.into(), &cwd);
            if !outcome.stdout_json.is_empty() {
                println!("{}", outcome.stdout_json);
                stdout().flush()?;
            }
            if outcome.exit_code != 0 {
                std::process::exit(outcome.exit_code);
            }
            Ok(())
        }
    }
}

/// Load records and optionally enforce parent-link invariants.
fn load_and_require_parent_links(
    path: &Path,
    strict_parents: bool,
) -> Result<Vec<dream_rsi_lite::model::LedgerRecord>> {
    let records = load_ledger(path)?;
    let parent_result = validate_parent_links(&records);
    if strict_parents {
        parent_result?;
    }
    Ok(records)
}

/// Convert auto-detected legacy/canonical input into canonical JSONL.
fn import_ledger(input: &Path, output: &Path) -> Result<()> {
    let records = stamp_chain(&load_ledger(input)?)?;
    validate_parent_links(&records)?;
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create output directory {}", parent.display()))?;
    }
    let file = File::create(output).with_context(|| format!("create {}", output.display()))?;
    let mut writer = BufWriter::new(file);
    for record in &records {
        serde_json::to_writer(&mut writer, record)?;
        writer.write_all(b"\n")?;
    }
    writer.flush()?;
    println!("imported {} records -> {}", records.len(), output.display());
    Ok(())
}

/// Append one evaluated canonical record atomically under an exclusive file lock.
fn append_record(
    ledger: &Path,
    record_path: &Path,
    actor: Option<&str>,
    recorded_at: Option<&str>,
) -> Result<()> {
    let raw = fs::read_to_string(record_path)
        .with_context(|| format!("read record {}", record_path.display()))?;
    let mut record = parse_ledger_record_json(&raw)
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("parse record {}", record_path.display()))?;
    if record.actor.is_none() {
        record.actor = actor.map(ToOwned::to_owned);
    }
    if record.recorded_at.is_none() {
        record.recorded_at = recorded_at.map(ToOwned::to_owned);
    }
    append_record_locked(ledger, None, &mut record)?;
    println!(
        "appended {} at seq {} -> {}",
        record.candidate_id,
        record.seq.unwrap_or_default(),
        ledger.display()
    );
    Ok(())
}

/// Parse a reusable noise model artifact.
fn load_noise_model(path: &Path) -> Result<NoiseModel> {
    let file = File::open(path).with_context(|| format!("open noise model {}", path.display()))?;
    serde_json::from_reader(file).with_context(|| format!("parse noise model {}", path.display()))
}

/// Parse and validate a replay cost weighting configuration.
fn load_cost_config(path: &Path) -> Result<CostConfig> {
    let file = File::open(path).with_context(|| format!("open cost config {}", path.display()))?;
    let config: CostConfig = serde_json::from_reader(file)
        .with_context(|| format!("parse cost config {}", path.display()))?;
    config
        .validate()
        .map_err(anyhow::Error::msg)
        .with_context(|| format!("validate cost config {}", path.display()))?;
    Ok(config)
}

/// Build the shared replay configuration used by replay and backtest.
fn build_replay_config(
    min_gain: f64,
    workers: usize,
    parallelism_penalty: f64,
    max_confirmations: usize,
    cost_config: Option<&Path>,
    noise_model: Option<&Path>,
) -> Result<ReplayConfig> {
    let noise = noise_model.map(load_noise_model).transpose()?;
    let cost_config = cost_config.map(load_cost_config).transpose()?;
    Ok(ReplayConfig {
        min_gain,
        workers: workers.max(1),
        parallelism_penalty,
        max_confirmations_per_candidate: max_confirmations,
        cost_config,
        noise,
        ..ReplayConfig::default()
    })
}

/// Enforce complete cost vectors when the selected price table requires them.
fn validate_cost_completeness(
    records: &[dream_rsi_lite::model::LedgerRecord],
    cost: Option<&CostConfig>,
) -> Result<()> {
    let Some(cost) = cost else {
        return Ok(());
    };
    if !cost.require_complete_usage {
        return Ok(());
    }
    let mut examples = Vec::new();
    for evaluation in records.iter().flat_map(|record| record.evaluations.iter()) {
        let missing = cost.missing_weighted_components(evaluation);
        if !missing.is_empty() && examples.len() < 5 {
            examples.push(format!("{}:{}", evaluation.id, missing.join("+")));
        }
    }
    if !examples.is_empty() {
        bail!(
            "cost config requires complete usage; missing components: {}",
            examples.join(", ")
        );
    }
    Ok(())
}

/// Calibrate and optionally persist noise from paired replicates or an
/// explicitly requested low-confidence proxy fallback.
fn calibrate_command(
    input: &Path,
    candidate_id: Option<&str>,
    task: Option<&str>,
    fallback_repeated_probes: bool,
    fallback_task_band: bool,
    output: Option<&Path>,
) -> Result<()> {
    let records = load_ledger(input)?;
    if records.is_empty() {
        bail!("ledger is empty; cannot calibrate noise");
    }
    let model = if let Some(id) = candidate_id {
        let selected = records
            .iter()
            .find(|record| record.candidate_id == id)
            .with_context(|| format!("candidate `{id}` not found"))?;
        let samples = selected.deltas();
        if samples.len() < 2 {
            bail!(
                "candidate `{}` has {} numeric deltas; at least 2 paired evaluations of the same candidate are required. Re-run the baseline/champion with paired seeds and append them as evaluations[] on `{}`.",
                selected.candidate_id,
                samples.len(),
                selected.candidate_id
            );
        }
        let mut calibrated = calibrate_noise(&samples)?;
        calibrated.source_task_id = Some(selected.task_id.clone());
        calibrated.source_world_id = Some(selected.world_id.clone());
        calibrated.source_candidate_id = Some(selected.candidate_id.clone());
        calibrated
    } else if fallback_repeated_probes {
        estimate_proxy_noise_from_repeated_signatures(&records, task)?
    } else if fallback_task_band {
        let target_task = match task {
            Some(t) => t.to_string(),
            None => {
                let mut tasks: Vec<&str> = records
                    .iter()
                    .map(|record| record.task_id.as_str())
                    .collect();
                tasks.sort_unstable();
                tasks.dedup();
                if tasks.len() == 1 {
                    tasks[0].to_string()
                } else {
                    bail!(
                        "--fallback-task-band requires --task when ledger contains {} tasks ({})",
                        tasks.len(),
                        tasks.join(", ")
                    );
                }
            }
        };
        estimate_proxy_noise_from_task_distribution(&records, &target_task)?
    } else {
        let total_replicates = records
            .iter()
            .filter(|record| record.deltas().len() >= 2)
            .count();
        if total_replicates == 0 {
            bail!(
                "no candidate in this ledger has >= 2 numeric evaluations (candidates_with_replicates=0, total={}).\n\
                 How to calibrate:\n\
                 1. Recommended: run the same baseline/champion code >= 4 times with paired seeds and record them in evaluations[] under one candidate_id, then run `dream-rsi calibrate <ledger> --candidate-id <id> -o noise.json`.\n\
                 2. Provisional fallback (low confidence): pass `--fallback-repeated-probes` (pairwise diff of non-placeholder repeated signatures) or `--fallback-task-band --task <task>` (MAD of central delta distribution).",
                records.len()
            );
        }
        let selected = records
            .iter()
            .filter(|record| task.is_none_or(|t| record.task_id == t))
            .max_by_key(|record| record.deltas().len())
            .context("no candidates matched --task filter")?;
        let samples = selected.deltas();
        if samples.len() < 2 {
            bail!(
                "filtered task has no candidate with >= 2 numeric deltas (best candidate `{}` has {}). Add paired replicates or pass `--fallback-repeated-probes` / `--fallback-task-band`.",
                selected.candidate_id,
                samples.len()
            );
        }
        let mut calibrated = calibrate_noise(&samples)?;
        calibrated.source_task_id = Some(selected.task_id.clone());
        calibrated.source_world_id = Some(selected.world_id.clone());
        calibrated.source_candidate_id = Some(selected.candidate_id.clone());
        calibrated
    };

    let payload = serde_json::to_string_pretty(&model)?;
    if let Some(path) = output {
        fs::write(path, format!("{payload}\n"))
            .with_context(|| format!("write noise model {}", path.display()))?;
        println!(
            "calibrated {} samples (method={}, tier={}) -> {}",
            model.n,
            model.calibration_method,
            model.confidence_tier,
            path.display()
        );
    } else {
        println!("{payload}");
    }
    Ok(())
}

/// Emit a copy-pasteable JSON template for append or admit.
fn print_template(
    profile: TemplateProfile,
    task: &str,
    world_id: &str,
    round: u32,
    name: Option<&str>,
    sig: Option<&str>,
) -> Result<()> {
    let resolved_name = name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| format!("{task}-r{round}-probe"));
    let resolved_sig = sig
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| resolved_name.clone());
    let cand_id = format!("{task}-r{round}-{resolved_name}");

    let payload = match profile {
        TemplateProfile::Minimal => json!({
            "schema_version": 2,
            "candidate_id": cand_id,
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "name": resolved_name,
            "origin": "new",
            "mechanism": {
                "signature": resolved_sig,
                "provenance": "explicit"
            },
            "evaluations": [
                {
                    "id": format!("{cand_id}:e0"),
                    "delta": null
                }
            ],
            "fail_class": null
        }),
        TemplateProfile::Recommended => json!({
            "schema_version": 2,
            "candidate_id": cand_id,
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "day_index": 1,
            "ordinal": 0,
            "name": resolved_name,
            "parent_id": null,
            "route_family_id": format!("fam-{resolved_sig}"),
            "origin": "new",
            "artifact_hash": null,
            "mechanism": {
                "signature": resolved_sig,
                "description": null,
                "intervention_point": null,
                "causal_chain": null,
                "core_operator": null,
                "assumptions": [],
                "target_bottleneck": null,
                "tags": [],
                "provenance": "explicit"
            },
            "evaluations": [
                {
                    "id": format!("{cand_id}:e0"),
                    "metric_name": "gain_pct",
                    "seed": "s0",
                    "round": round,
                    "value": null,
                    "baseline_value": null,
                    "delta": 0.0,
                    "cost_units": 1.0,
                    "input_tokens": null,
                    "cache_read_input_tokens": null,
                    "output_tokens": null,
                    "eval_calls_billed": 1,
                    "wall_seconds": null,
                    "gpu_seconds": null
                }
            ],
            "submitted": false,
            "rejected": false,
            "fail_class": "weak_underexplored",
            "source": null
        }),
        TemplateProfile::Intake => json!({
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "ordinal": 0,
            "name": resolved_name,
            "parent_id": null,
            "route_family_id": format!("fam-{resolved_sig}"),
            "origin": "new",
            "artifact_hash": null,
            "mechanism": {
                "signature": resolved_sig,
                "description": null,
                "core_operator": null,
                "provenance": "explicit"
            }
        }),
    };
    println!("{}", serde_json::to_string_pretty(&payload)?);
    Ok(())
}

/// Print a human-readable audit summary.
fn print_audit(report: &dream_rsi_lite::audit::AuditReport) {
    println!(
        "hash chain:                {:?} (errors={}, tip={})",
        report.chain_status,
        report.chain_errors,
        report.chain_tip.as_deref().unwrap_or("-")
    );
    println!("candidates:                {}", report.candidates);
    println!(
        "tasks / worlds:            {} / {}",
        report.tasks, report.worlds
    );
    println!(
        "recorded / expected rounds: {} / {} ({} missing)",
        report.recorded_rounds, report.expected_rounds, report.missing_rounds
    );
    println!(
        "known / missing candidates: {} / {}",
        report.known_delta_candidates, report.missing_delta_candidates
    );
    println!("submitted candidates:      {}", report.submitted_candidates);
    println!(
        "candidate replicates:      {}",
        report.candidates_with_replicates
    );
    println!("linked parents:            {}", report.parent_linked);
    println!("explicit mechanisms:       {}", report.explicit_mechanisms);
    println!(
        "duplicate names / sigs:    {} / {}",
        report.duplicate_names, report.exact_signature_duplicates
    );
    if !report.task_freshness.is_empty() && report.task_freshness.len() <= 20 {
        println!("task freshness:");
        for tf in &report.task_freshness {
            let lag_str = tf
                .lag_behind_expected
                .map(|lag| format!(" lag={lag}"))
                .unwrap_or_default();
            println!(
                "  {:<18} rounds={}..{} n={} known={} sub={}{}",
                tf.task_id,
                tf.min_round,
                tf.max_round,
                tf.candidates,
                tf.known_deltas,
                tf.submitted_candidates,
                lag_str
            );
        }
    }
    if !report.warnings.is_empty() {
        println!("warnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

/// Print bounded exact (meaningful vs placeholder) and near-duplicate review results.
fn print_dedup(report: &dream_rsi_lite::dedup::DedupReport) {
    let meaningful: Vec<_> = report
        .exact_groups
        .iter()
        .filter(|group| !group.generic_placeholder)
        .collect();
    let placeholders: Vec<_> = report
        .exact_groups
        .iter()
        .filter(|group| group.generic_placeholder)
        .collect();
    println!(
        "exact signature groups (meaningful mechanisms): {}",
        meaningful.len()
    );
    for group in meaningful.iter().take(20) {
        println!(
            "  [{}] {} -> {} members",
            group.task_id,
            group.signature,
            group.members.len()
        );
    }
    println!(
        "generic placeholder groups (low-confidence legacy labels): {}",
        placeholders.len()
    );
    for group in placeholders.iter().take(15) {
        println!(
            "  [{}] {} -> {} members [placeholder]",
            group.task_id,
            group.signature,
            group.members.len()
        );
    }
    println!("near-duplicate review pairs: {}", report.near_pairs.len());
    for pair in report.near_pairs.iter().take(20) {
        println!(
            "  {:.3} [{}] {} <-> {}",
            pair.similarity, pair.task_id, pair.left.name, pair.right.name
        );
    }
}

/// Print the policy comparison table and safety warnings.
fn print_replay(report: &dream_rsi_lite::replay::ReplayReport) {
    println!(
        "{:<20} {:>8} {:>8} {:>10} {:>10} {:>7} {:>12} {:>10}",
        "policy", "score", "worlds", "probes", "cost", "guard", "miss-submit", "miss-high"
    );
    for policy in &report.policies {
        print_policy_row(policy);
    }
    if !report.warnings.is_empty() {
        println!("\nwarnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

/// Print chronological selection evidence and permutation-negative-control results.
fn print_backtest(report: &BacktestReport) {
    println!("analysis_id: {}", report.analysis_id);
    println!("ledger_digest: {}", report.ledger_digest);
    println!(
        "worlds: train={} test={}",
        report.train_worlds, report.test_worlds
    );
    if let Some(mode) = &report.permutation_mode {
        println!("permutation_mode: {mode}");
    }
    if let Some(z) = report.prequential_z {
        println!("prequential_z: {z:.4}");
    }
    if let Some(sndr) = &report.sndr_diagnostic {
        print_sndr_diagnostic(sndr);
    }
    if let Some(split) = &report.time_split {
        println!(
            "selected_on_train: {}",
            split.policy_selected_on_train.name()
        );
        if let Some(delta) = split.test_delta_vs_fixed {
            println!("test_delta_vs_fixed: {delta:.4}");
        }
        println!(
            "submission_guard_on_test: {}",
            split
                .submission_guard_on_test
                .map(|value| if value { "pass" } else { "fail" })
                .unwrap_or("n/a")
        );
    }
    if !report.permutations.is_empty() {
        println!(
            "{:<20} {:>12} {:>12} {:>10} {:>10} {:>10} {:>8}",
            "policy", "real_adv", "null_mean", "null_p95", "p_raw", "p_holm", "valid"
        );
        for row in &report.permutations {
            println!(
                "{:<20} {:>12} {:>12} {:>10} {:>10} {:>10} {:>8}",
                row.policy.name(),
                format_optional(row.real_advantage_vs_fixed, 4),
                format_optional(row.null_mean, 4),
                format_optional(row.null_p95, 4),
                format_optional(row.p_value, 4),
                format_optional(row.p_value_holm, 4),
                row.valid_permutations
            );
        }
    }
    if !report.warnings.is_empty() {
        println!("warnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

/// Print deterministic post-evaluation triage actions and summary counts.
fn print_triage(report: &TriageReport) {
    let s = &report.summary;
    let show_llr = report.items.iter().any(|item| item.llr.is_some());
    println!(
        "triage: noise_calibrated={} min_gain={:.2} max_confirmations={}",
        report.noise_calibrated, report.min_gain, report.max_confirmations
    );
    println!(
        "counts: promote={} confirm={} repair={} needs_calibration={} park={} reject={} unknown={} submitted={}",
        s.promote,
        s.confirm,
        s.repair,
        s.needs_calibration,
        s.park,
        s.reject,
        s.unknown,
        s.already_submitted
    );
    if show_llr {
        println!(
            "{:<18} {:>5} {:>4} {:>4} {:>10} {:>9} {:>18} reason",
            "name", "round", "n", "rem", "mean", "llr", "action"
        );
    } else {
        println!(
            "{:<18} {:>5} {:>4} {:>4} {:>10} {:>18} reason",
            "name", "round", "n", "rem", "mean", "action"
        );
    }
    for item in report.items.iter().take(40) {
        if show_llr {
            println!(
                "{:<18} {:>5} {:>4} {:>4} {:>10} {:>9} {:>18} {}",
                item.name,
                item.round,
                item.samples,
                item.remaining_confirmations,
                format_optional(item.mean_delta, 3),
                format_optional(item.llr, 3),
                item.action.as_str(),
                item.reason
            );
        } else {
            println!(
                "{:<18} {:>5} {:>4} {:>4} {:>10} {:>18} {}",
                item.name,
                item.round,
                item.samples,
                item.remaining_confirmations,
                format_optional(item.mean_delta, 3),
                item.action.as_str(),
                item.reason
            );
        }
    }
    if report.items.len() > 40 {
        println!(
            "... ({} more items; use --json for full list)",
            report.items.len() - 40
        );
    }
    if !report.warnings.is_empty() {
        println!("warnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

/// Print offline dreaming policy ranking and prefix-safe next-round plans.
fn print_dream(report: &DreamReport) {
    println!("analysis_id: {}", report.analysis_id);
    println!("ledger_digest: {}", report.ledger_digest);
    println!(
        "validation_mode: {} (train_worlds={}, test_worlds={})",
        report.validation_mode, report.train_worlds, report.test_worlds
    );
    if let Some(mode) = &report.permutation_mode {
        println!("permutation_mode: {mode}");
    }
    if let Some(z) = report.prequential_z {
        println!("prequential_z: {z:.4}");
    }
    if let Some(sndr) = &report.sndr_diagnostic {
        print_sndr_diagnostic(sndr);
    }
    println!(
        "fixed_baseline: train={} test={}",
        format_optional(report.fixed_baseline_train, 4),
        format_optional(report.fixed_baseline_test, 4)
    );
    println!("selected_policy: {}", report.selected_policy.name);
    let sp = &report.selected_policy;
    println!(
        "selected_params: narrow_after={} rest_after={} narrow_cap={} max_confirm={} confirm_batch={} confirmed_gate={} repair_slot={} family_cooldown={}",
        sp.plateau_narrow_after,
        sp.plateau_rest_after
            .map(|v| v.to_string())
            .unwrap_or_else(|| "none".to_string()),
        sp.narrow_cap,
        sp.max_confirmations,
        sp.max_confirm_per_batch,
        sp.use_confirmed_evidence,
        sp.protect_repair_slot,
        sp.dedup_family_cooldown
    );
    println!("legend: n<N>=narrow_after_plateau_N, r<M|n>=rest_after_M(or_none), c<K>=narrow_cap_K, cd<0|1>=failed_family_cooldown");
    println!(
        "{:<20} {:>10} {:>10} {:>10} {:>8} {:>8} {:>7} {:>7} {:>8}",
        "policy", "train", "test", "vs_fixed", "tr_prb", "te_prb", "tr_grd", "te_grd", "p_val"
    );
    for item in &report.candidates {
        let fmt_guard = |g: Option<bool>| match g {
            Some(true) => "pass",
            Some(false) => "fail",
            None => "n/a",
        };
        println!(
            "{:<20} {:>10} {:>10} {:>10} {:>8} {:>8} {:>7} {:>7} {:>8}",
            item.policy.name,
            format_optional(item.train_score, 4),
            format_optional(item.test_score, 4),
            format_optional(item.test_delta_vs_fixed, 4),
            item.train_probes,
            item.test_probes,
            fmt_guard(item.train_guard),
            fmt_guard(item.test_guard),
            format_optional(item.p_value, 4)
        );
    }
    if !report.next_round_plans.is_empty() {
        println!("\nnext_round_plans:");
        for plan in &report.next_round_plans {
            let badge = if plan.confidence_tier == "validated" {
                "[VALIDATED]"
            } else {
                "[ADVISORY / 仅供参考]"
            };
            println!(
                "- {badge} [{}] mode={} new_probes={} confirm={} repair={} beta={:.2} plateau={} dup={:.1}% | {}",
                plan.task_id,
                plan.mode,
                plan.recommended_new_probes,
                plan.recommended_confirmations,
                plan.recommended_repair_slots,
                plan.recommended_beta,
                plan.plateau_rounds,
                plan.recent_duplicate_rate * 100.0,
                plan.reason
            );
            if let Some(diff) = &plan.protocol_diff {
                println!("    protocol_diff: {diff}");
            }
        }
    }
    if !report.warnings.is_empty() {
        println!("\nwarnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

/// Print drift groups with CUSUM/EWMA diagnostics and new-world advice.
fn print_drift(report: &DriftReport) {
    println!(
        "{:<18} {:<40} {:>4} {:>5} {:>10} {:>10} {:>10} {:>8} {:>6} {:>15}",
        "task", "group", "n", "times", "early", "late", "cusum_peak", "ewma_z", "onset", "status"
    );
    for group in &report.groups {
        let onset = group
            .onset_index
            .map(|idx| idx.to_string())
            .unwrap_or_else(|| "-".to_string());
        println!(
            "{:<18} {:<40} {:>4} {:>5} {:>10} {:>10} {:>10} {:>8} {:>6} {:>15}",
            group.task_id,
            group.group_id,
            group.observations,
            group.temporal_positions,
            format_optional(group.early_mean, 3),
            format_optional(group.late_mean, 3),
            format_optional(group.cusum_peak, 3),
            format_optional(group.ewma_z, 3),
            onset,
            format!("{:?}", group.status)
        );
        if group.suggest_new_world {
            println!("  -> drift detected; create a new world_id/world_version before pooling");
        } else if group.status == DriftStatus::TransientSpike {
            println!("  -> transient spike detected and recovered; keep current world_id");
        }
    }
    if !report.warnings.is_empty() {
        println!("warnings:");
        for warning in &report.warnings {
            println!("- {warning}");
        }
    }
}

fn format_optional(value: Option<f64>, precision: usize) -> String {
    value
        .map(|value| format!("{value:.precision$}"))
        .unwrap_or_else(|| "n/a".to_string())
}

/// Print one policy row plus its strict miss details.
fn print_policy_row(policy: &PolicyReport) {
    let score = policy
        .score
        .map(|value| format!("{value:.4}"))
        .unwrap_or_else(|| "n/a".to_string());
    let guard = match policy.eligible_by_submission {
        Some(true) => "pass",
        Some(false) => "fail",
        None => "n/a",
    };
    println!(
        "{:<20} {:>8} {:>8} {:>10} {:>10.1} {:>7} {:>12} {:>10}",
        policy.policy.name(),
        score,
        policy.scored_worlds,
        policy.probes,
        policy.cost_units,
        guard,
        policy.missed_submitted.len(),
        policy.missed_high_gain.len()
    );
    if !policy.missed_submitted.is_empty() {
        println!(
            "  submitted misses: {}",
            format_missed(&policy.missed_submitted)
        );
    }
    if !policy.missed_high_gain.is_empty() {
        println!(
            "  high-gain misses: {}",
            format_missed(&policy.missed_high_gain)
        );
    }
}

/// Format missed candidates with round and task context.
fn format_missed(misses: &[dream_rsi_lite::replay::MissedCandidate]) -> String {
    misses
        .iter()
        .map(|missed| format!("{}@r{}[{}]", missed.name, missed.round, missed.task_id))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Print one candidate's decisive evidence without dumping the whole ledger.
fn print_candidate(
    candidate: &dream_rsi_lite::model::LedgerRecord,
    parent: Option<&dream_rsi_lite::model::LedgerRecord>,
    children: &[&dream_rsi_lite::model::LedgerRecord],
) {
    println!("candidate: {} ({})", candidate.name, candidate.candidate_id);
    println!(
        "task / world / round: {} / {} / {}",
        candidate.task_id, candidate.world_id, candidate.round
    );
    println!(
        "family / origin: {} / {}",
        candidate.resolved_family(),
        serde_json::to_string(&candidate.origin).unwrap_or_else(|_| "unknown".to_string())
    );
    println!(
        "parent: {}",
        parent
            .map(|record| format!("{} ({})", record.name, record.candidate_id))
            .unwrap_or_else(|| "none".to_string())
    );
    println!(
        "outcome: submitted={} rejected={} fail_class={}",
        candidate.submitted, candidate.rejected, candidate.fail_class
    );
    println!(
        "mechanism: {} [{}]",
        candidate.mechanism.signature.as_deref().unwrap_or("-"),
        serde_json::to_string(&candidate.mechanism.provenance)
            .unwrap_or_else(|_| "unknown".to_string())
    );
    println!("evaluations:");
    for evaluation in &candidate.evaluations {
        println!(
            "  {} round={} delta={} value={} baseline={} cost={} seed={}",
            evaluation.id,
            evaluation
                .round
                .map(|round| round.to_string())
                .unwrap_or_else(|| "-".to_string()),
            evaluation
                .resolved_delta()
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "NA".to_string()),
            evaluation
                .value
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "NA".to_string()),
            evaluation
                .baseline_value
                .map(|value| format!("{value:.4}"))
                .unwrap_or_else(|| "NA".to_string()),
            evaluation.cost_units,
            evaluation.seed.as_deref().unwrap_or("-")
        );
    }
    if !children.is_empty() {
        println!("children:");
        for child in children {
            println!(
                "  {} ({}) round={} origin={}",
                child.name,
                child.candidate_id,
                child.round,
                serde_json::to_string(&child.origin).unwrap_or_else(|_| "unknown".to_string())
            );
        }
    }
}

/// Print the intake decision and the exact evidence behind a result.
fn print_admission(decision: &AdmissionDecision, diff_sketch: Option<&DiffSketch>, quiet: bool) {
    println!("status: {:?}", decision.status);
    println!("gate_version: {}", decision.gate_version);
    println!(
        "policy: near_threshold={:.3} strict_near={}",
        decision.policy.near_threshold, decision.policy.strict_near
    );
    println!("candidate: {}", decision.candidate_id);
    println!(
        "signature: {}",
        decision.normalized_signature.as_deref().unwrap_or("-")
    );
    if let Some(sketch) = diff_sketch {
        println!(
            "diff_sketch: patch_sha256={} hunks={} added_tokens={} winnow_skel={}",
            sketch.patch_sha256,
            sketch.hunks.len(),
            sketch.added_tokens_count,
            sketch.winnow_skel.len()
        );
    }
    if !decision.exact_artifact_matches.is_empty() {
        println!(
            "exact artifact matches: {}",
            decision.exact_artifact_matches.join(", ")
        );
    }
    if !decision.exact_signature_matches.is_empty() {
        println!(
            "exact signature matches: {}",
            decision.exact_signature_matches.join(", ")
        );
    }
    if !decision.legacy_signature_matches.is_empty() {
        println!(
            "legacy signature matches: {}",
            decision.legacy_signature_matches.join(", ")
        );
    }
    if !decision.near_matches.is_empty() {
        println!("near matches:");
        for near in &decision.near_matches {
            println!(
                "  {:.3} [{}] {} ({}){}{}",
                near.similarity,
                near.channel,
                near.name,
                near.candidate_id,
                if near.same_world { " [same world]" } else { "" },
                if near.rejected { " [rejected]" } else { "" }
            );
        }
    } else if !decision.top_matches.is_empty() {
        let header = if decision.legacy_signature_matches.is_empty() {
            "top matches (below threshold):"
        } else {
            "top matches:"
        };
        println!("{header}");
        for top in &decision.top_matches {
            println!(
                "  {:.3} [{}] {} ({}){}{}",
                top.similarity,
                top.channel,
                top.name,
                top.candidate_id,
                if top.same_world { " [same world]" } else { "" },
                if top.rejected { " [rejected]" } else { "" }
            );
        }
    }
    for reason in &decision.reasons {
        println!("reason: {reason}");
    }
    for warning in &decision.warnings {
        println!("warning: {warning}");
    }
    if !quiet {
        for msg in &decision.info {
            println!("info: {msg}");
        }
    }
}

/// Parse a CLI role/origin string into the canonical `Origin` enum.
fn parse_role_or_origin(raw: &str) -> Result<Origin> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "new" | "explore" => Ok(Origin::New),
        "refine" => Ok(Origin::Refine),
        "repair" => Ok(Origin::Repair),
        "combination" | "crossover" => Ok(Origin::Combination),
        "unknown" => Ok(Origin::Unknown),
        other => bail!(
            "unknown role/origin `{other}`; expected one of new|explore|refine|repair|combination|crossover"
        ),
    }
}

/// Format an `Origin` enum concisely for CLI tables.
fn origin_label(origin: Origin) -> &'static str {
    match origin {
        Origin::New => "new",
        Origin::Refine => "refine",
        Origin::Repair => "repair",
        Origin::Combination => "combination",
        Origin::Unknown => "unknown",
    }
}

/// Parse comma-separated LLM token counters `<in,cache,out,reason>` into `TokenUsage`.
fn parse_usage_tokens(raw: &str) -> Result<TokenUsage> {
    let parts: Vec<&str> = raw.split(',').collect();
    if parts.is_empty() || parts.len() > 4 {
        bail!("--usage-tokens expects 1..=4 comma-separated integers: <in,cache,out,reason>");
    }
    let parse_opt = |idx: usize, field: &str| -> Result<Option<u64>> {
        let Some(seg) = parts.get(idx).map(|s| s.trim()) else {
            return Ok(None);
        };
        if seg.is_empty() {
            return Ok(None);
        }
        let value = seg
            .parse::<u64>()
            .with_context(|| format!("invalid integer for `{field}` in --usage-tokens"))?;
        Ok(Some(value))
    };
    Ok(TokenUsage {
        input_tokens: parse_opt(0, "input_tokens")?,
        cache_read_input_tokens: parse_opt(1, "cache_read_input_tokens")?,
        output_tokens: parse_opt(2, "output_tokens")?,
        reasoning_output_tokens: parse_opt(3, "reasoning_output_tokens")?,
    }
    .normalized())
}

/// Recursively load `.patch` / `.diff` files from `dir` keyed by SHA-256 digest,
/// CAS path digest, filename stem, and matching ledger candidate IDs.
fn load_patches_dir(dir: &Path, records: &[LedgerRecord]) -> Result<BTreeMap<String, String>> {
    if !dir.exists() {
        bail!("patches directory {} does not exist", dir.display());
    }
    let mut candidate_to_sha: BTreeMap<&str, &str> = BTreeMap::new();
    for record in records {
        if let Some(sketch) = &record.diff_sketch {
            if !sketch.patch_sha256.is_empty() {
                candidate_to_sha.insert(record.candidate_id.as_str(), sketch.patch_sha256.as_str());
                candidate_to_sha.insert(record.name.as_str(), sketch.patch_sha256.as_str());
            }
        }
    }

    let mut patches = BTreeMap::new();
    collect_patches_recursive(dir, &candidate_to_sha, &mut patches)?;
    Ok(patches)
}

/// Walk `dir` recursively to collect `.patch` and `.diff` files into `out`.
fn collect_patches_recursive(
    dir: &Path,
    candidate_to_sha: &BTreeMap<&str, &str>,
    out: &mut BTreeMap<String, String>,
) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("read patches dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_patches_recursive(&path, candidate_to_sha, out)?;
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        if !matches!(ext.as_deref(), Some("patch" | "diff")) {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let content_sha = format!("{:x}", Sha256::digest(text.as_bytes()));
        out.insert(content_sha, text.clone());

        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            if !stem.is_empty() {
                out.insert(stem.to_string(), text.clone());
                if let Some(parent_name) = path
                    .parent()
                    .and_then(|p| p.file_name())
                    .and_then(|n| n.to_str())
                {
                    if parent_name.len() == 2
                        && stem.len() == 62
                        && parent_name.chars().all(|c| c.is_ascii_hexdigit())
                        && stem.chars().all(|c| c.is_ascii_hexdigit())
                    {
                        out.insert(format!("{parent_name}{stem}"), text.clone());
                    }
                }
                if let Some(&mapped_sha) = candidate_to_sha.get(stem) {
                    out.insert(mapped_sha.to_string(), text);
                }
            }
        }
    }
    Ok(())
}

/// Print 1-step myopic SNDR off-policy diagnostic metrics with explicit scope label.
fn print_sndr_diagnostic(sndr: &SndrDiagnostic) {
    println!(
        "sndr_diagnostic: sndr={:.4} snips={:.4} dm={:.4} logged_mean={:.4} n={} n_eff={:.2}/{:.2} promotable={} [{}]",
        sndr.sndr_estimate,
        sndr.snips_estimate,
        sndr.dm_estimate,
        sndr.logged_mean,
        sndr.logged_samples,
        sndr.n_eff,
        sndr.n_eff_threshold,
        sndr.promotable,
        sndr.scope_label
    );
}

/// Print discovered orthogonal crossover pairs (`MechanicalSplice` vs `ConditionalDispatch`).
fn print_crossover(report: &CrossoverReport) {
    println!(
        "crossover: task={} min_gain={:.2} considered={} pairs_evaluated={} discovered={}",
        report.task_filter.as_deref().unwrap_or("*"),
        report.min_gain,
        report.candidates_considered,
        report.pairs_evaluated,
        report.candidates.len()
    );
    if report.candidates.is_empty() {
        println!("no orthogonal crossover candidates discovered");
        return;
    }
    println!(
        "{:<18} {:<18} {:<20} {:>9} {:>10} {:>8} {:>9} synth",
        "left", "right", "mode", "g_splice", "g_dispatch", "synergy", "skel_jac"
    );
    for cand in &report.candidates {
        let mode_str = match cand.mode {
            CrossoverMode::MechanicalSplice => "mechanical_splice",
            CrossoverMode::ConditionalDispatch => "conditional_dispatch",
        };
        let synth_info = match cand.synthesized_patch.as_deref() {
            Some(patch) => format!("yes({}B)", patch.len()),
            None => "no".to_string(),
        };
        println!(
            "{:<18} {:<18} {:<20} {:>9.3} {:>10.3} {:>8.3} {:>9.3} {}",
            cand.left_candidate_id,
            cand.right_candidate_id,
            mode_str,
            cand.g_splice,
            cand.g_dispatch,
            cand.synergy_score,
            cand.skeleton_jaccard,
            synth_info
        );
        println!(
            "  pair: {} ({}) + {} ({}) | {}",
            cand.left_name,
            cand.left_family_id,
            cand.right_name,
            cand.right_family_id,
            cand.guidance
        );
        if !cand.shared_regimes.is_empty() {
            println!("  regimes: {}", cand.shared_regimes.join(", "));
        }
    }
}

/// Print Niche-Elites archive summary and allocated parent/role worker slots.
fn print_select_parents(archive: &NicheArchive, report: &ParentSelectionReport, min_gain: f64) {
    println!(
        "select-parents: task={} world={} round={} workers={} niches={}/{} pareto_stones={} repair_pool={} min_gain={:.2} propensity_floor={:.4}",
        report.task_id,
        archive.world_id.as_deref().unwrap_or("*"),
        report.round,
        report.workers,
        report.occupied_niches,
        report.k_target,
        archive.pareto_stones.len(),
        archive.repair_pool.len(),
        min_gain,
        report.propensity_floor
    );
    println!(
        "gen_arm: successes={} failures={} utility={:.3}",
        report.gen_successes, report.gen_failures, report.gen_utility
    );
    if !archive.elites.is_empty() {
        println!("niche_elites:");
        for elite in &archive.elites {
            println!(
                "  {:<24} cand={:<18} mu_eb={:>7.3} raw={:>7.3} n={} diff_lines={} locus={}",
                elite.niche_id,
                elite.candidate_id,
                elite.mu_eb,
                elite.raw_mean,
                elite.samples,
                elite.diff_lines,
                elite.locus_key
            );
        }
    }
    println!(
        "{:>4} {:<12} {:<20} {:<20} {:<24} {:>10}",
        "slot", "role", "parent_id", "inspiration_id", "niche_id", "propensity"
    );
    for slot in &report.slots {
        println!(
            "{:>4} {:<12} {:<20} {:<20} {:<24} {:>10.4}",
            slot.slot,
            origin_label(slot.role),
            slot.parent_id.as_deref().unwrap_or("-"),
            slot.inspiration_id.as_deref().unwrap_or("-"),
            slot.niche_id.as_deref().unwrap_or("-"),
            slot.selection_propensity
        );
    }
}

/// Print concise workspace initialization summary.
fn print_init_report(report: &InitReport) {
    println!(
        "initialized dream-rsi workspace: {}",
        report.workspace_root.display()
    );
    println!("state_dir: {}", report.state_dir.display());
    println!("config: {}", report.config_path.display());
    println!("ledger: {}", report.ledger_path.display());
    println!(
        "mode: {} (sealed_files={}, baseline_snapshot_files={})",
        if report.no_git {
            "no-git-snapshot"
        } else {
            "git"
        },
        report.sealed_files,
        report.baseline_snapshot_files
    );
    if !report.files_written.is_empty() {
        println!("scaffolded files ({}):", report.files_written.len());
        for path in &report.files_written {
            println!("  - {}", path.display());
        }
    }
    for note in &report.notes {
        println!("note: {note}");
    }
}

/// Print concise candidate checkout summary.
fn print_checkout_report(report: &CheckoutReport) {
    println!(
        "checked out {} in {} (mode={}, base_rev={}, patch_applied={}, restored_files={})",
        report.candidate_id,
        report.workspace_root.display(),
        report.mode,
        report.base_rev.as_deref().unwrap_or("-"),
        report.patch_applied,
        report.restored_files
    );
}

/// Print concise transactional `eval` receipt.
fn print_eval_receipt(receipt: &EvalReceipt) {
    println!("status: {:?}", receipt.status);
    println!(
        "candidate_id: {}",
        receipt.candidate_id.as_deref().unwrap_or("-")
    );
    println!(
        "patch_sha256: {} (diff_lines={})",
        receipt.patch_sha256.as_deref().unwrap_or("-"),
        receipt.diff_lines
    );
    println!(
        "mean_delta: {} (seeds_run={}, early_stopped={})",
        format_optional(receipt.mean_delta, 4),
        receipt.seeds_run,
        receipt.early_stopped
    );
    if let Some(llr) = receipt.llr {
        println!("llr: {llr:.4}");
    }
    if let Some(triage) = &receipt.triage {
        println!("triage: {} ({})", triage.action.as_str(), triage.reason);
    }
    if !receipt.tampered_paths.is_empty() {
        println!("tampered_paths: {}", receipt.tampered_paths.join(", "));
    }
    if receipt.drift_detected {
        println!("drift_detected: true (consider starting a new world_id)");
    }
    if receipt.reverted {
        println!("reverted: true");
    }
    if let Some(sha) = &receipt.stderr_cas_sha256 {
        println!("stderr_cas_sha256: {sha}");
    }
    println!("message: {}", receipt.message);
}

/// Print parallel round execution summary across all worker slots.
fn print_run_round(report: &RunRoundReport) {
    println!(
        "run-round: task={} world={} round={} workers={} committed={} deduplicated={} failed={}",
        report.task_id,
        report.world_id,
        report.round,
        report.workers,
        report.committed_count,
        report.deduplicated_count,
        report.failed_count
    );
    println!(
        "{:>4} {:<10} {:<16} {:<24} {:<16} {:<18} {:>9} note",
        "slot", "role", "parent_id", "focus_locus", "candidate_id", "eval_status", "delta"
    );
    for res in &report.results {
        let status_str = res
            .eval_status
            .map(|s| format!("{s:?}"))
            .unwrap_or_else(|| "-".to_string());
        let note = res
            .dedup_reason
            .as_deref()
            .or(res.error.as_deref())
            .unwrap_or("-");
        println!(
            "{:>4} {:<10} {:<16} {:<24} {:<16} {:<18} {:>9} {}",
            res.slot,
            origin_label(res.role),
            res.parent_id.as_deref().unwrap_or("-"),
            res.focus_locus.as_deref().unwrap_or("-"),
            res.committed_candidate_id.as_deref().unwrap_or("-"),
            status_str,
            format_optional(res.mean_delta, 4),
            note
        );
    }
}

/// Enforce a UTF-8-safe hard byte limit on the active agent context packet.
fn bound_markdown(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let marker = "\n\n[truncated by max_bytes]\n";
    if max_bytes <= marker.len() {
        return marker.chars().take(max_bytes).collect();
    }
    let budget = max_bytes - marker.len();
    let mut end = budget.min(text.len());
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}{}", &text[..end], marker)
}
