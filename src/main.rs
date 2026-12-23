use std::fs::{self, File, OpenOptions};
use std::io::{stdout, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use serde_json::json;

use dream_rsi_lite::audit::audit_with_expected_round;
use dream_rsi_lite::backfill::extract_backfill_drafts;
use dream_rsi_lite::backtest::{run_backtest, BacktestConfig, BacktestReport};
use dream_rsi_lite::brief::{build_brief, render_markdown, BriefOptions};
use dream_rsi_lite::chain::{append_to_chain, stamp_chain, verify_chain, ChainStatus};
use dream_rsi_lite::cost::CostConfig;
use dream_rsi_lite::dedup::analyze_dedup;
use dream_rsi_lite::dream::{run_dream, DreamConfig, DreamReport};
use dream_rsi_lite::drift::{analyze_drift, DriftReport, DriftStatus};
use dream_rsi_lite::intake::{
    decide_admission, AdmissionDecision, AdmissionPolicy, AdmissionStatus, CandidateIntake,
};
use dream_rsi_lite::load_ledger;
use dream_rsi_lite::model::{
    parse_json_with_field_diagnostics, parse_ledger_record_json, validate_parent_links,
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
        } => {
            print_template(profile, &task, &world_id, round)?;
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
            json,
        } => {
            let records = load_and_require_parent_links(&input, false)?;
            let noise = noise_model.as_deref().map(load_noise_model).transpose()?;
            let brief = build_brief(
                &records,
                &BriefOptions {
                    task_filter: task.as_deref(),
                    max_families,
                    max_retired,
                    max_retired_signatures,
                    min_gain,
                    max_confirmations,
                    noise: noise.as_ref(),
                },
            );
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
            near_threshold,
            strict_near,
            quiet,
            json,
            output,
        } => {
            let records = load_and_require_parent_links(&input, true)?;
            let raw = fs::read_to_string(&candidate)
                .with_context(|| format!("read candidate {}", candidate.display()))?;
            let intake: CandidateIntake =
                parse_json_with_field_diagnostics(&raw, "candidate intake")
                    .map_err(anyhow::Error::msg)
                    .with_context(|| format!("parse candidate {}", candidate.display()))?;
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
                print_admission(&decision, quiet);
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
                        DriftStatus::Stable | DriftStatus::DriftDetected
                    )
                })
            {
                std::process::exit(1);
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

/// Append one evaluated canonical record without rewriting the existing log.
fn append_record(
    ledger: &Path,
    record_path: &Path,
    actor: Option<&str>,
    recorded_at: Option<&str>,
) -> Result<()> {
    if !ledger.exists() {
        File::create(ledger).with_context(|| format!("create ledger {}", ledger.display()))?;
    }
    let mut records = load_ledger(ledger)?;
    let chain = verify_chain(&records);
    if records.is_empty() && chain.status == ChainStatus::Unhashed {
        // An empty file is a valid genesis state.
    } else if chain.status != ChainStatus::Valid {
        bail!("append requires a valid hash-chained ledger; run import first");
    }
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
    record.validate()?;
    if records
        .iter()
        .any(|existing| existing.candidate_id == record.candidate_id)
    {
        bail!("candidate `{}` already exists", record.candidate_id);
    }
    append_to_chain(&mut record, &records)?;
    records.push(record.clone());
    validate_parent_links(&records)?;

    let mut file = OpenOptions::new()
        .append(true)
        .open(ledger)
        .with_context(|| format!("open ledger for append {}", ledger.display()))?;
    serde_json::to_writer(&mut file, &record)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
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
fn print_template(profile: TemplateProfile, task: &str, world_id: &str, round: u32) -> Result<()> {
    let payload = match profile {
        TemplateProfile::Minimal => json!({
            "schema_version": 2,
            "candidate_id": format!("{task}-r{round}-cand1"),
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "name": "replace-with-mechanism-name",
            "evaluations": [
                {
                    "id": format!("{task}-r{round}-cand1:e0"),
                    "delta": null
                }
            ],
            "fail_class": null
        }),
        TemplateProfile::Recommended => json!({
            "schema_version": 2,
            "candidate_id": format!("{task}-r{round}-cand1"),
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "day_index": 1,
            "ordinal": 0,
            "name": "replace-with-mechanism-name",
            "parent_id": null,
            "route_family_id": "fam-mechanism",
            "origin": "new",
            "artifact_hash": "sha256:replace-with-code-digest",
            "mechanism": {
                "signature": "normalized-mechanism-signature",
                "description": "concrete algorithmic change",
                "intervention_point": "where it intervenes",
                "causal_chain": "why it should improve the target metric",
                "core_operator": "short operator label",
                "assumptions": ["same evaluator"],
                "target_bottleneck": "primary bottleneck",
                "tags": ["tag1"],
                "provenance": "explicit"
            },
            "evaluations": [
                {
                    "id": format!("{task}-r{round}-cand1:e0"),
                    "metric_name": "gain_pct",
                    "seed": "s0",
                    "round": round,
                    "value": null,
                    "baseline_value": null,
                    "delta": 0.0,
                    "cost_units": 1.0,
                    "input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 0,
                    "eval_calls_billed": 1,
                    "wall_seconds": 0.0,
                    "gpu_seconds": 0.0
                }
            ],
            "submitted": false,
            "rejected": false,
            "fail_class": "weak_underexplored",
            "source": "path/to/report.md"
        }),
        TemplateProfile::Intake => json!({
            "task_id": task,
            "world_id": world_id,
            "round": round,
            "ordinal": 0,
            "name": "replace-with-mechanism-name",
            "parent_id": null,
            "route_family_id": "fam-mechanism",
            "origin": "new",
            "artifact_hash": null,
            "mechanism": {
                "signature": "normalized-mechanism-signature",
                "description": "concrete algorithmic change",
                "core_operator": "short operator label",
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
    println!(
        "{:<18} {:>5} {:>4} {:>4} {:>10} {:>18} reason",
        "name", "round", "n", "rem", "mean", "action"
    );
    for item in report.items.iter().take(40) {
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

/// Print drift groups and whether a new world version is recommended.
fn print_drift(report: &DriftReport) {
    println!(
        "{:<18} {:<44} {:>5} {:>5} {:>12} {:>12} {:>16}",
        "task", "group", "n", "times", "early", "late", "status"
    );
    for group in &report.groups {
        println!(
            "{:<18} {:<44} {:>5} {:>5} {:>12} {:>12} {:>16}",
            group.task_id,
            group.group_id,
            group.observations,
            group.temporal_positions,
            format_optional(group.early_mean, 3),
            format_optional(group.late_mean, 3),
            format!("{:?}", group.status)
        );
        if group.suggest_new_world {
            println!("  -> drift detected; create a new world_id/world_version before pooling");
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
fn print_admission(decision: &AdmissionDecision, quiet: bool) {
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
