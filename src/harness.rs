//! Standalone-first (Modes S1-S3) transactional evaluation harness, sealed
//! anti-tamper execution, multi-agent target scaffolding, and parallel
//! worktree round supervision (`dream-rsi init / next / checkout / eval / run-round`).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::archive::{allocate_parents, NicheArchive, ParentSelectionReport, ParentSlot};
use crate::brief::{build_scoped_brief, render_markdown, Brief, BriefOptions, ScopedBriefOptions};
use crate::cas::{
    append_record_locked, capture_git_diff, diff_against_snapshot, get_cas_object, git_common_dir,
    is_git_repo, list_active_leases, mark_lease_committed, put_cas_object, register_lease,
    release_lease, resolve_state_dir, restore_protected_paths, seal_protected_paths,
    set_protected_readonly, snapshot_workspace, verify_protected_paths, with_bench_lock,
    with_ledger_lock, WorkerLease,
};
use crate::diff_sketch::{diff_lines_count, extract_diff_sketch};
use crate::drift::{analyze_drift, DriftReport, DriftStatus};
use crate::intake::{
    decide_admission, AdmissionDecision, AdmissionPolicy, AdmissionStatus, CandidateIntake,
};
use crate::load_ledger;
use crate::model::{
    normalize_text, stable_id, EvaluationRecord, FailureConstraintKind, FailureGenealogy,
    LedgerRecord, MechanismProvenance, MechanismRecord, Origin, PairingSchedule,
    CURRENT_SCHEMA_VERSION,
};
use crate::stats::{
    calibrate_noise, classify_evidence_va_sprt, EvidenceState, NoiseModel, SequentialConfig,
};
use crate::triage::{analyze_triage, CandidateTriage};

/// Process-local monotonic counter for collision-free lease tokens and temp artifacts.
static HARNESS_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Maximum rendered Markdown brief size in bytes (`< 4 KB`).
const MAX_SCOPED_BRIEF_BYTES: usize = 4000;

/// Persistent workspace configuration stored in `<state_dir>/config.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct HarnessConfig {
    pub task_id: String,
    pub world_id: String,
    #[serde(default = "default_metric_name")]
    pub metric_name: String,
    #[serde(default = "default_direction")]
    pub direction: String,
    #[serde(default = "default_min_gain")]
    pub min_gain: f64,
    #[serde(default = "default_max_confirmations")]
    pub max_confirmations: usize,
    #[serde(default)]
    pub baseline_candidate_id: Option<String>,
    #[serde(default)]
    pub baseline_rev: Option<String>,
    #[serde(default)]
    pub build_cmd: Option<String>,
    pub evaluator_cmd: String,
    #[serde(default)]
    pub evaluator_entrypoint: Option<String>,
    #[serde(default = "default_seeds")]
    pub seeds: Vec<String>,
    #[serde(default = "default_eval_timeout_seconds")]
    pub eval_timeout_seconds: u64,
    #[serde(default = "default_eval_concurrency")]
    pub eval_concurrency: usize,
    #[serde(default)]
    pub protected_paths: Vec<String>,
    #[serde(default = "default_ignore_globs")]
    pub ignore_globs: Vec<String>,
    #[serde(default)]
    pub revert_on_reject: bool,
    #[serde(default)]
    pub no_git: bool,
    #[serde(default = "default_driver")]
    pub driver: String,
    #[serde(default = "default_ledger_file")]
    pub ledger_file: String,
    #[serde(default = "default_noise_model_file")]
    pub noise_model_file: String,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            task_id: "default-task".to_string(),
            world_id: "world-1".to_string(),
            metric_name: default_metric_name(),
            direction: default_direction(),
            min_gain: default_min_gain(),
            max_confirmations: default_max_confirmations(),
            baseline_candidate_id: None,
            baseline_rev: None,
            build_cmd: None,
            evaluator_cmd: String::new(),
            evaluator_entrypoint: None,
            seeds: default_seeds(),
            eval_timeout_seconds: default_eval_timeout_seconds(),
            eval_concurrency: default_eval_concurrency(),
            protected_paths: Vec::new(),
            ignore_globs: default_ignore_globs(),
            revert_on_reject: false,
            no_git: false,
            driver: default_driver(),
            ledger_file: default_ledger_file(),
            noise_model_file: default_noise_model_file(),
        }
    }
}

impl HarnessConfig {
    /// Return the resolved ledger file path inside `state_dir`.
    pub fn ledger_path(&self, state_dir: &Path) -> PathBuf {
        let p = Path::new(&self.ledger_file);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            state_dir.join(p)
        }
    }

    /// Return the resolved noise model file path inside `state_dir`.
    pub fn noise_model_path(&self, state_dir: &Path) -> PathBuf {
        let p = Path::new(&self.noise_model_file);
        if p.is_absolute() {
            p.to_path_buf()
        } else {
            state_dir.join(p)
        }
    }

    /// Return `true` when lower raw metric values represent improvement.
    pub fn is_minimize(&self) -> bool {
        self.direction.trim().eq_ignore_ascii_case("minimize")
    }

    /// Validate required configuration fields and ranges.
    pub fn validate(&self) -> Result<()> {
        if self.task_id.trim().is_empty() {
            bail!("harness config `task_id` must not be empty");
        }
        if self.world_id.trim().is_empty() {
            bail!("harness config `world_id` must not be empty");
        }
        if self.evaluator_cmd.trim().is_empty() {
            bail!("harness config `evaluator_cmd` must not be empty");
        }
        if !matches!(
            self.direction.trim().to_ascii_lowercase().as_str(),
            "maximize" | "minimize"
        ) {
            bail!(
                "harness config `direction` must be `maximize` or `minimize`, got `{}`",
                self.direction
            );
        }
        if !self.min_gain.is_finite() {
            bail!("harness config `min_gain` must be finite");
        }
        if self.eval_timeout_seconds == 0 {
            bail!("harness config `eval_timeout_seconds` must be > 0");
        }
        Ok(())
    }
}

fn default_metric_name() -> String {
    "gain_pct".to_string()
}

fn default_direction() -> String {
    "maximize".to_string()
}

fn default_min_gain() -> f64 {
    3.0
}

fn default_max_confirmations() -> usize {
    2
}

fn default_seeds() -> Vec<String> {
    vec![
        "s0".to_string(),
        "s1".to_string(),
        "s2".to_string(),
        "s3".to_string(),
    ]
}

fn default_eval_timeout_seconds() -> u64 {
    120
}

fn default_eval_concurrency() -> usize {
    1
}

fn default_ignore_globs() -> Vec<String> {
    vec![
        ".git".to_string(),
        "target".to_string(),
        "build".to_string(),
        "node_modules".to_string(),
        ".dream-rsi".to_string(),
    ]
}

fn default_driver() -> String {
    "standalone".to_string()
}

fn default_ledger_file() -> String {
    "ledger.v2.jsonl".to_string()
}

fn default_noise_model_file() -> String {
    "noise.json".to_string()
}

fn default_near_threshold() -> f64 {
    0.65
}

/// Optional adapter scaffolding targets for `dream-rsi init --targets`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitTarget {
    Standalone,
    Skill,
    Mcp,
    Pi,
    Claude,
    Codex,
    Gemini,
    Antigravity,
    All,
}

impl FromStr for InitTarget {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "standalone" | "none" => Ok(Self::Standalone),
            "skill" | "skills" => Ok(Self::Skill),
            "mcp" => Ok(Self::Mcp),
            "pi" => Ok(Self::Pi),
            "claude" | "claude-code" => Ok(Self::Claude),
            "codex" => Ok(Self::Codex),
            "gemini" | "gemini-cli" => Ok(Self::Gemini),
            "antigravity" | "agy" => Ok(Self::Antigravity),
            "all" => Ok(Self::All),
            other => bail!("unknown init target `{other}`"),
        }
    }
}

/// Summary returned by `init_workspace`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct InitReport {
    pub workspace_root: PathBuf,
    pub state_dir: PathBuf,
    pub config_path: PathBuf,
    pub ledger_path: PathBuf,
    pub no_git: bool,
    pub sealed_files: usize,
    pub baseline_snapshot_files: usize,
    pub targets_applied: Vec<InitTarget>,
    pub files_written: Vec<PathBuf>,
    pub notes: Vec<String>,
}

/// Summary returned by `checkout_candidate`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckoutReport {
    pub workspace_root: PathBuf,
    pub candidate_id: String,
    pub mode: String,
    pub base_rev: Option<String>,
    pub patch_applied: bool,
    pub restored_files: usize,
}

/// Assignment packet returned by `next_assignment`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NextAssignmentReport {
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    pub slot: ParentSlot,
    pub archive_occupied_niches: usize,
    pub archive_k_target: usize,
    pub checked_out: bool,
    pub checkout_report: Option<CheckoutReport>,
    pub brief: Brief,
    pub brief_markdown: String,
}

/// Normalized LLM token usage attached to the first evaluation of a candidate.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct TokenUsage {
    #[serde(default)]
    pub input_tokens: Option<u64>,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    pub output_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning_output_tokens: Option<u64>,
}

impl TokenUsage {
    /// Return `true` when at least one token counter is populated.
    pub fn has_any(&self) -> bool {
        self.input_tokens.is_some()
            || self.cache_read_input_tokens.is_some()
            || self.output_tokens.is_some()
            || self.reasoning_output_tokens.is_some()
    }

    /// Enforce `cache_read_input_tokens <= input_tokens` so `LedgerRecord::validate()`
    /// never fails on provider-specific cache accounting quirks.
    pub fn normalized(mut self) -> Self {
        if let Some(cache) = self.cache_read_input_tokens {
            let input = self.input_tokens.unwrap_or(0);
            if cache > input {
                self.input_tokens = Some(input.saturating_add(cache));
            }
        }
        self
    }
}

/// Parameters controlling a transactional `eval_workspace` execution.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalRequest {
    pub name: String,
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub core_operator: Option<String>,
    #[serde(default)]
    pub intervention_point: Option<String>,
    #[serde(default)]
    pub causal_chain: Option<String>,
    #[serde(default)]
    pub target_bottleneck: Option<String>,
    #[serde(default)]
    pub assumptions: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub origin: Origin,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub route_family_id: Option<String>,
    #[serde(default)]
    pub inspiration_ids: Vec<String>,
    #[serde(default)]
    pub round: Option<u32>,
    #[serde(default)]
    pub day_index: Option<i64>,
    #[serde(default)]
    pub candidate_id: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub lease_token: Option<String>,
    #[serde(default)]
    pub slot: Option<usize>,
    #[serde(default)]
    pub selection_propensity: Option<f64>,
    #[serde(default)]
    pub niche_id: Option<String>,
    #[serde(default = "default_near_threshold")]
    pub near_threshold: f64,
    #[serde(default)]
    pub strict_near: bool,
    #[serde(default)]
    pub allow_review: bool,
    #[serde(default)]
    pub usage: Option<TokenUsage>,
    #[serde(default)]
    pub seeds_override: Option<Vec<String>>,
}

impl Default for EvalRequest {
    fn default() -> Self {
        Self {
            name: String::new(),
            signature: None,
            description: None,
            core_operator: None,
            intervention_point: None,
            causal_chain: None,
            target_bottleneck: None,
            assumptions: Vec::new(),
            tags: Vec::new(),
            origin: Origin::New,
            parent_id: None,
            route_family_id: None,
            inspiration_ids: Vec::new(),
            round: None,
            day_index: None,
            candidate_id: None,
            actor: None,
            source: None,
            lease_token: None,
            slot: None,
            selection_propensity: None,
            niche_id: None,
            near_threshold: default_near_threshold(),
            strict_near: false,
            allow_review: false,
            usage: None,
            seeds_override: None,
        }
    }
}

/// Terminal outcome classification of `eval_workspace`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EvalStatus {
    Committed,
    AdmissionRejected,
    AdmissionReview,
    BuildFailed,
    EvaluatorFailed,
    Tampered,
    Cancelled,
}

/// Complete structured receipt returned by `eval_workspace`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvalReceipt {
    pub status: EvalStatus,
    pub exit_code: i32,
    pub candidate_id: Option<String>,
    pub patch_sha256: Option<String>,
    pub diff_lines: u32,
    pub mean_delta: Option<f64>,
    pub seeds_run: usize,
    pub early_stopped: bool,
    pub evidence: Option<EvidenceState>,
    pub llr: Option<f64>,
    pub admission: Option<AdmissionDecision>,
    pub triage: Option<CandidateTriage>,
    pub drift_detected: bool,
    pub drift_report: Option<DriftReport>,
    pub tampered_paths: Vec<String>,
    pub reverted: bool,
    pub record: Option<LedgerRecord>,
    pub message: String,
    pub stderr_cas_sha256: Option<String>,
}

/// Headless driver backend for `run_round`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriverKind {
    Cmd,
    Claude,
    Codex,
    Gemini,
    Opencode,
    Pi,
}

impl FromStr for DriverKind {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cmd" | "standalone" | "shell" => Ok(Self::Cmd),
            "claude" | "claude-code" => Ok(Self::Claude),
            "codex" => Ok(Self::Codex),
            "gemini" | "gemini-cli" => Ok(Self::Gemini),
            "opencode" => Ok(Self::Opencode),
            "pi" => Ok(Self::Pi),
            other => bail!("unknown driver `{other}`"),
        }
    }
}

/// Options controlling `run_round` parallel worktree supervision.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunRoundOptions {
    pub workers: usize,
    pub round: Option<u32>,
    pub seed: u64,
    pub driver: DriverKind,
    pub cmd: Option<String>,
    pub worker_timeout_seconds: u64,
    pub near_threshold: f64,
    pub strict_near: bool,
    pub allow_review: bool,
}

impl Default for RunRoundOptions {
    fn default() -> Self {
        Self {
            workers: 1,
            round: None,
            seed: 42,
            driver: DriverKind::Cmd,
            cmd: None,
            worker_timeout_seconds: 600,
            near_threshold: default_near_threshold(),
            strict_near: false,
            allow_review: false,
        }
    }
}

/// Optional worker-emitted metadata read from `$DREAM_RSI_META_OUT` under the Dual Commit Contract.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct WorkerMetaOut {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub signature: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub core_operator: Option<String>,
    #[serde(default)]
    pub intervention_point: Option<String>,
    #[serde(default)]
    pub causal_chain: Option<String>,
    #[serde(default)]
    pub target_bottleneck: Option<String>,
    #[serde(default)]
    pub assumptions: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub route_family_id: Option<String>,
    #[serde(default)]
    pub origin: Option<Origin>,
    #[serde(default)]
    pub usage: Option<TokenUsage>,
}

/// Summary returned by `calibrate_baseline_noise` during cold-start workspace bootstrap.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BaselineCalibrationReport {
    pub candidate_id: String,
    pub samples: usize,
    pub noise_model_path: PathBuf,
    pub noise_model: NoiseModel,
}

/// Outcome of one worker slot in `run_round`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorkerSlotResult {
    pub slot: usize,
    pub role: Origin,
    pub parent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub focus_locus: Option<String>,
    pub lease_token: String,
    pub driver_exit_code: Option<i32>,
    pub auto_evaluated: bool,
    pub committed_candidate_id: Option<String>,
    pub eval_status: Option<EvalStatus>,
    #[serde(default)]
    pub deduplicated: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dedup_reason: Option<String>,
    pub mean_delta: Option<f64>,
    pub usage: Option<TokenUsage>,
    pub error: Option<String>,
}

/// Aggregate report returned by `run_round`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunRoundReport {
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    pub workers: usize,
    pub committed_count: usize,
    pub deduplicated_count: usize,
    pub failed_count: usize,
    pub selection: ParentSelectionReport,
    pub results: Vec<WorkerSlotResult>,
}

/// Discover and load `config.json` starting from `workspace`, checking
/// `<ancestor>/.dream-rsi/config.json` and `<git-common-dir>/dream-rsi/config.json`
/// consistently with `src/hook.rs`.
pub fn load_config(workspace: &Path) -> Result<(PathBuf, PathBuf, HarnessConfig)> {
    let start = if workspace.is_absolute() {
        workspace.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(workspace)
    };

    for ancestor in start.ancestors() {
        let local_state = ancestor.join(".dream-rsi");
        let local_cfg = local_state.join("config.json");
        if local_cfg.is_file() {
            let cfg = read_config_file(&local_cfg)?;
            return Ok((ancestor.to_path_buf(), local_state, cfg));
        }

        let dot_git = ancestor.join(".git");
        if dot_git.exists() {
            if let Some(common_dir) = git_common_dir(ancestor) {
                let git_state = common_dir.join("dream-rsi");
                let git_cfg = git_state.join("config.json");
                if git_cfg.is_file() {
                    let cfg = read_config_file(&git_cfg)?;
                    return Ok((ancestor.to_path_buf(), git_state, cfg));
                }
            }
            // Stop climbing at the enclosing Git root so parent repos cannot leak config.
            break;
        }
    }

    bail!(
        "dream-rsi config.json not found starting from {}; run `dream-rsi init` first",
        start.display()
    )
}

/// Initialize a Dream-RSI workspace, sealing `protected_paths`, snapshotting baseline
/// in `--no-git` mode, and optionally scaffolding opt-in agent adapter files.
///
/// Default `--targets standalone` writes ZERO agent dotfiles into the workspace.
pub fn init_workspace(
    workspace: &Path,
    mut cfg: HarnessConfig,
    targets: &[InitTarget],
) -> Result<InitReport> {
    cfg.validate()?;
    if cfg.seeds.is_empty() {
        cfg.seeds = default_seeds();
    }

    let ws_root = if workspace.is_absolute() {
        workspace.to_path_buf()
    } else {
        std::env::current_dir()
            .context("resolve current directory")?
            .join(workspace)
    };
    fs::create_dir_all(&ws_root)
        .with_context(|| format!("create workspace dir {}", ws_root.display()))?;

    let in_git = !cfg.no_git && is_git_repo(&ws_root);
    if !in_git {
        cfg.no_git = true;
    } else if cfg.baseline_rev.is_none() {
        cfg.baseline_rev = git_head_rev(&ws_root);
    }

    // Ensure configured evaluator_entrypoint is covered by protected_paths so sealing captures it.
    if let Some(ep) = cfg
        .evaluator_entrypoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let normalized_ep = ep.trim_start_matches("./").to_string();
        if ws_root.join(&normalized_ep).exists()
            && !cfg
                .protected_paths
                .iter()
                .any(|p| p.trim_start_matches("./") == normalized_ep)
        {
            cfg.protected_paths.push(normalized_ep);
        }
    }

    let state_dir = resolve_state_dir(&ws_root, cfg.no_git)?;
    fs::create_dir_all(&state_dir)
        .with_context(|| format!("create state dir {}", state_dir.display()))?;

    let config_path = state_dir.join("config.json");
    let cfg_bytes = serde_json::to_vec_pretty(&cfg).context("serialize harness config")?;
    write_file_creating_parents(&config_path, &cfg_bytes)?;

    let ledger_path = cfg.ledger_path(&state_dir);
    if !ledger_path.exists() {
        if let Some(parent) = ledger_path.parent() {
            fs::create_dir_all(parent)?;
        }
        File::create(&ledger_path)
            .with_context(|| format!("create empty ledger {}", ledger_path.display()))?;
    }

    let manifest = seal_protected_paths(&ws_root, &state_dir, &cfg.protected_paths)?;

    let baseline_snapshot_files = if cfg.no_git {
        let base_snap = state_dir.join("snapshots").join("baseline");
        let hashes = snapshot_workspace(&ws_root, &base_snap, &cfg.ignore_globs)?;
        let _ = fs::write(state_dir.join("current_snapshot"), "baseline");
        hashes.len()
    } else {
        0
    };

    let expanded_targets = expand_init_targets(targets);
    let mut files_written = Vec::new();
    let mut notes = Vec::new();

    for target in &expanded_targets {
        match target {
            InitTarget::Standalone => {}
            InitTarget::Skill => {
                scaffold_skill(&ws_root, &mut files_written)?;
                scaffold_agents_md(&ws_root, &mut files_written)?;
            }
            InitTarget::Mcp => {
                scaffold_mcp_json(&ws_root.join(".mcp.json"), &mut files_written)?;
                scaffold_mcp_json(&ws_root.join(".cursor/mcp.json"), &mut files_written)?;
                scaffold_mcp_json(
                    &ws_root.join(".agents/plugins/dream-rsi/mcp_config.json"),
                    &mut files_written,
                )?;
                notes.push(
                    "Codex MCP snippet for `.codex/config.toml`:\n[mcp_servers.dream-rsi]\ncommand = \"dream-rsi\"\nargs = [\"mcp\"]"
                        .to_string(),
                );
            }
            InitTarget::Claude => {
                scaffold_claude_settings(&ws_root, &mut files_written)?;
                scaffold_mcp_json(&ws_root.join(".mcp.json"), &mut files_written)?;
                scaffold_skill_at(
                    &ws_root.join(".claude/skills/dream-rsi/SKILL.md"),
                    &mut files_written,
                )?;
            }
            InitTarget::Codex => {
                scaffold_skill(&ws_root, &mut files_written)?;
                scaffold_codex_config(&ws_root, &mut files_written)?;
            }
            InitTarget::Gemini => {
                scaffold_gemini_settings(&ws_root, &mut files_written)?;
            }
            InitTarget::Antigravity => {
                scaffold_antigravity_hooks(&ws_root, &mut files_written)?;
                scaffold_mcp_json(
                    &ws_root.join(".agents/plugins/dream-rsi/mcp_config.json"),
                    &mut files_written,
                )?;
                scaffold_skill(&ws_root, &mut files_written)?;
            }
            InitTarget::Pi => {
                scaffold_pi_extension(&ws_root, &mut files_written)?;
            }
            InitTarget::All => {}
        }
    }

    Ok(InitReport {
        workspace_root: ws_root,
        state_dir,
        config_path,
        ledger_path,
        no_git: cfg.no_git,
        sealed_files: manifest.files.len(),
        baseline_snapshot_files,
        targets_applied: expanded_targets,
        files_written,
        notes,
    })
}

/// Select the next parent/role slot via `NicheArchive` + `allocate_parents`, build
/// an anti-anchored `< 4 KB` scoped brief, and optionally check out the assigned parent.
pub fn next_assignment(
    workspace: &Path,
    round_override: Option<u32>,
    checkout: bool,
    seed: u64,
) -> Result<NextAssignmentReport> {
    let (_workspace_root, state_dir, cfg) = load_config(workspace)?;
    let records = load_ledger_if_present(&cfg.ledger_path(&state_dir))?;
    let noise = load_noise_if_present(&cfg.noise_model_path(&state_dir))?;

    let latest_round = latest_task_round(&records, &cfg.task_id, &cfg.world_id);
    let round = round_override.unwrap_or_else(|| latest_round.saturating_add(1).max(1));

    let archive = NicheArchive::build(
        &records,
        &cfg.task_id,
        Some(&cfg.world_id),
        None,
        noise.as_ref(),
    );
    let selection = allocate_parents(&archive, &records, 1, round, seed, noise.as_ref());
    let slot = selection
        .slots
        .into_iter()
        .next()
        .context("parent allocator produced zero slots")?;

    let (brief, brief_markdown) = build_bounded_slot_brief(
        &records,
        &cfg,
        round,
        &slot,
        noise.as_ref(),
        MAX_SCOPED_BRIEF_BYTES,
    );

    let (checked_out, checkout_report) = if checkout {
        let target_id = slot
            .parent_id
            .as_deref()
            .or(cfg.baseline_candidate_id.as_deref())
            .unwrap_or("baseline");
        let report = checkout_candidate(workspace, target_id, false)?;
        (true, Some(report))
    } else {
        (false, None)
    };

    Ok(NextAssignmentReport {
        task_id: cfg.task_id,
        world_id: cfg.world_id,
        round,
        slot,
        archive_occupied_niches: archive.elites.len(),
        archive_k_target: archive.k_target,
        checked_out,
        checkout_report,
        brief,
        brief_markdown,
    })
}

/// Materialize a historical candidate (or `"baseline"`) into the workspace by
/// applying its stored CAS `.patch` onto `baseline_rev` (git mode) or restoring
/// its saved snapshot directory (`--no-git` mode).
pub fn checkout_candidate(
    workspace: &Path,
    candidate_id: &str,
    force: bool,
) -> Result<CheckoutReport> {
    let (workspace_root, state_dir, cfg) = load_config(workspace)?;
    let exec_dir = resolve_exec_dir(workspace, &workspace_root, &state_dir);

    if !cfg.no_git && is_git_repo(&exec_dir) {
        if !force {
            let status_out = git_command(&exec_dir)
                .args(["status", "--porcelain"])
                .output()
                .context("check git working tree cleanliness")?;
            if !status_out.status.success() {
                bail!(
                    "git status failed: {}",
                    String::from_utf8_lossy(&status_out.stderr).trim()
                );
            }
            if !String::from_utf8_lossy(&status_out.stdout)
                .trim()
                .is_empty()
            {
                bail!("working tree has uncommitted changes; commit/stash or pass force=true");
            }
        }

        let base_rev = cfg
            .baseline_rev
            .clone()
            .or_else(|| git_head_rev(&exec_dir))
            .unwrap_or_else(|| "HEAD".to_string());

        let reset_out = git_command(&exec_dir)
            .args(["reset", "--hard", &base_rev])
            .output()
            .with_context(|| format!("git reset --hard {base_rev}"))?;
        if !reset_out.status.success() {
            bail!(
                "git reset --hard {base_rev} failed: {}",
                String::from_utf8_lossy(&reset_out.stderr).trim()
            );
        }

        let is_baseline = candidate_id == "baseline"
            || cfg.baseline_candidate_id.as_deref() == Some(candidate_id);
        if is_baseline {
            return Ok(CheckoutReport {
                workspace_root: exec_dir,
                candidate_id: candidate_id.to_string(),
                mode: "git".to_string(),
                base_rev: Some(base_rev),
                patch_applied: false,
                restored_files: 0,
            });
        }

        let records = load_ledger_if_present(&cfg.ledger_path(&state_dir))?;
        let record = records
            .iter()
            .find(|r| r.candidate_id == candidate_id)
            .with_context(|| format!("candidate `{candidate_id}` not found in ledger"))?;

        let patch_sha = record
            .diff_sketch
            .as_ref()
            .map(|s| s.patch_sha256.as_str())
            .filter(|s| !s.is_empty())
            .or_else(|| {
                record
                    .artifact_hash
                    .as_deref()
                    .and_then(|h| h.strip_prefix("sha256:"))
            });

        let mut patch_applied = false;
        if let Some(sha) = patch_sha {
            if let Some(patch_bytes) = get_cas_object(&state_dir, sha, "patch")? {
                if !patch_bytes.is_empty() {
                    apply_git_patch(&exec_dir, &patch_bytes)?;
                    patch_applied = true;
                }
            }
        }

        Ok(CheckoutReport {
            workspace_root: exec_dir,
            candidate_id: candidate_id.to_string(),
            mode: "git".to_string(),
            base_rev: Some(base_rev),
            patch_applied,
            restored_files: 0,
        })
    } else {
        let snap_name = if candidate_id == "baseline"
            || cfg.baseline_candidate_id.as_deref() == Some(candidate_id)
        {
            "baseline"
        } else {
            candidate_id
        };
        let target_snap = state_dir.join("snapshots").join(snap_name);
        if !target_snap.is_dir() {
            bail!(
                "snapshot for candidate `{candidate_id}` not found at {}",
                target_snap.display()
            );
        }

        if !force {
            let current_name = fs::read_to_string(state_dir.join("current_snapshot"))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "baseline".to_string());
            let current_snap = state_dir.join("snapshots").join(&current_name);
            if current_snap.is_dir() {
                let dirty = diff_against_snapshot(&exec_dir, &current_snap, &cfg.ignore_globs)?;
                if !dirty.trim().is_empty() {
                    bail!("workspace has uncommitted edits relative to `{current_name}`; pass force=true to overwrite");
                }
            }
        }

        let restored = restore_snapshot_dir(&exec_dir, &target_snap, &cfg.ignore_globs)?;
        let _ = fs::write(state_dir.join("current_snapshot"), snap_name);

        Ok(CheckoutReport {
            workspace_root: exec_dir,
            candidate_id: candidate_id.to_string(),
            mode: "no_git_snapshot".to_string(),
            base_rev: None,
            patch_applied: false,
            restored_files: restored,
        })
    }
}

/// Progress callback invoked after each benchmark seed (`completed`, `total`, `message`).
pub type ProgressCallback<'a> = &'a dyn Fn(usize, usize, &str);

/// Execute the full 6-step transactional evaluation pipeline:
/// 1. Pre-run cryptographic protected-path check & restore on tamper
/// 2. Unified diff capture (git temp index or Myers snapshot) + CAS + Baker-Winnowing `DiffSketch`
/// 3. Pre-eval admission gate + in-flight sibling lease check under `ledger.lock`
/// 4. Parallel-safe `build_cmd` execution
/// 5. Serialized `bench.lock` AB-BA paired benchmarking against sealed evaluator + VA-SPRT early stop
/// 6. Post-run anti-tamper check + atomic hash-chain commit + triage + drift + optional revert
pub fn eval_workspace(
    workspace: &Path,
    req: EvalRequest,
    cancel: Option<&Arc<AtomicBool>>,
    on_progress: Option<ProgressCallback<'_>>,
) -> Result<EvalReceipt> {
    if req.name.trim().is_empty() {
        bail!("eval request `name` must not be empty");
    }

    let (workspace_root, state_dir, cfg) = load_config(workspace)?;
    let exec_dir = resolve_exec_dir(workspace, &workspace_root, &state_dir);
    let ledger_path = cfg.ledger_path(&state_dir);
    let noise = load_noise_if_present(&cfg.noise_model_path(&state_dir))?;

    if is_cancelled(cancel) {
        return Ok(cancelled_receipt(None, None, 0));
    }

    // Step 1: Pre-run cryptographic anti-tamper check.
    let tampered = verify_protected_paths(&exec_dir, &state_dir)?;
    if !tampered.is_empty() {
        return handle_tamper_abort(&exec_dir, &state_dir, &cfg, &req, tampered, None, 0);
    }

    // Step 2: Unified diff capture + CAS + structural DiffSketch.
    let (patch, base_hash) = capture_workspace_patch(&exec_dir, &state_dir, &cfg)?;
    let diff_sketch = extract_diff_sketch(&patch, base_hash.as_deref());
    let diff_lines = diff_lines_count(&patch);
    let (patch_sha, _patch_cas_path) = put_cas_object(&state_dir, "patch", patch.as_bytes())?;
    let artifact_hash = Some(format!("sha256:{patch_sha}"));

    let mechanism = build_mechanism_record(&req);
    let seeds = req
        .seeds_override
        .clone()
        .filter(|v| !v.is_empty())
        .unwrap_or_else(|| {
            if cfg.seeds.is_empty() {
                default_seeds()
            } else {
                cfg.seeds.clone()
            }
        });

    // Step 3: Pre-eval admission gate + in-flight sibling lease check under `ledger.lock`.
    let provided_lease_token = req.lease_token.clone();
    let active_lease_token = provided_lease_token
        .clone()
        .unwrap_or_else(|| next_unique_token("eval"));
    let owns_ephemeral_lease = provided_lease_token.is_none();

    enum GateOutcome {
        Proceed {
            round: u32,
            ordinal: u32,
            candidate_id: String,
            decision: AdmissionDecision,
        },
        Blocked {
            decision: AdmissionDecision,
        },
    }

    let gate = with_ledger_lock(&state_dir, || -> Result<GateOutcome> {
        let records = load_ledger_if_present(&ledger_path)?;
        let latest = latest_task_round(&records, &cfg.task_id, &cfg.world_id);
        let round = match req.round {
            Some(explicit) => explicit,
            None => {
                let mut r = latest.saturating_add(1).max(1);
                if let Some(pid) = req.parent_id.as_deref() {
                    if let Some(parent) = records.iter().find(|rec| {
                        rec.task_id == cfg.task_id
                            && rec.world_id == cfg.world_id
                            && rec.candidate_id == pid
                    }) {
                        if parent.round >= r {
                            r = parent.round.saturating_add(1);
                        }
                    }
                }
                r
            }
        };
        let ordinal = records
            .iter()
            .filter(|r| r.task_id == cfg.task_id && r.world_id == cfg.world_id && r.round == round)
            .count() as u32;

        let intake = CandidateIntake {
            candidate_id: req.candidate_id.clone(),
            task_id: cfg.task_id.clone(),
            world_id: cfg.world_id.clone(),
            round,
            day_index: req.day_index,
            ordinal,
            name: req.name.clone(),
            parent_id: req.parent_id.clone(),
            route_family_id: req.route_family_id.clone(),
            origin: req.origin,
            mechanism: mechanism.clone(),
            artifact_hash: artifact_hash.clone(),
            source: req.source.clone(),
            diff_sketch: Some(diff_sketch.clone()),
        };

        let policy = AdmissionPolicy {
            near_threshold: req.near_threshold,
            strict_near: req.strict_near,
        };
        let mut decision = decide_admission(&records, &intake, &policy);

        // Check in-flight sibling leases to stop concurrent workers from building identical patches.
        let leases = list_active_leases(&state_dir)?;
        let is_new_origin = matches!(
            req.origin,
            Origin::New | Origin::Combination | Origin::Unknown
        );
        for lease in leases {
            if lease.lease_token == active_lease_token || lease.committed_candidate_id.is_some() {
                continue;
            }
            if lease.patch_sha256.as_deref() == Some(patch_sha.as_str()) {
                decision.status = AdmissionStatus::Reject;
                decision.reasons.push(format!(
                    "in_flight_sibling_patch_collision:slot={}:lease={}",
                    lease.slot, lease.lease_token
                ));
            } else if is_new_origin
                && decision.normalized_signature.is_some()
                && lease.signature.as_deref().and_then(normalize_text)
                    == decision.normalized_signature
            {
                decision.status = AdmissionStatus::Reject;
                decision.reasons.push(format!(
                    "in_flight_sibling_signature_collision:slot={}:lease={}",
                    lease.slot, lease.lease_token
                ));
            }
        }

        if decision.status == AdmissionStatus::Reject
            || (decision.status == AdmissionStatus::Review && !req.allow_review)
        {
            return Ok(GateOutcome::Blocked { decision });
        }

        let ttl = cfg
            .eval_timeout_seconds
            .saturating_mul(seeds.len() as u64 + 3)
            .max(120);
        register_lease(
            &state_dir,
            WorkerLease {
                lease_token: active_lease_token.clone(),
                worker_pid: std::process::id(),
                slot: req.slot.unwrap_or(0),
                signature: decision.normalized_signature.clone(),
                patch_sha256: Some(patch_sha.clone()),
                expires_at_unix: current_unix_secs().saturating_add(ttl),
                committed_candidate_id: None,
            },
        )?;

        Ok(GateOutcome::Proceed {
            round,
            ordinal,
            candidate_id: decision.candidate_id.clone(),
            decision,
        })
    })?;

    let (round, ordinal, candidate_id, decision) = match gate {
        GateOutcome::Blocked { decision } => {
            let (status, exit_code, label) = match decision.status {
                AdmissionStatus::Reject => (
                    EvalStatus::AdmissionRejected,
                    2,
                    "candidate rejected by pre-eval admission gate",
                ),
                _ => (
                    EvalStatus::AdmissionReview,
                    3,
                    "candidate flagged for review by pre-eval admission gate (pass allow_review=true to proceed)",
                ),
            };
            let detail = if !decision.reasons.is_empty() {
                decision.reasons.join("; ")
            } else if !decision.warnings.is_empty() {
                decision.warnings.join("; ")
            } else {
                label.to_string()
            };
            return Ok(EvalReceipt {
                status,
                exit_code,
                candidate_id: Some(decision.candidate_id.clone()),
                patch_sha256: Some(patch_sha),
                diff_lines,
                mean_delta: None,
                seeds_run: 0,
                early_stopped: false,
                evidence: None,
                llr: None,
                admission: Some(decision),
                triage: None,
                drift_detected: false,
                drift_report: None,
                tampered_paths: Vec::new(),
                reverted: false,
                record: None,
                message: format!("{label}: {detail}"),
                stderr_cas_sha256: None,
            });
        }
        GateOutcome::Proceed {
            round,
            ordinal,
            candidate_id,
            decision,
        } => (round, ordinal, candidate_id, decision),
    };

    // Guard releases an auto-generated ephemeral lease if we unwind before commit.
    let mut lease_cleanup = LeaseGuard {
        state_dir: state_dir.clone(),
        lease_token: active_lease_token.clone(),
        release_on_drop: owns_ephemeral_lease,
    };

    if is_cancelled(cancel) {
        return Ok(cancelled_receipt(
            Some(candidate_id),
            Some(patch_sha),
            diff_lines,
        ));
    }

    let normalized_usage = req.usage.clone().map(TokenUsage::normalized);

    // Step 4: Parallel-safe build outside bench.lock.
    if let Some(build_cmd) = cfg
        .build_cmd
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let build_env = vec![
            ("DREAM_RSI_CANDIDATE_ID".to_string(), candidate_id.clone()),
            ("DREAM_RSI_ROUND".to_string(), round.to_string()),
            (
                "DREAM_RSI_STATE_DIR".to_string(),
                state_dir.to_string_lossy().into_owned(),
            ),
        ];
        let build_out = run_shell_command_piped(
            build_cmd,
            &exec_dir,
            &build_env,
            cfg.eval_timeout_seconds,
            cancel,
        )?;
        if build_out.cancelled {
            return Ok(cancelled_receipt(
                Some(candidate_id),
                Some(patch_sha),
                diff_lines,
            ));
        }
        if !build_out.success() {
            let log_payload = format!(
                "exit_code={:?} timed_out={}\n--- stderr ---\n{}\n--- stdout ---\n{}\n",
                build_out.exit_code, build_out.timed_out, build_out.stderr, build_out.stdout
            );
            let (stderr_sha, _) = put_cas_object(&state_dir, "log", log_payload.as_bytes())?;

            let mut eval = EvaluationRecord {
                id: format!("{candidate_id}:build"),
                metric_name: cfg.metric_name.clone(),
                round: Some(round),
                day_index: req.day_index,
                delta: None,
                eval_calls_attempted: Some(0),
                eval_calls_billed: Some(0),
                failed_calls: Some(1),
                wall_seconds: Some(build_out.elapsed_secs),
                ..EvaluationRecord::default()
            };
            attach_token_usage(&mut eval, normalized_usage.as_ref());

            let mut record = build_ledger_record(
                &cfg,
                &req,
                &candidate_id,
                round,
                ordinal,
                mechanism,
                artifact_hash,
                diff_lines,
                diff_sketch,
                vec![eval],
                false,
                "fixable".to_string(),
                None,
            );
            let all_records = append_record_locked(&ledger_path, Some(&state_dir), &mut record)?;
            if owns_ephemeral_lease {
                let _ = release_lease(&state_dir, &active_lease_token);
            } else {
                let _ = mark_lease_committed(&state_dir, &active_lease_token, &record.candidate_id);
            }
            lease_cleanup.release_on_drop = false;

            let triage =
                extract_candidate_triage(&all_records, &cfg, &record.candidate_id, noise.as_ref());
            let msg = if build_out.timed_out {
                format!("build_cmd timed out after {}s", cfg.eval_timeout_seconds)
            } else {
                format!(
                    "build_cmd failed with exit code {:?}: {}",
                    build_out.exit_code,
                    summarize_tail(&build_out.stderr, &build_out.stdout)
                )
            };
            return Ok(EvalReceipt {
                status: EvalStatus::BuildFailed,
                exit_code: 1,
                candidate_id: Some(record.candidate_id.clone()),
                patch_sha256: Some(patch_sha),
                diff_lines,
                mean_delta: None,
                seeds_run: 0,
                early_stopped: false,
                evidence: None,
                llr: None,
                admission: Some(decision),
                triage,
                drift_detected: false,
                drift_report: None,
                tampered_paths: Vec::new(),
                reverted: false,
                record: Some(record),
                message: msg,
                stderr_cas_sha256: Some(stderr_sha),
            });
        }
    }

    // Step 5: Serialized interference-free AB-BA paired benchmarking under `bench.lock`.
    let mut evaluations = Vec::new();
    let mut numeric_deltas = Vec::new();
    let mut early_stopped = false;
    let mut last_evidence: Option<EvidenceState> = None;
    let mut last_llr: Option<f64> = None;
    let mut eval_error_msg: Option<String> = None;
    let mut eval_stderr_sha: Option<String> = None;
    let mut was_cancelled = false;
    let seq_cfg = SequentialConfig::default();

    with_bench_lock(&state_dir, || -> Result<()> {
        for (seed_idx, seed) in seeds.iter().enumerate() {
            if is_cancelled(cancel) {
                was_cancelled = true;
                break;
            }
            let order = if seed_idx % 2 == 0 { "AB" } else { "BA" };
            let seed_res = run_abba_seed(
                &exec_dir,
                &state_dir,
                &cfg,
                &candidate_id,
                seed,
                order,
                cancel,
            )?;

            match seed_res {
                SeedRunOutcome::Cancelled => {
                    was_cancelled = true;
                    break;
                }
                SeedRunOutcome::Failed {
                    message,
                    log_payload,
                    elapsed_secs,
                } => {
                    let (sha, _) = put_cas_object(&state_dir, "log", log_payload.as_bytes())?;
                    eval_stderr_sha = Some(sha);
                    eval_error_msg = Some(message);
                    let mut failed_eval = EvaluationRecord {
                        id: format!("{candidate_id}:e{seed_idx}"),
                        metric_name: cfg.metric_name.clone(),
                        seed: Some(seed.clone()),
                        round: Some(round),
                        day_index: req.day_index,
                        delta: None,
                        eval_calls_attempted: Some(1),
                        eval_calls_billed: Some(1),
                        failed_calls: Some(1),
                        wall_seconds: Some(elapsed_secs),
                        pairing: PairingSchedule::AbbaInterleaved,
                        ..EvaluationRecord::default()
                    };
                    if seed_idx == 0 {
                        attach_token_usage(&mut failed_eval, normalized_usage.as_ref());
                    }
                    evaluations.push(failed_eval);
                    break;
                }
                SeedRunOutcome::Measured {
                    parsed,
                    elapsed_secs,
                } => {
                    let mut ev = EvaluationRecord {
                        id: format!("{candidate_id}:e{seed_idx}"),
                        metric_name: cfg.metric_name.clone(),
                        seed: Some(seed.clone()),
                        round: Some(round),
                        day_index: req.day_index,
                        value: parsed.value,
                        baseline_value: parsed.baseline_value,
                        delta: parsed.delta,
                        eval_calls_attempted: Some(1),
                        eval_calls_billed: Some(1),
                        failed_calls: Some(0),
                        wall_seconds: Some(elapsed_secs),
                        case_deltas: parsed.case_deltas,
                        regime_deltas: parsed.regime_deltas,
                        pairing: PairingSchedule::AbbaInterleaved,
                        peak_memory_mb: parsed.peak_memory_mb,
                        ..EvaluationRecord::default()
                    };
                    if seed_idx == 0 {
                        attach_token_usage(&mut ev, normalized_usage.as_ref());
                    }
                    if let Some(d) = ev.resolved_delta().filter(|v| v.is_finite()) {
                        numeric_deltas.push(d);
                    }
                    evaluations.push(ev);

                    if let Some(cb) = on_progress {
                        cb(
                            seed_idx + 1,
                            seeds.len(),
                            &format!("seed `{seed}` ({order}) completed"),
                        );
                    }

                    let has_intraprobe_crn_df = evaluations.iter().any(|e| {
                        e.pairing == PairingSchedule::AbbaInterleaved && e.case_deltas.len() >= 4
                    });
                    let (ev_state, llr) = classify_evidence_va_sprt(
                        &numeric_deltas,
                        has_intraprobe_crn_df,
                        cfg.min_gain,
                        noise.as_ref(),
                        &seq_cfg,
                    );
                    last_evidence = Some(ev_state.clone());
                    last_llr = llr;

                    if matches!(
                        ev_state,
                        EvidenceState::Gain { .. } | EvidenceState::NoGain { .. }
                    ) {
                        early_stopped = seed_idx + 1 < seeds.len();
                        break;
                    }
                }
            }
        }
        Ok(())
    })?;

    if was_cancelled {
        return Ok(cancelled_receipt(
            Some(candidate_id),
            Some(patch_sha),
            diff_lines,
        ));
    }

    // Post-run cryptographic anti-tamper check before committing results.
    let post_tampered = verify_protected_paths(&exec_dir, &state_dir)?;
    if !post_tampered.is_empty() {
        return handle_tamper_abort(
            &exec_dir,
            &state_dir,
            &cfg,
            &req,
            post_tampered,
            Some(patch_sha),
            diff_lines,
        );
    }

    // Step 6: Atomic hash-chain commit + triage + drift + optional revert.
    let seeds_run = evaluations.len();
    let mean_delta = (!numeric_deltas.is_empty())
        .then(|| numeric_deltas.iter().sum::<f64>() / numeric_deltas.len() as f64);

    let (rejected, fail_class, final_status, exit_code) = if numeric_deltas.is_empty() {
        (false, "fixable".to_string(), EvalStatus::EvaluatorFailed, 1)
    } else if matches!(last_evidence, Some(EvidenceState::NoGain { .. })) {
        (true, "no_gain".to_string(), EvalStatus::Committed, 0)
    } else {
        (false, "unknown".to_string(), EvalStatus::Committed, 0)
    };

    let mut record = build_ledger_record(
        &cfg,
        &req,
        &candidate_id,
        round,
        ordinal,
        mechanism,
        artifact_hash,
        diff_lines,
        diff_sketch,
        evaluations,
        rejected,
        fail_class,
        None,
    );

    let all_records = append_record_locked(&ledger_path, Some(&state_dir), &mut record)?;
    if owns_ephemeral_lease {
        let _ = release_lease(&state_dir, &active_lease_token);
    } else {
        let _ = mark_lease_committed(&state_dir, &active_lease_token, &record.candidate_id);
    }
    lease_cleanup.release_on_drop = false;

    if cfg.no_git {
        let cand_snap = state_dir.join("snapshots").join(&record.candidate_id);
        let _ = snapshot_workspace(&exec_dir, &cand_snap, &cfg.ignore_globs)?;
        let _ = fs::write(state_dir.join("current_snapshot"), &record.candidate_id);
    }

    let triage = extract_candidate_triage(&all_records, &cfg, &record.candidate_id, noise.as_ref());
    let drift_report = analyze_drift(&all_records, noise.as_ref());
    let drift_detected = drift_report
        .groups
        .iter()
        .any(|g| g.status == DriftStatus::DriftDetected);

    let mut reverted = false;
    if cfg.revert_on_reject && record.rejected {
        let revert_target = req.parent_id.as_deref().unwrap_or("baseline");
        if checkout_candidate(&exec_dir, revert_target, true).is_ok() {
            reverted = true;
        }
    }

    let message = match final_status {
        EvalStatus::EvaluatorFailed => eval_error_msg
            .unwrap_or_else(|| "evaluator produced no finite numeric delta".to_string()),
        _ => format!(
            "committed `{}` (seq={}, seeds={}, mean_delta={}, early_stopped={})",
            record.candidate_id,
            record.seq.unwrap_or_default(),
            seeds_run,
            mean_delta
                .map(|d| format!("{d:.3}"))
                .unwrap_or_else(|| "-".to_string()),
            early_stopped
        ),
    };

    Ok(EvalReceipt {
        status: final_status,
        exit_code,
        candidate_id: Some(record.candidate_id.clone()),
        patch_sha256: Some(patch_sha),
        diff_lines,
        mean_delta,
        seeds_run,
        early_stopped,
        evidence: last_evidence,
        llr: last_llr,
        admission: Some(decision),
        triage,
        drift_detected,
        drift_report: Some(drift_report),
        tampered_paths: Vec::new(),
        reverted,
        record: Some(record),
        message,
        stderr_cas_sha256: eval_stderr_sha,
    })
}

/// Supervise `opts.workers` parallel isolated worktrees for one exploration round,
/// supporting standalone `--cmd` mutators and multi-agent headless drivers with the
/// Dual Commit Contract (auto-`eval` on dirty exit `0` when no lease commit occurred).
pub fn run_round(workspace: &Path, opts: RunRoundOptions) -> Result<RunRoundReport> {
    let workers = opts.workers.max(1);
    if opts.driver == DriverKind::Cmd
        && opts.cmd.as_deref().map(str::trim).is_none_or(str::is_empty)
    {
        bail!("run_round with driver `cmd` requires a non-empty `cmd` command string");
    }

    let (workspace_root, state_dir, cfg) = load_config(workspace)?;
    let records = load_ledger_if_present(&cfg.ledger_path(&state_dir))?;
    let noise = load_noise_if_present(&cfg.noise_model_path(&state_dir))?;
    let latest = latest_task_round(&records, &cfg.task_id, &cfg.world_id);
    let round = opts
        .round
        .unwrap_or_else(|| latest.saturating_add(1).max(1));

    let archive = NicheArchive::build(
        &records,
        &cfg.task_id,
        Some(&cfg.world_id),
        None,
        noise.as_ref(),
    );
    let selection = allocate_parents(
        &archive,
        &records,
        workers,
        round,
        opts.seed,
        noise.as_ref(),
    );

    let worktrees_root = state_dir.join("worktrees");
    fs::create_dir_all(&worktrees_root)
        .with_context(|| format!("create worktrees root {}", worktrees_root.display()))?;

    let in_git = !cfg.no_git && is_git_repo(&workspace_root);
    let common_dir = in_git.then(|| git_common_dir(&workspace_root)).flatten();
    let git_wt_lock = Mutex::new(());

    // Pre-partition structural workspace focus loci so parallel slots (including cold-start
    // multi-GEN rounds) target distinct code regions instead of colliding on the same edit.
    let discovered_loci =
        discover_workspace_focus_loci(&workspace_root, &cfg, &records, selection.slots.len());
    let slot_assignments: Vec<(Option<String>, Vec<String>)> = selection
        .slots
        .iter()
        .enumerate()
        .map(|(idx, slot)| {
            let own_focus = discovered_loci.get(idx).cloned();
            let peers: Vec<String> = selection
                .slots
                .iter()
                .enumerate()
                .filter(|(other_idx, _)| *other_idx != idx)
                .map(|(other_idx, other)| {
                    let target = other
                        .parent_id
                        .as_deref()
                        .or_else(|| discovered_loci.get(other_idx).map(String::as_str))
                        .unwrap_or("unassigned");
                    format!("slot-{}({}:{})", other.slot, origin_str(other.role), target)
                })
                .collect();
            let _ = slot;
            (own_focus, peers)
        })
        .collect();

    let mut slot_results: Vec<WorkerSlotResult> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(selection.slots.len());
        for (idx, slot) in selection.slots.iter().enumerate() {
            let ws_root_ref = &workspace_root;
            let state_dir_ref = &state_dir;
            let cfg_ref = &cfg;
            let records_ref = &records;
            let noise_ref = noise.as_ref();
            let opts_ref = &opts;
            let common_dir_ref = common_dir.as_deref();
            let git_lock_ref = &git_wt_lock;
            let focus_ref = slot_assignments[idx].0.as_deref();
            let peers_ref = slot_assignments[idx].1.as_slice();

            handles.push(scope.spawn(move || {
                execute_worker_slot(
                    ws_root_ref,
                    state_dir_ref,
                    cfg_ref,
                    records_ref,
                    noise_ref,
                    slot,
                    workers,
                    focus_ref,
                    peers_ref,
                    round,
                    in_git,
                    common_dir_ref,
                    opts_ref,
                    git_lock_ref,
                )
            }));
        }

        let mut out = Vec::with_capacity(handles.len());
        for handle in handles {
            match handle.join() {
                Ok(res) => out.push(res),
                Err(_) => out.push(WorkerSlotResult {
                    slot: usize::MAX,
                    role: Origin::Unknown,
                    parent_id: None,
                    focus_locus: None,
                    lease_token: String::new(),
                    driver_exit_code: None,
                    auto_evaluated: false,
                    committed_candidate_id: None,
                    eval_status: None,
                    deduplicated: false,
                    dedup_reason: None,
                    mean_delta: None,
                    usage: None,
                    error: Some("worker slot thread panicked".to_string()),
                }),
            }
        }
        out
    });

    slot_results.sort_by_key(|r| r.slot);

    let committed_count = slot_results
        .iter()
        .filter(|r| r.eval_status == Some(EvalStatus::Committed))
        .count();
    let deduplicated_count = slot_results.iter().filter(|r| r.deduplicated).count();
    let failed_count = slot_results
        .iter()
        .filter(|r| r.error.is_some() && !r.deduplicated)
        .count();

    Ok(RunRoundReport {
        task_id: cfg.task_id,
        world_id: cfg.world_id,
        round,
        workers,
        committed_count,
        deduplicated_count,
        failed_count,
        selection,
        results: slot_results,
    })
}

/// Run `replicates` baseline evaluations against the sealed evaluator during cold-start
/// initialization, append a genesis `"baseline-calibration"` record to the hash-chained
/// ledger, and save `<state_dir>/noise.json`.
pub fn calibrate_baseline_noise(
    workspace: &Path,
    replicates: usize,
) -> Result<BaselineCalibrationReport> {
    if replicates < 2 {
        bail!("--calibrate-baseline requires at least 2 replicates (got {replicates})");
    }
    let (workspace_root, state_dir, cfg) = load_config(workspace)?;
    let exec_dir = resolve_exec_dir(workspace, &workspace_root, &state_dir);
    let tampered = verify_protected_paths(&exec_dir, &state_dir)?;
    if !tampered.is_empty() {
        restore_protected_paths(&exec_dir, &state_dir, &tampered)?;
        bail!(
            "protected paths were modified before baseline calibration and have been restored: {}",
            tampered.join(", ")
        );
    }

    let seeds = if cfg.seeds.is_empty() {
        default_seeds()
    } else {
        cfg.seeds.clone()
    };

    let mut raw_readings: Vec<(String, ParsedEvalOutput, f64)> = Vec::with_capacity(replicates);
    with_bench_lock(&state_dir, || -> Result<()> {
        for idx in 0..replicates {
            let seed = &seeds[idx % seeds.len()];
            let order = if idx % 2 == 0 { "AB" } else { "BA" };
            let outcome = run_abba_seed(
                &exec_dir,
                &state_dir,
                &cfg,
                "baseline-calibration",
                seed,
                order,
                None,
            )?;
            match outcome {
                SeedRunOutcome::Measured {
                    parsed,
                    elapsed_secs,
                } => raw_readings.push((seed.clone(), parsed, elapsed_secs)),
                SeedRunOutcome::Failed { message, .. } => {
                    bail!("baseline calibration replicate {idx} failed: {message}");
                }
                SeedRunOutcome::Cancelled => bail!("baseline calibration cancelled"),
            }
        }
        Ok(())
    })?;

    // Derive paired zero-centered baseline deltas when only raw values exist, or use explicit deltas.
    let explicit_deltas: Vec<Option<f64>> = raw_readings.iter().map(|(_, p, _)| p.delta).collect();
    let sample_deltas: Vec<f64> = if explicit_deltas.iter().all(Option::is_some) {
        explicit_deltas.into_iter().flatten().collect()
    } else {
        let vals: Vec<f64> = raw_readings
            .iter()
            .filter_map(|(_, p, _)| p.value.or(p.delta))
            .collect();
        if vals.len() < 2 {
            bail!("baseline calibration evaluator did not emit at least 2 numeric values");
        }
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        vals.into_iter().map(|v| v - mean).collect()
    };

    let mut noise = calibrate_noise(&sample_deltas)?;
    let candidate_id = format!("{}-baseline-cal", cfg.task_id);
    noise.source_task_id = Some(cfg.task_id.clone());
    noise.source_world_id = Some(cfg.world_id.clone());
    noise.source_candidate_id = Some(candidate_id.clone());

    let evaluations: Vec<EvaluationRecord> = raw_readings
        .iter()
        .enumerate()
        .map(|(idx, (seed, parsed, elapsed))| EvaluationRecord {
            id: format!("{candidate_id}:e{idx}"),
            metric_name: cfg.metric_name.clone(),
            seed: Some(seed.clone()),
            round: Some(1),
            value: parsed.value,
            baseline_value: parsed.baseline_value,
            delta: Some(sample_deltas[idx]),
            cost_units: 1.0,
            eval_calls_attempted: Some(1),
            eval_calls_billed: Some(1),
            failed_calls: Some(0),
            wall_seconds: Some(*elapsed),
            case_deltas: parsed.case_deltas.clone(),
            regime_deltas: parsed.regime_deltas.clone(),
            pairing: PairingSchedule::AbbaInterleaved,
            peak_memory_mb: parsed.peak_memory_mb,
            ..EvaluationRecord::default()
        })
        .collect();

    let mut record = LedgerRecord {
        schema_version: CURRENT_SCHEMA_VERSION,
        candidate_id: candidate_id.clone(),
        task_id: cfg.task_id.clone(),
        world_id: cfg.world_id.clone(),
        round: 1,
        day_index: Some(1),
        ordinal: 0,
        name: "baseline-calibration".to_string(),
        parent_id: None,
        route_family_id: Some("fam-baseline".to_string()),
        origin: Origin::New,
        mechanism: MechanismRecord {
            signature: Some("baseline-calibration".to_string()),
            description: Some(
                "frozen baseline repeat measurements for noise calibration".to_string(),
            ),
            core_operator: Some("baseline".to_string()),
            provenance: MechanismProvenance::Explicit,
            ..MechanismRecord::default()
        },
        evaluations,
        submitted: false,
        rejected: false,
        fail_class: "baseline_calibration".to_string(),
        source: Some("init_calibrate_baseline".to_string()),
        artifact_hash: cfg.baseline_rev.clone(),
        seq: None,
        prev_hash: None,
        record_hash: None,
        actor: Some("dream-rsi-init".to_string()),
        recorded_at: Some(utc_iso8601_now()),
        migration_notes: Vec::new(),
        inspiration_ids: Vec::new(),
        diff_lines: Some(0),
        diff_sketch: None,
        failure_genealogy: None,
        selection_propensity: None,
        niche_id: None,
    };

    let ledger_path = cfg.ledger_path(&state_dir);
    let existing = load_ledger_if_present(&ledger_path)?;
    if !existing.iter().any(|r| r.candidate_id == candidate_id) {
        append_record_locked(&ledger_path, Some(&state_dir), &mut record)?;
    }

    let noise_path = cfg.noise_model_path(&state_dir);
    write_file_creating_parents(&noise_path, &serde_json::to_vec_pretty(&noise)?)?;

    Ok(BaselineCalibrationReport {
        candidate_id,
        samples: sample_deltas.len(),
        noise_model_path: noise_path,
        noise_model: noise,
    })
}

/// Build the exact executable + argument vector for a headless multi-agent driver
/// (incorporating Fix 5B/5C: Claude `--allowedTools`, Codex `--add-dir <git-common-dir>`).
pub fn build_driver_command_args(
    driver: DriverKind,
    custom_cmd: Option<&str>,
    worktree: &Path,
    git_common: Option<&Path>,
    brief_prompt: &str,
) -> Result<(String, Vec<String>)> {
    match driver {
        DriverKind::Cmd => {
            let cmd_str = custom_cmd
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .context("driver `cmd` requires a non-empty command string")?;
            #[cfg(unix)]
            {
                Ok((
                    "sh".to_string(),
                    vec!["-c".to_string(), cmd_str.to_string()],
                ))
            }
            #[cfg(not(unix))]
            {
                Ok((
                    "cmd".to_string(),
                    vec!["/C".to_string(), cmd_str.to_string()],
                ))
            }
        }
        DriverKind::Claude => Ok((
            "claude".to_string(),
            vec![
                "-p".to_string(),
                brief_prompt.to_string(),
                "--output-format".to_string(),
                "json".to_string(),
                "--no-session-persistence".to_string(),
                "--permission-mode".to_string(),
                "acceptEdits".to_string(),
                "--allowedTools".to_string(),
                "Read,Edit,Write,Glob,Grep,Bash(dream-rsi *),mcp__dream-rsi__*".to_string(),
            ],
        )),
        DriverKind::Codex => {
            let mut args = vec![
                "exec".to_string(),
                "--json".to_string(),
                "--ephemeral".to_string(),
                "-C".to_string(),
                worktree.to_string_lossy().into_owned(),
                "-s".to_string(),
                "workspace-write".to_string(),
            ];
            if let Some(common) = git_common {
                args.push("--add-dir".to_string());
                args.push(common.to_string_lossy().into_owned());
            }
            args.push(brief_prompt.to_string());
            Ok(("codex".to_string(), args))
        }
        DriverKind::Gemini => Ok((
            "gemini".to_string(),
            vec![
                "-p".to_string(),
                brief_prompt.to_string(),
                "--output-format".to_string(),
                "json".to_string(),
                "--approval-mode".to_string(),
                "auto_edit".to_string(),
            ],
        )),
        DriverKind::Opencode => Ok((
            "opencode".to_string(),
            vec![
                "run".to_string(),
                "--format".to_string(),
                "json".to_string(),
                "--auto".to_string(),
                "--archived".to_string(),
                brief_prompt.to_string(),
            ],
        )),
        DriverKind::Pi => Ok((
            "pi".to_string(),
            vec![
                "--mode".to_string(),
                "json".to_string(),
                "-p".to_string(),
                "--no-session".to_string(),
                brief_prompt.to_string(),
            ],
        )),
    }
}

/// Parse provider-specific headless CLI JSON/JSONL stdout into normalized `TokenUsage`.
///
/// Implements Fix 5A for Claude/Anthropic (`input_tokens = input + cache_creation + cache_read`)
/// so `cache_read_input_tokens <= input_tokens` always holds under `LedgerRecord::validate()`.
pub fn parse_driver_token_usage(driver: DriverKind, stdout: &str) -> Option<TokenUsage> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }

    match driver {
        DriverKind::Cmd => None,
        DriverKind::Claude => parse_claude_usage(trimmed),
        DriverKind::Codex => parse_codex_usage(trimmed),
        DriverKind::Gemini => parse_gemini_usage(trimmed),
        DriverKind::Pi | DriverKind::Opencode => parse_pi_or_generic_usage(trimmed),
    }
    .filter(TokenUsage::has_any)
    .map(TokenUsage::normalized)
}

/// Parse Claude Code `--output-format json` token usage, summing
/// `input_tokens = input + cache_creation_input_tokens + cache_read_input_tokens` (Fix 5A).
fn parse_claude_usage(raw: &str) -> Option<TokenUsage> {
    let values = parse_json_or_jsonl(raw);
    for val in values.iter().rev() {
        let usage = val
            .get("usage")
            .or_else(|| val.get("result").and_then(|r| r.get("usage")))
            .or_else(|| val.get("message").and_then(|m| m.get("usage")));
        if let Some(u) = usage.and_then(Value::as_object) {
            let base_in = u.get("input_tokens").and_then(Value::as_u64).unwrap_or(0);
            let cache_create = u
                .get("cache_creation_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let cache_read = u
                .get("cache_read_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let output = u.get("output_tokens").and_then(Value::as_u64);
            let total_in = base_in
                .saturating_add(cache_create)
                .saturating_add(cache_read);
            let has_in = u.contains_key("input_tokens")
                || u.contains_key("cache_creation_input_tokens")
                || u.contains_key("cache_read_input_tokens");
            return Some(TokenUsage {
                input_tokens: has_in.then_some(total_in),
                cache_read_input_tokens: u
                    .contains_key("cache_read_input_tokens")
                    .then_some(cache_read),
                output_tokens: output,
                reasoning_output_tokens: u.get("reasoning_output_tokens").and_then(Value::as_u64),
            });
        }
    }
    None
}

/// Parse Codex `exec --json` JSONL stream, summing `turn.completed` `usage` objects.
fn parse_codex_usage(raw: &str) -> Option<TokenUsage> {
    let values = parse_json_or_jsonl(raw);
    let mut total_in = 0u64;
    let mut total_cache = 0u64;
    let mut total_out = 0u64;
    let mut total_reason = 0u64;
    let mut saw_in = false;
    let mut saw_cache = false;
    let mut saw_out = false;
    let mut saw_reason = false;

    for val in &values {
        let is_turn = val.get("type").and_then(Value::as_str) == Some("turn.completed");
        if !is_turn && values.len() > 1 {
            continue;
        }
        let Some(u) = val.get("usage").and_then(Value::as_object) else {
            continue;
        };
        if let Some(v) = u.get("input_tokens").and_then(Value::as_u64) {
            total_in = total_in.saturating_add(v);
            saw_in = true;
        }
        if let Some(v) = u
            .get("cached_input_tokens")
            .or_else(|| u.get("cache_read_input_tokens"))
            .and_then(Value::as_u64)
        {
            total_cache = total_cache.saturating_add(v);
            saw_cache = true;
        }
        if let Some(v) = u.get("output_tokens").and_then(Value::as_u64) {
            total_out = total_out.saturating_add(v);
            saw_out = true;
        }
        if let Some(v) = u
            .get("reasoning_output_tokens")
            .or_else(|| {
                u.get("output_tokens_details")
                    .and_then(|d| d.get("reasoning_tokens"))
            })
            .and_then(Value::as_u64)
        {
            total_reason = total_reason.saturating_add(v);
            saw_reason = true;
        }
    }

    (saw_in || saw_cache || saw_out || saw_reason).then_some(TokenUsage {
        input_tokens: saw_in.then_some(total_in),
        cache_read_input_tokens: saw_cache.then_some(total_cache),
        output_tokens: saw_out.then_some(total_out),
        reasoning_output_tokens: saw_reason.then_some(total_reason),
    })
}

/// Parse Gemini CLI `--output-format json` `stats.models.*.tokens` object tolerantly.
fn parse_gemini_usage(raw: &str) -> Option<TokenUsage> {
    let values = parse_json_or_jsonl(raw);
    for val in values.iter().rev() {
        let Some(models) = val
            .get("stats")
            .and_then(|s| s.get("models"))
            .and_then(Value::as_object)
        else {
            continue;
        };
        let mut total_in = 0u64;
        let mut total_cache = 0u64;
        let mut total_out = 0u64;
        let mut total_reason = 0u64;
        let mut saw_in = false;
        let mut saw_cache = false;
        let mut saw_out = false;
        let mut saw_reason = false;

        for model_val in models.values() {
            let Some(tokens) = model_val.get("tokens").and_then(Value::as_object) else {
                continue;
            };
            if let Some(v) = tokens
                .get("prompt")
                .or_else(|| tokens.get("input"))
                .or_else(|| tokens.get("input_tokens"))
                .and_then(Value::as_u64)
            {
                total_in = total_in.saturating_add(v);
                saw_in = true;
            }
            if let Some(v) = tokens
                .get("cached")
                .or_else(|| tokens.get("cache_read_input_tokens"))
                .and_then(Value::as_u64)
            {
                total_cache = total_cache.saturating_add(v);
                saw_cache = true;
            }
            if let Some(v) = tokens
                .get("candidates")
                .or_else(|| tokens.get("output"))
                .or_else(|| tokens.get("output_tokens"))
                .and_then(Value::as_u64)
            {
                total_out = total_out.saturating_add(v);
                saw_out = true;
            }
            if let Some(v) = tokens
                .get("thoughts")
                .or_else(|| tokens.get("reasoning"))
                .and_then(Value::as_u64)
            {
                total_reason = total_reason.saturating_add(v);
                saw_reason = true;
            }
        }
        if saw_in || saw_cache || saw_out || saw_reason {
            return Some(TokenUsage {
                input_tokens: saw_in.then_some(total_in),
                cache_read_input_tokens: saw_cache.then_some(total_cache),
                output_tokens: saw_out.then_some(total_out),
                reasoning_output_tokens: saw_reason.then_some(total_reason),
            });
        }
    }
    None
}

/// Parse `pi --mode json` or `opencode run --format json` usage tolerating both
/// camelCase (`cacheRead`/`cacheWrite`) and snake_case (`cache_read`/`cache_write`).
fn parse_pi_or_generic_usage(raw: &str) -> Option<TokenUsage> {
    let values = parse_json_or_jsonl(raw);
    let mut total_in = 0u64;
    let mut total_cache = 0u64;
    let mut total_out = 0u64;
    let mut total_reason = 0u64;
    let mut saw_any = false;

    for val in &values {
        let usage = val
            .get("usage")
            .or_else(|| val.get("message").and_then(|m| m.get("usage")))
            .or_else(|| val.get("tokens"));
        let Some(u) = usage.and_then(Value::as_object) else {
            continue;
        };
        let base_in = u
            .get("input")
            .or_else(|| u.get("input_tokens"))
            .or_else(|| u.get("inputTokens"))
            .and_then(Value::as_u64);
        let cache_write = u
            .get("cacheWrite")
            .or_else(|| u.get("cache_write"))
            .or_else(|| u.get("cache_creation_input_tokens"))
            .and_then(Value::as_u64)
            .unwrap_or(0);
        let cache_read = u
            .get("cacheRead")
            .or_else(|| u.get("cache_read"))
            .or_else(|| u.get("cache_read_input_tokens"))
            .and_then(Value::as_u64);
        let out = u
            .get("output")
            .or_else(|| u.get("output_tokens"))
            .or_else(|| u.get("outputTokens"))
            .and_then(Value::as_u64);
        let reason = u
            .get("reasoning")
            .or_else(|| u.get("reasoning_output_tokens"))
            .and_then(Value::as_u64);

        if base_in.is_some() || cache_read.is_some() || out.is_some() || reason.is_some() {
            saw_any = true;
            let raw_in = base_in.unwrap_or(0);
            let cr = cache_read.unwrap_or(0);
            // If Anthropic-style cacheWrite is reported or cacheRead exceeds input, sum them.
            let turn_in = if cache_write > 0 || cr > raw_in {
                raw_in.saturating_add(cache_write).saturating_add(cr)
            } else {
                raw_in
            };
            total_in = total_in.saturating_add(turn_in);
            total_cache = total_cache.saturating_add(cr);
            total_out = total_out.saturating_add(out.unwrap_or(0));
            total_reason = total_reason.saturating_add(reason.unwrap_or(0));
        }
    }

    saw_any.then_some(TokenUsage {
        input_tokens: Some(total_in),
        cache_read_input_tokens: (total_cache > 0).then_some(total_cache),
        output_tokens: Some(total_out),
        reasoning_output_tokens: (total_reason > 0).then_some(total_reason),
    })
}

/// Execute one parallel worker slot inside an isolated scratch worktree and enforce
/// the Dual Commit Contract (auto-`eval` on dirty exit `0` when uncommitted).
#[allow(clippy::too_many_arguments)]
fn execute_worker_slot(
    workspace_root: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
    records: &[LedgerRecord],
    noise: Option<&NoiseModel>,
    slot: &ParentSlot,
    total_workers: usize,
    focus_locus: Option<&str>,
    peer_loci: &[String],
    round: u32,
    in_git: bool,
    common_dir: Option<&Path>,
    opts: &RunRoundOptions,
    git_wt_lock: &Mutex<()>,
) -> WorkerSlotResult {
    let lease_token = next_unique_token(&format!("round-{round}-slot-{}", slot.slot));
    let wt_dir = state_dir.join("worktrees").join(format!("w{}", slot.slot));
    let meta_dir = state_dir
        .join("worktrees")
        .join(format!("meta-w{}", slot.slot));
    let focus_owned = focus_locus.map(ToOwned::to_owned);

    let run_res = (|| -> Result<WorkerSlotResult> {
        provision_slot_worktree(
            workspace_root,
            state_dir,
            cfg,
            &wt_dir,
            slot.parent_id.as_deref(),
            in_git,
            git_wt_lock,
        )?;

        if !cfg.protected_paths.is_empty() {
            set_protected_readonly(&wt_dir, &cfg.protected_paths, true)?;
        }

        fs::create_dir_all(&meta_dir)
            .with_context(|| format!("create slot meta dir {}", meta_dir.display()))?;
        let (_brief, mut brief_md) =
            build_bounded_slot_brief(records, cfg, round, slot, noise, MAX_SCOPED_BRIEF_BYTES);
        if total_workers > 1 {
            let partition_block = format!(
                "\n### Parallel Slot Partition (Anti-Collision)\n- Slot: {} of {}\n- Assigned focus locus: `{}`\n- Active sibling targets (avoid duplicating): {}\n",
                slot.slot,
                total_workers,
                focus_locus.unwrap_or("unassigned"),
                if peer_loci.is_empty() {
                    "none".to_string()
                } else {
                    peer_loci.join(", ")
                }
            );
            brief_md = bound_utf8_markdown(
                &format!("{brief_md}{partition_block}"),
                MAX_SCOPED_BRIEF_BYTES,
            );
        }
        let brief_file = meta_dir.join("brief.md");
        fs::write(&brief_file, &brief_md)
            .with_context(|| format!("write slot brief {}", brief_file.display()))?;

        let slot_json_file = meta_dir.join("slot.json");
        let meta_out_file = meta_dir.join("meta_out.json");
        let slot_payload = json!({
            "task_id": cfg.task_id,
            "world_id": cfg.world_id,
            "round": round,
            "slot": slot.slot,
            "workers": total_workers,
            "role": origin_str(slot.role),
            "parent_id": slot.parent_id,
            "parent_name": slot.parent_name,
            "niche_id": slot.niche_id,
            "focus_locus": focus_locus,
            "peer_loci": peer_loci,
            "inspiration_id": slot.inspiration_id,
            "repair_target_id": slot.repair_target_id,
            "selection_propensity": slot.selection_propensity,
            "lease_token": lease_token,
            "worktree": wt_dir,
            "brief_file": brief_file,
            "meta_out": meta_out_file,
        });
        fs::write(&slot_json_file, serde_json::to_vec_pretty(&slot_payload)?)?;

        register_lease(
            state_dir,
            WorkerLease {
                lease_token: lease_token.clone(),
                worker_pid: std::process::id(),
                slot: slot.slot,
                signature: None,
                patch_sha256: None,
                expires_at_unix: current_unix_secs()
                    .saturating_add(opts.worker_timeout_seconds.max(120) + 120),
                committed_candidate_id: None,
            },
        )?;

        let (program, args) = build_driver_command_args(
            opts.driver,
            opts.cmd.as_deref(),
            &wt_dir,
            common_dir.or(Some(state_dir)),
            &brief_md,
        )?;
        let env_vars = vec![
            ("DREAM_RSI_SLOT".to_string(), slot.slot.to_string()),
            ("DREAM_RSI_WORKERS".to_string(), total_workers.to_string()),
            (
                "DREAM_RSI_FOCUS_LOCUS".to_string(),
                focus_locus.unwrap_or_default().to_string(),
            ),
            ("DREAM_RSI_PEER_LOCI".to_string(), peer_loci.join(",")),
            (
                "DREAM_RSI_SLOT_JSON".to_string(),
                slot_json_file.to_string_lossy().into_owned(),
            ),
            (
                "DREAM_RSI_BRIEF_FILE".to_string(),
                brief_file.to_string_lossy().into_owned(),
            ),
            (
                "DREAM_RSI_PARENT_ID".to_string(),
                slot.parent_id.clone().unwrap_or_default(),
            ),
            (
                "DREAM_RSI_ROLE".to_string(),
                origin_str(slot.role).to_string(),
            ),
            ("DREAM_RSI_ROUND".to_string(), round.to_string()),
            ("DREAM_RSI_LEASE_TOKEN".to_string(), lease_token.clone()),
            (
                "DREAM_RSI_META_OUT".to_string(),
                meta_out_file.to_string_lossy().into_owned(),
            ),
            (
                "DREAM_RSI_STATE_DIR".to_string(),
                state_dir.to_string_lossy().into_owned(),
            ),
        ];

        let driver_out = run_program_piped(
            &program,
            &args,
            &wt_dir,
            &env_vars,
            opts.worker_timeout_seconds,
            None,
        )?;
        let parsed_usage = parse_driver_token_usage(opts.driver, &driver_out.stdout);

        if !driver_out.success() {
            return Ok(WorkerSlotResult {
                slot: slot.slot,
                role: slot.role,
                parent_id: slot.parent_id.clone(),
                focus_locus: focus_owned.clone(),
                lease_token: lease_token.clone(),
                driver_exit_code: driver_out.exit_code,
                auto_evaluated: false,
                committed_candidate_id: None,
                eval_status: None,
                deduplicated: false,
                dedup_reason: None,
                mean_delta: None,
                usage: parsed_usage,
                error: Some(if driver_out.timed_out {
                    format!("driver timed out after {}s", opts.worker_timeout_seconds)
                } else {
                    format!(
                        "driver exited with {:?}: {}",
                        driver_out.exit_code,
                        summarize_tail(&driver_out.stderr, &driver_out.stdout)
                    )
                }),
            });
        }

        // Dual Commit Contract: check if worker already committed via `dream-rsi eval` / `dream_eval`.
        let committed_in_lease = list_active_leases(state_dir)?
            .into_iter()
            .find(|l| l.lease_token == lease_token)
            .and_then(|l| l.committed_candidate_id);

        if let Some(cid) = committed_in_lease {
            return Ok(WorkerSlotResult {
                slot: slot.slot,
                role: slot.role,
                parent_id: slot.parent_id.clone(),
                focus_locus: focus_owned.clone(),
                lease_token: lease_token.clone(),
                driver_exit_code: driver_out.exit_code,
                auto_evaluated: false,
                committed_candidate_id: Some(cid),
                eval_status: Some(EvalStatus::Committed),
                deduplicated: false,
                dedup_reason: None,
                mean_delta: None,
                usage: parsed_usage,
                error: None,
            });
        }

        // Otherwise inspect worktree diff; if non-empty, auto-run `eval_workspace`.
        let (patch, _) = capture_workspace_patch(&wt_dir, state_dir, cfg)?;
        if patch.trim().is_empty() {
            return Ok(WorkerSlotResult {
                slot: slot.slot,
                role: slot.role,
                parent_id: slot.parent_id.clone(),
                focus_locus: focus_owned.clone(),
                lease_token: lease_token.clone(),
                driver_exit_code: driver_out.exit_code,
                auto_evaluated: false,
                committed_candidate_id: None,
                eval_status: None,
                deduplicated: false,
                dedup_reason: None,
                mean_delta: None,
                usage: parsed_usage,
                error: None,
            });
        }

        let meta_out: WorkerMetaOut = if meta_out_file.is_file() {
            let raw = fs::read(&meta_out_file)?;
            serde_json::from_slice(&raw).unwrap_or_default()
        } else {
            WorkerMetaOut::default()
        };

        let patch_short = extract_diff_sketch(&patch, None).patch_sha256;
        let auto_name = meta_out
            .name
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| {
                format!(
                    "r{round}-w{}-{}",
                    slot.slot,
                    &patch_short[..patch_short.len().min(8)]
                )
            });
        let combined_usage = meta_out.usage.or(parsed_usage.clone());
        let inspiration_ids = slot.inspiration_id.clone().into_iter().collect();

        let eval_req = EvalRequest {
            name: auto_name.clone(),
            signature: meta_out.signature.or(Some(auto_name)),
            description: meta_out.description,
            core_operator: meta_out.core_operator,
            intervention_point: meta_out.intervention_point.or_else(|| focus_owned.clone()),
            causal_chain: meta_out.causal_chain,
            target_bottleneck: meta_out.target_bottleneck,
            assumptions: meta_out.assumptions,
            tags: meta_out.tags,
            origin: meta_out.origin.unwrap_or(slot.role),
            parent_id: slot.parent_id.clone(),
            route_family_id: meta_out.route_family_id,
            inspiration_ids,
            round: Some(round),
            day_index: None,
            candidate_id: None,
            actor: Some(format!("driver:{:?}", opts.driver).to_ascii_lowercase()),
            source: Some("run_round_auto_eval".to_string()),
            lease_token: Some(lease_token.clone()),
            slot: Some(slot.slot),
            selection_propensity: Some(slot.selection_propensity),
            niche_id: slot.niche_id.clone(),
            near_threshold: opts.near_threshold,
            strict_near: opts.strict_near,
            allow_review: opts.allow_review,
            usage: combined_usage.clone(),
            seeds_override: None,
        };

        let receipt = eval_workspace(&wt_dir, eval_req, None, None)?;
        let committed_id = receipt
            .record
            .as_ref()
            .map(|r| r.candidate_id.clone())
            .or(receipt.candidate_id.clone());
        let is_dedup = matches!(
            receipt.status,
            EvalStatus::AdmissionRejected | EvalStatus::AdmissionReview
        );

        Ok(WorkerSlotResult {
            slot: slot.slot,
            role: slot.role,
            parent_id: slot.parent_id.clone(),
            focus_locus: focus_owned.clone(),
            lease_token: lease_token.clone(),
            driver_exit_code: driver_out.exit_code,
            auto_evaluated: true,
            committed_candidate_id: if receipt.status == EvalStatus::Committed {
                committed_id
            } else {
                None
            },
            eval_status: Some(receipt.status),
            deduplicated: is_dedup,
            dedup_reason: is_dedup.then(|| receipt.message.clone()),
            mean_delta: receipt.mean_delta,
            usage: combined_usage,
            error: (receipt.status != EvalStatus::Committed && !is_dedup)
                .then_some(receipt.message),
        })
    })();

    // Always restore chmod permissions, release lease, and clean up scratch worktree.
    cleanup_slot_worktree(
        workspace_root,
        state_dir,
        cfg,
        &wt_dir,
        &meta_dir,
        &lease_token,
        in_git,
        git_wt_lock,
    );

    match run_res {
        Ok(res) => res,
        Err(err) => WorkerSlotResult {
            slot: slot.slot,
            role: slot.role,
            parent_id: slot.parent_id.clone(),
            focus_locus: focus_owned,
            lease_token,
            driver_exit_code: None,
            auto_evaluated: false,
            committed_candidate_id: None,
            eval_status: None,
            deduplicated: false,
            dedup_reason: None,
            mean_delta: None,
            usage: None,
            error: Some(format!("{err:#}")),
        },
    }
}

/// Deterministically discover `count` distinct structural focus loci (`<rel_path>::<symbol>`,
/// file paths, or line regions) across non-protected workspace files, prioritized by lowest
/// historical touch count so parallel `run-round` workers partition cleanly without collisions.
fn discover_workspace_focus_loci(
    workspace_root: &Path,
    cfg: &HarnessConfig,
    records: &[LedgerRecord],
    count: usize,
) -> Vec<String> {
    if count == 0 {
        return Vec::new();
    }
    let protected: BTreeSet<String> = cfg
        .protected_paths
        .iter()
        .map(|p| p.trim_start_matches("./").to_string())
        .collect();

    let mut touch_counts: BTreeMap<String, usize> = BTreeMap::new();
    for rec in records {
        if let Some(point) = rec.mechanism.intervention_point.as_deref() {
            *touch_counts.entry(point.trim().to_string()).or_insert(0) += 1;
        }
        if let Some(sketch) = rec.diff_sketch.as_ref() {
            for hunk in &sketch.hunks {
                *touch_counts.entry(hunk.file.clone()).or_insert(0) += 1;
            }
        }
    }

    let files =
        collect_non_ignored_rel_files(workspace_root, &cfg.ignore_globs).unwrap_or_default();
    let candidate_files: Vec<String> = files
        .into_keys()
        .filter(|rel| {
            !protected.contains(rel)
                && !protected
                    .iter()
                    .any(|p| rel.starts_with(&format!("{}/", p.trim_end_matches('/'))))
        })
        .collect();

    let mut symbols: Vec<(usize, String)> = Vec::new();
    for rel in &candidate_files {
        let full = workspace_root.join(rel);
        let Ok(text) = fs::read_to_string(&full) else {
            continue;
        };
        for line in text.lines() {
            if let Some(sym) = extract_top_level_symbol(line) {
                let locus = format!("{rel}::{sym}");
                let touches = touch_counts
                    .get(&locus)
                    .copied()
                    .unwrap_or_else(|| touch_counts.get(rel).copied().unwrap_or(0));
                symbols.push((touches, locus));
            }
        }
    }
    symbols.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    symbols.dedup_by(|a, b| a.1 == b.1);

    let mut out: Vec<String> = symbols.into_iter().map(|(_, s)| s).take(count).collect();
    if out.len() < count {
        let mut ranked_files: Vec<(usize, String)> = candidate_files
            .iter()
            .map(|rel| (touch_counts.get(rel).copied().unwrap_or(0), rel.clone()))
            .collect();
        ranked_files.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        for (_, rel) in ranked_files {
            if out.len() >= count {
                break;
            }
            if !out.contains(&rel) {
                out.push(rel);
            }
        }
    }
    while out.len() < count {
        let idx = out.len();
        if let Some(first_file) = candidate_files.first() {
            out.push(format!("{first_file}:region-{}", idx + 1));
        } else {
            out.push(format!("explore-axis-{idx}"));
        }
    }
    out
}

/// Extract a top-level function/class/struct symbol name from a source line.
fn extract_top_level_symbol(line: &str) -> Option<String> {
    let trimmed = line.trim_start();
    const PREFIXES: &[&str] = &[
        "pub fn ",
        "pub(crate) fn ",
        "async fn ",
        "pub async fn ",
        "fn ",
        "def ",
        "async def ",
        "class ",
        "pub struct ",
        "struct ",
    ];
    let rest = PREFIXES
        .iter()
        .find_map(|prefix| trimmed.strip_prefix(prefix))?;
    let name: String = rest
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
        .collect();
    (!name.is_empty()).then_some(name)
}

/// Provision an isolated scratch worktree (git worktree or `--no-git` snapshot copy)
/// checked out to `parent_id` (or baseline).
fn provision_slot_worktree(
    workspace_root: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
    wt_dir: &Path,
    parent_id: Option<&str>,
    in_git: bool,
    git_wt_lock: &Mutex<()>,
) -> Result<()> {
    if in_git {
        let _guard = git_wt_lock.lock().expect("git worktree mutex poisoned");
        if wt_dir.exists() {
            let _ = set_protected_readonly(wt_dir, &cfg.protected_paths, false);
            let _ = git_command(workspace_root)
                .args(["worktree", "remove", "--force"])
                .arg(wt_dir)
                .output();
            if wt_dir.exists() {
                let _ = make_tree_writable_local(wt_dir);
                let _ = fs::remove_dir_all(wt_dir);
            }
        }
        let base_rev = cfg
            .baseline_rev
            .clone()
            .or_else(|| git_head_rev(workspace_root))
            .unwrap_or_else(|| "HEAD".to_string());
        let add_out = git_command(workspace_root)
            .args(["worktree", "add", "--detach", "--force"])
            .arg(wt_dir)
            .arg(&base_rev)
            .output()
            .with_context(|| format!("git worktree add {}", wt_dir.display()))?;
        if !add_out.status.success() {
            bail!(
                "git worktree add failed: {}",
                String::from_utf8_lossy(&add_out.stderr).trim()
            );
        }
        drop(_guard);

        if let Some(pid) = parent_id {
            checkout_candidate(wt_dir, pid, true)?;
        }
        Ok(())
    } else {
        if wt_dir.exists() {
            let _ = make_tree_writable_local(wt_dir);
            fs::remove_dir_all(wt_dir)
                .with_context(|| format!("remove stale snapshot worktree {}", wt_dir.display()))?;
        }
        let snap_name = parent_id.unwrap_or("baseline");
        let snap_dir = state_dir.join("snapshots").join(snap_name);
        let source_snap = if snap_dir.is_dir() {
            snap_dir
        } else {
            state_dir.join("snapshots").join("baseline")
        };
        copy_dir_tree(&source_snap, wt_dir)?;
        Ok(())
    }
}

/// Restore permissions, release the slot lease, and remove scratch worktree & metadata.
#[allow(clippy::too_many_arguments)]
fn cleanup_slot_worktree(
    workspace_root: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
    wt_dir: &Path,
    meta_dir: &Path,
    lease_token: &str,
    in_git: bool,
    git_wt_lock: &Mutex<()>,
) {
    if wt_dir.exists() {
        let _ = set_protected_readonly(wt_dir, &cfg.protected_paths, false);
        let _ = make_tree_writable_local(wt_dir);
    }
    let _ = release_lease(state_dir, lease_token);

    if in_git {
        if let Ok(_guard) = git_wt_lock.lock() {
            if wt_dir.exists() {
                let _ = git_command(workspace_root)
                    .args(["worktree", "remove", "--force"])
                    .arg(wt_dir)
                    .output();
            }
            if wt_dir.exists() {
                let _ = fs::remove_dir_all(wt_dir);
            }
            let _ = git_command(workspace_root)
                .args(["worktree", "prune"])
                .output();
        }
    } else if wt_dir.exists() {
        let _ = fs::remove_dir_all(wt_dir);
    }

    if meta_dir.exists() {
        let _ = fs::remove_dir_all(meta_dir);
    }
}

/// Resolve the effective execution root: if `workspace` points inside
/// `<state_dir>/worktrees/`, operate directly on that worktree directory rather
/// than the outer repository root.
pub(crate) fn resolve_exec_dir(
    workspace: &Path,
    workspace_root: &Path,
    state_dir: &Path,
) -> PathBuf {
    let ws_abs = if workspace.is_absolute() {
        workspace.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(workspace)
    };
    let wt_root = state_dir.join("worktrees");
    let ws_canon = fs::canonicalize(&ws_abs).unwrap_or_else(|_| ws_abs.clone());
    let wt_canon = fs::canonicalize(&wt_root).unwrap_or(wt_root);
    if ws_canon.starts_with(&wt_canon) {
        ws_abs
    } else {
        workspace_root.to_path_buf()
    }
}

/// Capture the current unified patch and baseline identifier for either git or `--no-git` mode.
pub(crate) fn capture_workspace_patch(
    exec_dir: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
) -> Result<(String, Option<String>)> {
    if !cfg.no_git && is_git_repo(exec_dir) {
        let patch = capture_git_diff(exec_dir, cfg.baseline_rev.as_deref())?;
        let base_hash = cfg.baseline_rev.clone().or_else(|| git_head_rev(exec_dir));
        Ok((patch, base_hash))
    } else {
        let base_snap = state_dir.join("snapshots").join("baseline");
        let patch = diff_against_snapshot(exec_dir, &base_snap, &cfg.ignore_globs)?;
        Ok((patch, Some("snapshot:baseline".to_string())))
    }
}

/// Build an anti-anchored scoped brief capped cleanly below `max_bytes`.
fn build_bounded_slot_brief(
    records: &[LedgerRecord],
    cfg: &HarnessConfig,
    round: u32,
    slot: &ParentSlot,
    noise: Option<&NoiseModel>,
    max_bytes: usize,
) -> (Brief, String) {
    let brief = build_scoped_brief(
        records,
        &ScopedBriefOptions {
            base: BriefOptions {
                task_filter: Some(&cfg.task_id),
                max_families: 8,
                max_retired: 0,
                max_retired_signatures: 0,
                min_gain: cfg.min_gain,
                max_confirmations: cfg.max_confirmations,
                noise,
            },
            parent_id: slot.parent_id.as_deref(),
            role: Some(slot.role),
            inspiration_id: slot.inspiration_id.as_deref(),
            anti_anchor: true,
        },
    );

    let mut md = if brief.tasks.is_empty() {
        format!(
            "# Exploration state packet\nschema_version: 2\nledger_digest: {}\n\n## Task `{}` [role: {}]\n- World: `{}` | Round: r{}\n- Metric: `{}` ({}), target min_gain: {:.3}\n- Candidates recorded so far: 0 (cold start)\n\nWorkflow:\n1. Inspect the workspace and implement one coherent mechanism change.\n2. Run `dream-rsi eval` (or MCP `dream_eval`) — never invoke `{}` directly.\n",
            brief.ledger_digest,
            cfg.task_id,
            origin_str(slot.role),
            cfg.world_id,
            round,
            cfg.metric_name,
            cfg.direction,
            cfg.min_gain,
            cfg.evaluator_cmd
        )
    } else {
        render_markdown(&brief)
    };
    md = bound_utf8_markdown(&md, max_bytes);
    (brief, md)
}

/// Truncate Markdown safely on a UTF-8 char boundary below `max_bytes`.
fn bound_utf8_markdown(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let suffix = "\n...(truncated)\n";
    let budget = max_bytes.saturating_sub(suffix.len());
    let mut end = 0usize;
    for (idx, ch) in input.char_indices() {
        let next = idx + ch.len_utf8();
        if next > budget {
            break;
        }
        end = next;
    }
    format!("{}{suffix}", &input[..end])
}

/// Record a cryptographic tamper violation, restore clean files, and return an abort receipt.
fn handle_tamper_abort(
    exec_dir: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
    req: &EvalRequest,
    tampered: Vec<String>,
    patch_sha: Option<String>,
    diff_lines: u32,
) -> Result<EvalReceipt> {
    restore_protected_paths(exec_dir, state_dir, &tampered)?;

    let ledger_path = cfg.ledger_path(state_dir);
    let existing = load_ledger_if_present(&ledger_path)?;
    let latest = latest_task_round(&existing, &cfg.task_id, &cfg.world_id);
    let round = req.round.unwrap_or_else(|| latest.saturating_add(1).max(1));
    let ordinal = existing
        .iter()
        .filter(|r| r.task_id == cfg.task_id && r.world_id == cfg.world_id && r.round == round)
        .count() as u32;
    let unique_salt = next_unique_token("tamper");
    let candidate_id = req.candidate_id.clone().unwrap_or_else(|| {
        stable_id(
            "cand",
            &[
                &cfg.task_id,
                &cfg.world_id,
                &round.to_string(),
                &ordinal.to_string(),
                &req.name,
                &unique_salt,
            ],
        )
    });

    let eval = EvaluationRecord {
        id: format!("{candidate_id}:tamper"),
        metric_name: cfg.metric_name.clone(),
        round: Some(round),
        day_index: req.day_index,
        delta: None,
        eval_calls_attempted: Some(0),
        eval_calls_billed: Some(0),
        failed_calls: Some(1),
        ..EvaluationRecord::default()
    };
    let genealogy = FailureGenealogy {
        kind: FailureConstraintKind::InvariantViolated,
        summary: Some(format!(
            "protected_paths modified and restored: {}",
            tampered.join(", ")
        )),
        ..FailureGenealogy::default()
    };

    let mut record = build_ledger_record(
        cfg,
        req,
        &candidate_id,
        round,
        ordinal,
        build_mechanism_record(req),
        patch_sha.as_ref().map(|s| format!("sha256:{s}")),
        diff_lines,
        extract_diff_sketch("", None),
        vec![eval],
        true,
        "tampered_protected_path".to_string(),
        Some(genealogy),
    );
    // Avoid failing parent-link check on tamper records if requested parent round was invalid.
    record.parent_id = None;

    let _ = append_record_locked(&ledger_path, Some(state_dir), &mut record)?;
    if let Some(tok) = req.lease_token.as_deref() {
        let _ = mark_lease_committed(state_dir, tok, &record.candidate_id);
    }

    let msg = format!(
        "aborted evaluation: tampered protected_paths detected and restored ({})",
        tampered.join(", ")
    );
    Ok(EvalReceipt {
        status: EvalStatus::Tampered,
        exit_code: 2,
        candidate_id: Some(record.candidate_id.clone()),
        patch_sha256: patch_sha,
        diff_lines,
        mean_delta: None,
        seeds_run: 0,
        early_stopped: false,
        evidence: None,
        llr: None,
        admission: None,
        triage: None,
        drift_detected: false,
        drift_report: None,
        tampered_paths: tampered,
        reverted: false,
        record: Some(record),
        message: msg,
        stderr_cas_sha256: None,
    })
}

/// Build a canonical `LedgerRecord` ready for `append_record_locked`.
#[allow(clippy::too_many_arguments)]
fn build_ledger_record(
    cfg: &HarnessConfig,
    req: &EvalRequest,
    candidate_id: &str,
    round: u32,
    ordinal: u32,
    mechanism: MechanismRecord,
    artifact_hash: Option<String>,
    diff_lines: u32,
    diff_sketch: crate::model::DiffSketch,
    evaluations: Vec<EvaluationRecord>,
    rejected: bool,
    fail_class: String,
    failure_genealogy: Option<FailureGenealogy>,
) -> LedgerRecord {
    LedgerRecord {
        schema_version: CURRENT_SCHEMA_VERSION,
        candidate_id: candidate_id.to_string(),
        task_id: cfg.task_id.clone(),
        world_id: cfg.world_id.clone(),
        round,
        day_index: req.day_index,
        ordinal,
        name: req.name.clone(),
        parent_id: req.parent_id.clone(),
        route_family_id: req.route_family_id.clone(),
        origin: req.origin,
        mechanism,
        evaluations,
        submitted: false,
        rejected,
        fail_class,
        source: req
            .source
            .clone()
            .or_else(|| Some("dream-rsi-eval".to_string())),
        artifact_hash,
        seq: None,
        prev_hash: None,
        record_hash: None,
        actor: req.actor.clone().or_else(|| Some(cfg.driver.clone())),
        recorded_at: Some(utc_iso8601_now()),
        migration_notes: Vec::new(),
        inspiration_ids: req.inspiration_ids.clone(),
        diff_lines: Some(diff_lines),
        diff_sketch: (!diff_sketch.patch_sha256.is_empty()).then_some(diff_sketch),
        failure_genealogy,
        selection_propensity: req.selection_propensity,
        niche_id: req.niche_id.clone(),
    }
}

/// Build an explicit `MechanismRecord` from an `EvalRequest`.
fn build_mechanism_record(req: &EvalRequest) -> MechanismRecord {
    let sig = req
        .signature
        .clone()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| Some(req.name.clone()));
    MechanismRecord {
        signature: sig,
        description: req.description.clone(),
        intervention_point: req.intervention_point.clone(),
        causal_chain: req.causal_chain.clone(),
        core_operator: req.core_operator.clone(),
        assumptions: req.assumptions.clone(),
        target_bottleneck: req.target_bottleneck.clone(),
        tags: req.tags.clone(),
        provenance: MechanismProvenance::Explicit,
    }
}

/// Parsed measurements extracted from one evaluator execution's stdout.
#[derive(Clone, Debug, Default)]
struct ParsedEvalOutput {
    delta: Option<f64>,
    value: Option<f64>,
    baseline_value: Option<f64>,
    case_deltas: Vec<f64>,
    regime_deltas: BTreeMap<String, f64>,
    peak_memory_mb: Option<f64>,
}

enum SeedRunOutcome {
    Measured {
        parsed: ParsedEvalOutput,
        elapsed_secs: f64,
    },
    Failed {
        message: String,
        log_payload: String,
        elapsed_secs: f64,
    },
    Cancelled,
}

/// Execute one AB-BA paired seed against the sealed evaluator copy.
///
/// When `evaluator_cmd` includes `{phase}`, runs interleaved two-phase execution
/// (`baseline` then `candidate` for `AB`, `candidate` then `baseline` for `BA`)
/// and computes the paired delta from both phase values. Otherwise invokes the
/// evaluator once with `DREAM_RSI_SEED`, `DREAM_RSI_PHASE=candidate`, and
/// `DREAM_RSI_ORDER=AB|BA`.
fn run_abba_seed(
    exec_dir: &Path,
    state_dir: &Path,
    cfg: &HarnessConfig,
    candidate_id: &str,
    seed: &str,
    order: &str,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<SeedRunOutcome> {
    let two_phase = cfg.evaluator_cmd.contains("{phase}");
    if !two_phase {
        let cmd = resolve_evaluator_command(cfg, state_dir, seed, Some("candidate"))?;
        let env_vars = vec![
            ("DREAM_RSI_SEED".to_string(), seed.to_string()),
            ("DREAM_RSI_PHASE".to_string(), "candidate".to_string()),
            ("DREAM_RSI_ORDER".to_string(), order.to_string()),
            (
                "DREAM_RSI_CANDIDATE_ID".to_string(),
                candidate_id.to_string(),
            ),
            (
                "DREAM_RSI_STATE_DIR".to_string(),
                state_dir.to_string_lossy().into_owned(),
            ),
        ];
        let out =
            run_shell_command_piped(&cmd, exec_dir, &env_vars, cfg.eval_timeout_seconds, cancel)?;
        if out.cancelled {
            return Ok(SeedRunOutcome::Cancelled);
        }
        if !out.success() {
            return Ok(SeedRunOutcome::Failed {
                message: format!(
                    "evaluator failed on seed `{seed}` (exit={:?}, timed_out={}): {}",
                    out.exit_code,
                    out.timed_out,
                    summarize_tail(&out.stderr, &out.stdout)
                ),
                log_payload: format!(
                    "seed={seed} order={order} exit={:?} timed_out={}\n--- stderr ---\n{}\n--- stdout ---\n{}\n",
                    out.exit_code, out.timed_out, out.stderr, out.stdout
                ),
                elapsed_secs: out.elapsed_secs,
            });
        }
        let Some(parsed) = parse_evaluator_output(&out.stdout, cfg.is_minimize()) else {
            return Ok(SeedRunOutcome::Failed {
                message: format!(
                    "could not parse JSON or scalar float from evaluator stdout on seed `{seed}`"
                ),
                log_payload: format!(
                    "seed={seed} order={order} unparseable stdout:\n{}\n--- stderr ---\n{}\n",
                    out.stdout, out.stderr
                ),
                elapsed_secs: out.elapsed_secs,
            });
        };
        return Ok(SeedRunOutcome::Measured {
            parsed,
            elapsed_secs: out.elapsed_secs,
        });
    }

    // Two-phase interleaved AB / BA execution.
    let phases = if order == "AB" {
        ["baseline", "candidate"]
    } else {
        ["candidate", "baseline"]
    };
    let mut baseline_val: Option<f64> = None;
    let mut candidate_val: Option<f64> = None;
    let mut peak_mem: Option<f64> = None;
    let mut total_elapsed = 0.0_f64;

    for phase in phases {
        let cmd = resolve_evaluator_command(cfg, state_dir, seed, Some(phase))?;
        let env_vars = vec![
            ("DREAM_RSI_SEED".to_string(), seed.to_string()),
            ("DREAM_RSI_PHASE".to_string(), phase.to_string()),
            ("DREAM_RSI_ORDER".to_string(), order.to_string()),
            (
                "DREAM_RSI_CANDIDATE_ID".to_string(),
                candidate_id.to_string(),
            ),
            (
                "DREAM_RSI_STATE_DIR".to_string(),
                state_dir.to_string_lossy().into_owned(),
            ),
        ];
        let out =
            run_shell_command_piped(&cmd, exec_dir, &env_vars, cfg.eval_timeout_seconds, cancel)?;
        total_elapsed += out.elapsed_secs;
        if out.cancelled {
            return Ok(SeedRunOutcome::Cancelled);
        }
        if !out.success() {
            return Ok(SeedRunOutcome::Failed {
                message: format!(
                    "evaluator failed on seed `{seed}` phase `{phase}` (exit={:?}, timed_out={})",
                    out.exit_code, out.timed_out
                ),
                log_payload: format!(
                    "seed={seed} phase={phase} order={order} exit={:?} timed_out={}\n--- stderr ---\n{}\n--- stdout ---\n{}\n",
                    out.exit_code, out.timed_out, out.stderr, out.stdout
                ),
                elapsed_secs: total_elapsed,
            });
        }
        let Some(parsed) = parse_evaluator_output(&out.stdout, cfg.is_minimize()) else {
            return Ok(SeedRunOutcome::Failed {
                message: format!("unparseable evaluator stdout on seed `{seed}` phase `{phase}`"),
                log_payload: format!("stdout:\n{}\nstderr:\n{}\n", out.stdout, out.stderr),
                elapsed_secs: total_elapsed,
            });
        };
        let scalar = parsed.value.or(parsed.delta);
        if phase == "baseline" {
            baseline_val = scalar;
        } else {
            candidate_val = scalar;
            peak_mem = parsed.peak_memory_mb;
        }
    }

    let delta = match (candidate_val, baseline_val) {
        (Some(c), Some(b)) => {
            let raw = c - b;
            Some(if cfg.is_minimize() { -raw } else { raw })
        }
        _ => None,
    };
    Ok(SeedRunOutcome::Measured {
        parsed: ParsedEvalOutput {
            delta,
            value: candidate_val,
            baseline_value: baseline_val,
            case_deltas: Vec::new(),
            regime_deltas: BTreeMap::new(),
            peak_memory_mb: peak_mem,
        },
        elapsed_secs: total_elapsed,
    })
}

/// Resolve `{sealed_evaluator}`, `evaluator_entrypoint`, `{seed}`, and `{phase}` in `evaluator_cmd`
/// so execution always targets `<state_dir>/sealed/<entrypoint>` when sealed.
pub(crate) fn resolve_evaluator_command(
    cfg: &HarnessConfig,
    state_dir: &Path,
    seed: &str,
    phase: Option<&str>,
) -> Result<String> {
    let mut cmd = cfg.evaluator_cmd.clone();

    let sealed_ep_path: Option<(String, PathBuf)> = cfg
        .evaluator_entrypoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|ep| {
            let clean = ep.trim_start_matches("./").to_string();
            let sealed = state_dir.join("sealed").join(&clean);
            (clean, sealed)
        });

    if cmd.contains("{sealed_evaluator}") {
        let (_, sealed_path) = sealed_ep_path.as_ref().with_context(|| {
            "evaluator_cmd uses `{sealed_evaluator}` but `evaluator_entrypoint` is not configured"
        })?;
        if !sealed_path.is_file() {
            bail!(
                "sealed evaluator missing at {}; re-run `dream-rsi init`",
                sealed_path.display()
            );
        }
        cmd = cmd.replace(
            "{sealed_evaluator}",
            &shell_escape_arg(&sealed_path.to_string_lossy()),
        );
    } else if let Some((clean_ep, sealed_path)) = sealed_ep_path {
        if !sealed_path.is_file() {
            bail!(
                "sealed evaluator missing at {}; re-run `dream-rsi init`",
                sealed_path.display()
            );
        }
        let quoted_sealed = shell_escape_arg(&sealed_path.to_string_lossy());
        let dot_ep = format!("./{clean_ep}");
        if cmd.contains(&dot_ep) {
            cmd = cmd.replace(&dot_ep, &quoted_sealed);
        } else if cmd.contains(&clean_ep) {
            cmd = cmd.replace(&clean_ep, &quoted_sealed);
        }
    }

    if cmd.contains("{seed}") {
        cmd = cmd.replace("{seed}", &shell_escape_arg(seed));
    }
    if let Some(p) = phase {
        if cmd.contains("{phase}") {
            cmd = cmd.replace("{phase}", &shell_escape_arg(p));
        }
    }
    Ok(cmd)
}

/// Parse rich JSON (`delta`, `value`, `baseline_value`, `case_deltas`, `regime_deltas`,
/// `peak_memory_mb`) or minimal last-float scalar stdout from an evaluator script.
fn parse_evaluator_output(stdout: &str, minimize: bool) -> Option<ParsedEvalOutput> {
    let trimmed = stdout.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Try rich JSON object (either entire stdout or the last JSON object line).
    let json_candidate = serde_json::from_str::<Value>(trimmed).ok().or_else(|| {
        trimmed
            .lines()
            .rev()
            .map(str::trim)
            .find(|line| line.starts_with('{') && line.ends_with('}'))
            .and_then(|line| serde_json::from_str::<Value>(line).ok())
    });

    if let Some(Value::Object(map)) = json_candidate {
        let value = map
            .get("value")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite());
        let baseline_value = map
            .get("baseline_value")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite());
        let explicit_delta = map
            .get("delta")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite());
        let delta = explicit_delta.or_else(|| match (value, baseline_value) {
            (Some(v), Some(b)) => {
                let raw = v - b;
                Some(if minimize { -raw } else { raw })
            }
            _ => None,
        });
        let case_deltas: Vec<f64> = map
            .get("case_deltas")
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_f64)
                    .filter(|v| v.is_finite())
                    .collect()
            })
            .unwrap_or_default();
        let mut regime_deltas = BTreeMap::new();
        if let Some(reg_obj) = map.get("regime_deltas").and_then(Value::as_object) {
            for (k, v) in reg_obj {
                if let Some(num) = v.as_f64().filter(|n| n.is_finite()) {
                    regime_deltas.insert(k.clone(), num);
                }
            }
        }
        let peak_memory_mb = map
            .get("peak_memory_mb")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0);

        if delta.is_some()
            || value.is_some()
            || !case_deltas.is_empty()
            || !regime_deltas.is_empty()
        {
            return Some(ParsedEvalOutput {
                delta,
                value,
                baseline_value,
                case_deltas,
                regime_deltas,
                peak_memory_mb,
            });
        }
    }

    // Minimal scalar fallback: parse the last finite float token on stdout.
    for token in trimmed.split_whitespace().rev() {
        let cleaned = token.trim_matches(|c: char| matches!(c, ',' | ';' | '%' | ')' | '('));
        if let Ok(num) = cleaned.parse::<f64>() {
            if num.is_finite() {
                return Some(ParsedEvalOutput {
                    delta: Some(num),
                    ..ParsedEvalOutput::default()
                });
            }
        }
    }

    None
}

/// Output captured from a piped child command with timeout and cooperative cancel support.
struct ChildExecOutcome {
    exit_code: Option<i32>,
    timed_out: bool,
    cancelled: bool,
    stdout: String,
    stderr: String,
    elapsed_secs: f64,
}

impl ChildExecOutcome {
    fn success(&self) -> bool {
        !self.timed_out && !self.cancelled && self.exit_code == Some(0)
    }
}

/// Run a shell command line with `Stdio::piped()` / `Stdio::null()`, enforcing timeout and cancel.
fn run_shell_command_piped(
    shell_cmd: &str,
    cwd: &Path,
    env_vars: &[(String, String)],
    timeout_secs: u64,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<ChildExecOutcome> {
    #[cfg(unix)]
    {
        run_program_piped(
            "sh",
            &["-c".to_string(), shell_cmd.to_string()],
            cwd,
            env_vars,
            timeout_secs,
            cancel,
        )
    }
    #[cfg(not(unix))]
    {
        run_program_piped(
            "cmd",
            &["/C".to_string(), shell_cmd.to_string()],
            cwd,
            env_vars,
            timeout_secs,
            cancel,
        )
    }
}

/// Spawn `program` with `args` using piped stdout/stderr, dedicated Unix process group
/// (`process_group(0)`), concurrent channel-backed drain threads, timeout enforcement,
/// and cooperative `AtomicBool` cancellation (zero `libc` crate).
fn run_program_piped(
    program: &str,
    args: &[String],
    cwd: &Path,
    env_vars: &[(String, String)],
    timeout_secs: u64,
    cancel: Option<&Arc<AtomicBool>>,
) -> Result<ChildExecOutcome> {
    let start = Instant::now();
    let mut cmd = Command::new(program);
    cmd.args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for (k, v) in env_vars {
        cmd.env(k, v);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }

    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn `{program}` in {}", cwd.display()))?;
    let pid = child.id();

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();

    let (out_tx, out_rx) = mpsc::channel::<String>();
    let (err_tx, err_rx) = mpsc::channel::<String>();

    let _out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        let _ = out_tx.send(String::from_utf8_lossy(&buf).into_owned());
    });
    let _err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        let _ = err_tx.send(String::from_utf8_lossy(&buf).into_owned());
    });

    let deadline = Duration::from_secs(timeout_secs.max(1));
    let mut exit_code = None;
    let mut timed_out = false;
    let mut cancelled = false;

    loop {
        if let Some(status) = child.try_wait().context("poll child process")? {
            exit_code = status.code();
            break;
        }
        if is_cancelled(cancel) {
            cancelled = true;
            terminate_child_tree(&mut child, pid);
            break;
        }
        if start.elapsed() >= deadline {
            timed_out = true;
            terminate_child_tree(&mut child, pid);
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }

    let (stdout, stderr) = if cancelled || timed_out {
        // Bound pipe-drain wait on cancellation/timeout so even a `setsid`-detached
        // grandchild holding stdout/stderr FDs open can never block abort.
        (
            out_rx
                .recv_timeout(Duration::from_millis(80))
                .unwrap_or_default(),
            err_rx
                .recv_timeout(Duration::from_millis(20))
                .unwrap_or_default(),
        )
    } else {
        (
            out_rx.recv().unwrap_or_default(),
            err_rx.recv().unwrap_or_default(),
        )
    };

    Ok(ChildExecOutcome {
        exit_code,
        timed_out,
        cancelled,
        stdout,
        stderr,
        elapsed_secs: start.elapsed().as_secs_f64(),
    })
}

/// Signal the child's entire POSIX process group (`pgid = pid`) without relying on
/// `pkill` process-table enumeration (which is blocked in Seatbelt sandboxes and misses
/// nested grandchildren).
fn terminate_child_tree(child: &mut std::process::Child, pid: u32) {
    #[cfg(unix)]
    {
        let pgid_arg = format!("-{pid}");
        signal_pgid("-TERM", &pgid_arg);
        let wait_start = Instant::now();
        while wait_start.elapsed() < Duration::from_millis(60) {
            if let Ok(Some(_)) = child.try_wait() {
                // Ensure any straggler grandchild still in the process group is gone too.
                signal_pgid("-KILL", &pgid_arg);
                return;
            }
            thread::sleep(Duration::from_millis(10));
        }
        signal_pgid("-KILL", &pgid_arg);
    }
    let _ = child.kill();
    let reap_start = Instant::now();
    while reap_start.elapsed() < Duration::from_millis(60) {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        thread::sleep(Duration::from_millis(5));
    }
}

#[cfg(unix)]
fn signal_pgid(signal: &str, neg_pgid: &str) {
    let bin_ok = Command::new("/bin/kill")
        .args([signal, neg_pgid])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok();
    if !bin_ok {
        let _ = Command::new("kill")
            .args([signal, neg_pgid])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

/// RAII guard to release an ephemeral lease if `eval_workspace` exits without committing.
struct LeaseGuard {
    state_dir: PathBuf,
    lease_token: String,
    release_on_drop: bool,
}

impl Drop for LeaseGuard {
    fn drop(&mut self) {
        if self.release_on_drop {
            let _ = release_lease(&self.state_dir, &self.lease_token);
        }
    }
}

/// Expand `InitTarget` list (handling empty -> `[Standalone]` and `All`).
fn expand_init_targets(targets: &[InitTarget]) -> Vec<InitTarget> {
    if targets.is_empty() {
        return vec![InitTarget::Standalone];
    }
    let mut set = BTreeSet::new();
    for &t in targets {
        match t {
            InitTarget::All => {
                set.insert(InitTarget::Standalone);
                set.insert(InitTarget::Skill);
                set.insert(InitTarget::Mcp);
                set.insert(InitTarget::Pi);
                set.insert(InitTarget::Claude);
                set.insert(InitTarget::Codex);
                set.insert(InitTarget::Gemini);
                set.insert(InitTarget::Antigravity);
            }
            other => {
                set.insert(other);
            }
        }
    }
    set.into_iter().collect()
}

fn scaffold_skill(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    scaffold_skill_at(&ws_root.join(".agents/skills/dream-rsi/SKILL.md"), written)
}

fn scaffold_skill_at(path: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    const SKILL_MD: &str = r#"---
name: dream-rsi
description: Noise-aware, anti-anchored iterative single-problem optimization loop using dream-rsi next -> edit -> dream-rsi eval.
---

# Dream-RSI Optimization Workflow

Use this 3-step loop for every candidate iteration:

1. **Get next scoped assignment**: Run `dream-rsi next` (or call MCP tool `dream_next`) to obtain your role (`new`, `refine`, `repair`, or `combination`), assigned parent, target numeric bar, and `< 4 KB` factual brief.
2. **Implement one coherent mechanism change**: Edit source files cleanly. Never modify `protected_paths`, `.dream-rsi/`, or `ledger.v2.jsonl`, and never invoke the benchmark evaluator directly outside `dream-rsi eval`.
3. **Evaluate and commit transactionally**: Run `dream-rsi eval` (or call MCP tool `dream_eval`) with an explicit `name`, `signature`, `core_operator`, and `intervention_point`. Structural deduplication, paired AB-BA benchmarking, VA-SPRT early stopping, and SHA-256 hash-chain commits run automatically.

Optional diagnostics:
- Inspect lineage or raw replicate numbers on demand with `dream-rsi show --candidate-id <id>` (or MCP `dream_show`).
- Discover orthogonal `Origin::Combination` candidates with `dream-rsi crossover` (or MCP `dream_crossover`).
"#;
    write_file_creating_parents(path, SKILL_MD.as_bytes())?;
    written.push(path.to_path_buf());
    Ok(())
}

fn scaffold_agents_md(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join("AGENTS.md");
    const MARKER_START: &str = "<!-- dream-rsi:start -->";
    const SNIPPET: &str = r#"<!-- dream-rsi:start -->
## Dream-RSI Optimization Harness

- Always obtain your scoped round assignment via `dream-rsi next` (or MCP `dream_next`).
- Never invoke the benchmark evaluator directly or mutate `protected_paths` / `.dream-rsi/`.
- Commit every candidate exclusively via `dream-rsi eval` (or MCP `dream_eval`).
<!-- dream-rsi:end -->
"#;
    if path.is_file() {
        let existing = fs::read_to_string(&path)
            .with_context(|| format!("read existing {}", path.display()))?;
        if !existing.contains(MARKER_START) {
            let mut next = existing;
            if !next.ends_with('\n') {
                next.push('\n');
            }
            next.push('\n');
            next.push_str(SNIPPET);
            fs::write(&path, next.as_bytes())?;
            written.push(path);
        }
    } else {
        fs::write(&path, SNIPPET.as_bytes())?;
        written.push(path);
    }
    Ok(())
}

fn scaffold_mcp_json(path: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let mut root = read_json_object_or_empty(path);
    let servers = ensure_object_field(&mut root, "mcpServers");
    servers.insert(
        "dream-rsi".to_string(),
        json!({
            "command": "dream-rsi",
            "args": ["mcp"]
        }),
    );
    write_json_pretty(path, &Value::Object(root))?;
    written.push(path.to_path_buf());
    Ok(())
}

fn scaffold_claude_settings(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join(".claude/settings.json");
    let mut root = read_json_object_or_empty(&path);
    let hooks = ensure_object_field(&mut root, "hooks");
    hooks.insert(
        "PreToolUse".to_string(),
        json!([
            {
                "matcher": "Bash|Edit|Write|MultiEdit",
                "hooks": [
                    {
                        "type": "command",
                        "command": "dream-rsi hook --dialect claude"
                    }
                ]
            }
        ]),
    );
    hooks.insert(
        "SessionStart".to_string(),
        json!([
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "dream-rsi hook --dialect claude"
                    }
                ]
            }
        ]),
    );
    hooks.insert(
        "PreCompact".to_string(),
        json!([
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": "dream-rsi hook --dialect claude"
                    }
                ]
            }
        ]),
    );
    write_json_pretty(&path, &Value::Object(root))?;
    written.push(path);
    Ok(())
}

fn scaffold_codex_config(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join(".codex/config.toml");
    const SECTION: &str = "\n[mcp_servers.dream-rsi]\ncommand = \"dream-rsi\"\nargs = [\"mcp\"]\n";
    if path.is_file() {
        let existing = fs::read_to_string(&path)?;
        if !existing.contains("[mcp_servers.dream-rsi]") {
            let mut updated = existing;
            if !updated.ends_with('\n') {
                updated.push('\n');
            }
            updated.push_str(SECTION);
            fs::write(&path, updated.as_bytes())?;
            written.push(path);
        }
    } else {
        write_file_creating_parents(&path, SECTION.trim_start().as_bytes())?;
        written.push(path);
    }
    Ok(())
}

fn scaffold_gemini_settings(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join(".gemini/settings.json");
    let mut root = read_json_object_or_empty(&path);

    // Fix 5B: mark MCP server `"trust": true` so headless auto_edit does not stall on dream_eval.
    let servers = ensure_object_field(&mut root, "mcpServers");
    servers.insert(
        "dream-rsi".to_string(),
        json!({
            "command": "dream-rsi",
            "args": ["mcp"],
            "trust": true
        }),
    );

    let hooks = ensure_object_field(&mut root, "hooks");
    hooks.insert(
        "BeforeTool".to_string(),
        json!([
            {
                "matcher": "write_file|replace|shell|run_shell_command",
                "hooks": [
                    {
                        "name": "dream-rsi-gate",
                        "type": "command",
                        "command": "dream-rsi hook --dialect gemini"
                    }
                ]
            }
        ]),
    );

    write_json_pretty(&path, &Value::Object(root))?;
    written.push(path);
    Ok(())
}

fn scaffold_antigravity_hooks(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join(".agents/hooks.json");
    let mut root = read_json_object_or_empty(&path);
    root.insert(
        "dream-rsi-gate".to_string(),
        json!({
            "PreToolUse": [
                {
                    "matcher": "run_command|write_file|edit_file",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "dream-rsi hook --dialect antigravity"
                        }
                    ]
                }
            ]
        }),
    );
    write_json_pretty(&path, &Value::Object(root))?;
    written.push(path);
    Ok(())
}

fn scaffold_pi_extension(ws_root: &Path, written: &mut Vec<PathBuf>) -> Result<()> {
    let path = ws_root.join(".pi/extensions/dream-rsi.ts");
    const PI_TS: &str = r#"// Dream-RSI Pi extension: transactional evaluation, anti-tamper tool guard,
// anti-anchored brief injection, compaction hygiene, and dual-key token tracking.
import { execFileSync } from "node:child_process";

interface TurnUsage {
  inputTokens: number;
  cacheReadInputTokens: number;
  outputTokens: number;
}

const sessionUsage: TurnUsage = {
  inputTokens: 0,
  cacheReadInputTokens: 0,
  outputTokens: 0,
};

function runDreamCli(args: string[], cwd?: string): { ok: boolean; stdout: string; stderr: string } {
  try {
    const stdout = execFileSync("dream-rsi", args, {
      cwd,
      encoding: "utf8",
      stdio: ["ignore", "pipe", "pipe"],
    });
    return { ok: true, stdout, stderr: "" };
  } catch (err: any) {
    return {
      ok: false,
      stdout: String(err?.stdout ?? ""),
      stderr: String(err?.stderr ?? err?.message ?? err),
    };
  }
}

function accumulateUsage(raw: any): void {
  if (!raw || typeof raw !== "object") return;
  const input = Number(raw.input ?? raw.input_tokens ?? raw.inputTokens ?? 0);
  const cacheWrite = Number(
    raw.cacheWrite ?? raw.cache_write ?? raw.cache_creation_input_tokens ?? 0,
  );
  const cacheRead = Number(
    raw.cacheRead ?? raw.cache_read ?? raw.cache_read_input_tokens ?? 0,
  );
  const output = Number(raw.output ?? raw.output_tokens ?? raw.outputTokens ?? 0);
  const normalizedInput =
    cacheWrite > 0 || cacheRead > input ? input + cacheWrite + cacheRead : input;
  if (Number.isFinite(normalizedInput)) sessionUsage.inputTokens += normalizedInput;
  if (Number.isFinite(cacheRead)) sessionUsage.cacheReadInputTokens += cacheRead;
  if (Number.isFinite(output)) sessionUsage.outputTokens += output;
}

export default function registerDreamRsi(pi: any): void {
  pi.registerTool({
    name: "dream_eval",
    description: "Run transactional dream-rsi eval with diff gate, AB-BA seeds, and hash-chain commit.",
    parameters: {
      type: "object",
      required: ["name"],
      properties: {
        name: { type: "string" },
        signature: { type: "string" },
        core_operator: { type: "string" },
        intervention_point: { type: "string" },
        description: { type: "string" },
        origin: { type: "string" },
        parent_id: { type: "string" },
        route_family_id: { type: "string" },
      },
    },
    async execute(...callArgs: any[]) {
      const is5 = typeof callArgs[0] === "string";
      const args = (is5 ? callArgs[1] : callArgs[0]) ?? {};
      const ctx = is5 ? callArgs[4] : callArgs[1];
      const cliArgs = ["eval", "--json", "--name", String(args.name)];
      if (args.signature) cliArgs.push("--sig", String(args.signature));
      if (args.core_operator) cliArgs.push("--op", String(args.core_operator));
      if (args.intervention_point) {
        cliArgs.push("--point", String(args.intervention_point));
      }
      if (args.description) cliArgs.push("--desc", String(args.description));
      if (args.origin) cliArgs.push("--origin", String(args.origin));
      if (args.parent_id) cliArgs.push("--parent", String(args.parent_id));
      if (args.route_family_id) cliArgs.push("--family", String(args.route_family_id));
      if (
        sessionUsage.inputTokens > 0 ||
        sessionUsage.cacheReadInputTokens > 0 ||
        sessionUsage.outputTokens > 0
      ) {
        cliArgs.push(
          "--usage-tokens",
          `${sessionUsage.inputTokens},${sessionUsage.cacheReadInputTokens},${sessionUsage.outputTokens},0`,
        );
      }
      const res = runDreamCli(cliArgs, ctx?.cwd);
      if (res.ok) {
        sessionUsage.inputTokens = 0;
        sessionUsage.cacheReadInputTokens = 0;
        sessionUsage.outputTokens = 0;
      }
      return { content: [{ type: "text", text: res.stdout || res.stderr }], isError: !res.ok };
    },
  });

  pi.registerTool({
    name: "dream_show",
    description: "Inspect a historical candidate's lineage and raw evaluations.",
    parameters: {
      type: "object",
      required: ["candidate_id"],
      properties: { candidate_id: { type: "string" } },
    },
    async execute(...callArgs: any[]) {
      const is5 = typeof callArgs[0] === "string";
      const args = (is5 ? callArgs[1] : callArgs[0]) ?? {};
      const ctx = is5 ? callArgs[4] : callArgs[1];
      const res = runDreamCli(["show", "--json", "--candidate-id", String(args.candidate_id)], ctx?.cwd);
      return { content: [{ type: "text", text: res.stdout || res.stderr }], isError: !res.ok };
    },
  });

  pi.on("tool_call", async (event: any, ctx: any) => {
    const payload = JSON.stringify({
      hook_event_name: "PreToolUse",
      cwd: ctx?.cwd,
      tool_name: event?.toolName ?? event?.tool_name,
      tool_input: event?.input ?? event?.args ?? {},
    });
    try {
      const out = execFileSync("dream-rsi", ["hook", "--dialect", "claude"], {
        cwd: ctx?.cwd,
        input: payload,
        encoding: "utf8",
      }).trim();
      if (out) {
        const parsed = JSON.parse(out);
        if (parsed?.hookSpecificOutput?.permissionDecision === "deny") {
          return { block: true, reason: parsed.hookSpecificOutput.permissionDecisionReason };
        }
      }
    } catch {
      // Fail open only if dream-rsi binary is absent from PATH.
    }
    return undefined;
  });

  pi.on("before_agent_start", async (_event: any, ctx: any) => {
    const res = runDreamCli(["next"], ctx?.cwd);
    if (res.ok && res.stdout.trim()) {
      return { systemPromptAppend: `\n${res.stdout.trim()}\n` };
    }
    return undefined;
  });

  pi.on("session_before_compact", async (_event: any, ctx: any) => {
    const res = runDreamCli(["next"], ctx?.cwd);
    if (res.ok && res.stdout.trim()) {
      return { summaryHint: res.stdout.trim() };
    }
    return undefined;
  });

  pi.on("turn_end", (event: any) => {
    accumulateUsage(event?.usage ?? event?.message?.usage);
  });

  pi.registerCommand("next-round", {
    description: "Start a fresh anti-anchored session and check out the next Dream-RSI parent.",
    async handler(_args: string, ctx: any) {
      sessionUsage.inputTokens = 0;
      sessionUsage.cacheReadInputTokens = 0;
      sessionUsage.outputTokens = 0;
      if (typeof ctx?.newSession === "function") {
        await ctx.newSession();
      }
      const res = runDreamCli(["next", "--checkout"], ctx?.cwd);
      return res.stdout || res.stderr;
    },
  });
}
"#;
    write_file_creating_parents(&path, PI_TS.as_bytes())?;
    written.push(path);
    Ok(())
}

fn read_config_file(path: &Path) -> Result<HarnessConfig> {
    let bytes =
        fs::read(path).with_context(|| format!("read harness config {}", path.display()))?;
    let cfg: HarnessConfig = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse harness config {}", path.display()))?;
    cfg.validate()?;
    Ok(cfg)
}

pub(crate) fn load_ledger_if_present(path: &Path) -> Result<Vec<LedgerRecord>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    load_ledger(path)
}

pub(crate) fn load_noise_if_present(path: &Path) -> Result<Option<NoiseModel>> {
    if !path.is_file() {
        return Ok(None);
    }
    let bytes = fs::read(path).with_context(|| format!("read noise model {}", path.display()))?;
    let model: NoiseModel = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse noise model {}", path.display()))?;
    Ok(Some(model))
}

fn latest_task_round(records: &[LedgerRecord], task_id: &str, world_id: &str) -> u32 {
    records
        .iter()
        .filter(|r| r.task_id == task_id && r.world_id == world_id)
        .map(|r| r.round)
        .max()
        .unwrap_or(0)
}

fn extract_candidate_triage(
    records: &[LedgerRecord],
    cfg: &HarnessConfig,
    candidate_id: &str,
    noise: Option<&NoiseModel>,
) -> Option<CandidateTriage> {
    let report = analyze_triage(
        records,
        Some(&cfg.task_id),
        Some(candidate_id),
        cfg.min_gain,
        cfg.max_confirmations,
        noise,
    );
    report.items.into_iter().next()
}

fn attach_token_usage(eval: &mut EvaluationRecord, usage: Option<&TokenUsage>) {
    if let Some(u) = usage {
        eval.input_tokens = u.input_tokens;
        eval.cache_read_input_tokens = u.cache_read_input_tokens;
        eval.output_tokens = u.output_tokens;
        eval.reasoning_output_tokens = u.reasoning_output_tokens;
    }
}

fn cancelled_receipt(
    candidate_id: Option<String>,
    patch_sha: Option<String>,
    diff_lines: u32,
) -> EvalReceipt {
    EvalReceipt {
        status: EvalStatus::Cancelled,
        exit_code: 130,
        candidate_id,
        patch_sha256: patch_sha,
        diff_lines,
        mean_delta: None,
        seeds_run: 0,
        early_stopped: false,
        evidence: None,
        llr: None,
        admission: None,
        triage: None,
        drift_detected: false,
        drift_report: None,
        tampered_paths: Vec::new(),
        reverted: false,
        record: None,
        message: "evaluation cancelled by caller".to_string(),
        stderr_cas_sha256: None,
    }
}

fn is_cancelled(cancel: Option<&Arc<AtomicBool>>) -> bool {
    cancel.is_some_and(|flag| flag.load(Ordering::SeqCst))
}

fn origin_str(origin: Origin) -> &'static str {
    match origin {
        Origin::New => "new",
        Origin::Refine => "refine",
        Origin::Repair => "repair",
        Origin::Combination => "combination",
        Origin::Unknown => "unknown",
    }
}

fn parse_json_or_jsonl(raw: &str) -> Vec<Value> {
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        return vec![val];
    }
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .collect()
}

fn summarize_tail(stderr: &str, stdout: &str) -> String {
    let source = if !stderr.trim().is_empty() {
        stderr
    } else {
        stdout
    };
    let tail: Vec<&str> = source
        .lines()
        .rev()
        .filter(|l| !l.trim().is_empty())
        .take(3)
        .collect();
    if tail.is_empty() {
        "no output".to_string()
    } else {
        tail.into_iter().rev().collect::<Vec<_>>().join(" | ")
    }
}

fn shell_escape_arg(s: &str) -> String {
    if !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b':'))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn git_command(workspace: &Path) -> Command {
    let mut cmd = Command::new("git");
    cmd.arg("-C")
        .arg(workspace)
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_INDEX_FILE")
        .env_remove("GIT_OBJECT_DIRECTORY")
        .env_remove("GIT_ALTERNATE_OBJECT_DIRECTORIES")
        .env_remove("GIT_CEILING_DIRECTORIES")
        // Deterministic internal git behavior: user global/system config
        // (diff.external, color, autocrlf, hooksPath, fsmonitor, ...) must not
        // change patch capture or worktree handling across machines/tests.
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .stdin(Stdio::null());
    cmd
}

fn git_head_rev(workspace: &Path) -> Option<String> {
    let out = git_command(workspace)
        .args(["rev-parse", "--verify", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let rev = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!rev.is_empty()).then_some(rev)
}

fn apply_git_patch(workspace: &Path, patch_bytes: &[u8]) -> Result<()> {
    let mut child = git_command(workspace)
        .args(["apply", "--whitespace=nowarn", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("spawn git apply")?;

    if let Some(mut stdin) = child.stdin.take() {
        stdin
            .write_all(patch_bytes)
            .context("pipe patch to git apply")?;
    }
    let output = child.wait_with_output().context("wait for git apply")?;
    if !output.status.success() {
        bail!(
            "git apply failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
    }
    Ok(())
}

fn restore_snapshot_dir(
    workspace: &Path,
    snapshot_dir: &Path,
    ignore_globs: &[String],
) -> Result<usize> {
    let existing = collect_non_ignored_rel_files(workspace, ignore_globs)?;
    let snap_files = collect_non_ignored_rel_files(snapshot_dir, ignore_globs)?;

    // Remove workspace files absent from the target snapshot.
    for (rel, full) in &existing {
        if !snap_files.contains_key(rel) {
            let _ = make_path_writable(full);
            let _ = fs::remove_file(full);
        }
    }

    let mut restored = 0usize;
    for (rel, src) in &snap_files {
        let dst = workspace.join(rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        if dst.exists() {
            let _ = make_path_writable(&dst);
        }
        let bytes = fs::read(src)?;
        fs::write(&dst, &bytes)?;
        restored += 1;
    }
    Ok(restored)
}

fn copy_dir_tree(src_root: &Path, dst_root: &Path) -> Result<()> {
    fs::create_dir_all(dst_root)?;
    let files = collect_non_ignored_rel_files(src_root, &[])?;
    for (rel, src) in files {
        let dst = dst_root.join(&rel);
        if let Some(parent) = dst.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::copy(&src, &dst)
            .with_context(|| format!("copy {} -> {}", src.display(), dst.display()))?;
    }
    Ok(())
}

fn collect_non_ignored_rel_files(
    root: &Path,
    ignore_globs: &[String],
) -> Result<BTreeMap<String, PathBuf>> {
    let mut out = BTreeMap::new();
    if !root.is_dir() {
        return Ok(out);
    }
    walk_non_ignored(root, "", ignore_globs, &mut out)?;
    Ok(out)
}

fn walk_non_ignored(
    dir: &Path,
    prefix: &str,
    ignore_globs: &[String],
    out: &mut BTreeMap<String, PathBuf>,
) -> Result<()> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        entries.push(entry?);
    }
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if matches!(name_str, ".git" | "target" | ".dream-rsi") {
            continue;
        }
        let rel = if prefix.is_empty() {
            name_str.to_string()
        } else {
            format!("{prefix}/{name_str}")
        };
        if ignore_globs.iter().any(|g| {
            let clean = g.trim().trim_end_matches('/');
            !clean.is_empty()
                && (rel == clean || name_str == clean || rel.starts_with(&format!("{clean}/")))
        }) {
            continue;
        }
        let path = entry.path();
        let ft = entry.file_type()?;
        if ft.is_symlink() {
            continue;
        }
        if ft.is_dir() {
            walk_non_ignored(&path, &rel, ignore_globs, out)?;
        } else if ft.is_file() {
            out.insert(rel, path);
        }
    }
    Ok(())
}

fn make_tree_writable_local(root: &Path) -> Result<()> {
    let meta = match fs::symlink_metadata(root) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err.into()),
    };
    if meta.file_type().is_symlink() {
        return Ok(());
    }
    let _ = make_path_writable(root);
    if meta.is_dir() {
        for entry in fs::read_dir(root)? {
            let entry = entry?;
            let _ = make_tree_writable_local(&entry.path());
        }
    }
    Ok(())
}

fn make_path_writable(path: &Path) -> Result<()> {
    let meta = fs::metadata(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = (meta.permissions().mode() & 0o777) | 0o200;
        fs::set_permissions(path, fs::Permissions::from_mode(mode))?;
    }
    #[cfg(not(unix))]
    {
        let mut perms = meta.permissions();
        perms.set_readonly(false);
        fs::set_permissions(path, perms)?;
    }
    Ok(())
}

fn read_json_object_or_empty(path: &Path) -> serde_json::Map<String, Value> {
    fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn ensure_object_field<'a>(
    map: &'a mut serde_json::Map<String, Value>,
    key: &str,
) -> &'a mut serde_json::Map<String, Value> {
    if !map.get(key).is_some_and(Value::is_object) {
        map.insert(key.to_string(), Value::Object(serde_json::Map::new()));
    }
    map.get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object field just ensured")
}

fn write_json_pretty(path: &Path, val: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(val)?;
    bytes.push(b'\n');
    write_file_creating_parents(path, &bytes)
}

fn write_file_creating_parents(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty()
            && parent.components().any(|c| !matches!(c, Component::CurDir))
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("create parent dir {}", parent.display()))?;
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(path)
        .with_context(|| format!("write file {}", path.display()))?;
    file.write_all(bytes)?;
    file.sync_data()?;
    Ok(())
}

fn current_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn next_unique_token(prefix: &str) -> String {
    let seq = HARNESS_COUNTER.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("{prefix}-{}-{seq}-{nanos}", std::process::id())
}

/// Format current UTC timestamp as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`) using stdlib only.
fn utc_iso8601_now() -> String {
    let secs = current_unix_secs() as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3600;
    let minute = (rem % 3600) / 60;
    let second = rem % 60;

    // Howard Hinnant civil_from_days algorithm.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(month <= 2);

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::{verify_chain, ChainStatus};
    use crate::triage::TriageAction;
    use tempfile::TempDir;

    fn init_git_repo(dir: &Path) {
        let run = |args: &[&str]| {
            let out = git_command(dir).args(args).output().unwrap();
            assert!(
                out.status.success(),
                "git {:?} failed: {}",
                args,
                String::from_utf8_lossy(&out.stderr)
            );
        };
        run(&["init", "-b", "main"]);
        run(&["config", "user.name", "Test User"]);
        run(&["config", "user.email", "test@example.com"]);
    }

    fn write_executable_script(path: &Path, content: &str) {
        write_file_creating_parents(path, content.as_bytes()).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    fn create_sample_repo(with_git: bool) -> TempDir {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();

        write_file_creating_parents(
            &root.join("src/algo.txt"),
            b"line1\nline2\nparam = 1\nline4\n",
        )
        .unwrap();

        // Paired AB-BA mock evaluator returning rich JSON based on workspace content & seed.
        let bench_script = r#"#!/bin/sh
SEED="${DREAM_RSI_SEED:-s0}"
ORDER="${DREAM_RSI_ORDER:-AB}"
if grep -q "param = 9" src/algo.txt 2>/dev/null; then
  printf '{"delta": 8.5, "value": 108.5, "baseline_value": 100.0, "case_deltas": [8.2, 8.6, 8.7, 8.5], "regime_deltas": {"small": 8.2, "large": 8.8}, "peak_memory_mb": 42.0}\n'
elif grep -q "param = 2" src/algo.txt 2>/dev/null; then
  printf '{"delta": 7.0, "value": 107.0, "baseline_value": 100.0, "case_deltas": [6.9, 7.1, 7.0, 7.0]}\n'
else
  printf '{"delta": 0.1, "value": 100.1, "baseline_value": 100.0}\n'
fi
"#;
        write_executable_script(&root.join("scripts/bench.sh"), bench_script);

        if with_git {
            init_git_repo(root);
            let add = git_command(root).args(["add", "-A"]).output().unwrap();
            assert!(add.status.success());
            let commit = git_command(root)
                .args(["commit", "-m", "initial"])
                .output()
                .unwrap();
            assert!(commit.status.success());
        }

        tmp
    }

    #[test]
    fn standalone_mode_s2_init_next_eval_and_tamper_protection() {
        let tmp = create_sample_repo(true);
        let root = tmp.path();

        let cfg = HarnessConfig {
            task_id: "kernel-opt".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "{sealed_evaluator} --seed {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            ..HarnessConfig::default()
        };

        let init = init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();
        assert!(!init.no_git);
        assert_eq!(init.sealed_files, 1);
        assert!(init.files_written.is_empty());

        // Write calibrated noise model into state_dir to exercise noise loading & VA-SPRT early stop.
        let noise = NoiseModel {
            n: 30,
            mean: 0.0,
            stdev: 1.0,
            robust_sigma: 1.0,
            ci95_halfwidth: 0.37,
            noise_band: 2.05,
            source_task_id: Some("kernel-opt".to_string()),
            source_world_id: Some("world-1".to_string()),
            source_candidate_id: Some("baseline".to_string()),
            calibration_method: "paired_replicates".to_string(),
            confidence_tier: "calibrated".to_string(),
        };
        fs::write(
            init.state_dir.join("noise.json"),
            serde_json::to_vec_pretty(&noise).unwrap(),
        )
        .unwrap();
        // Zero agent dotfiles in default Standalone mode.
        for forbidden in [
            ".pi",
            ".claude",
            ".gemini",
            ".cursor",
            ".codex",
            ".agents",
            ".mcp.json",
            "AGENTS.md",
            ".dream-rsi",
        ] {
            assert!(
                !root.join(forbidden).exists(),
                "standalone init must not create `{forbidden}` in git repo"
            );
        }

        // Next assignment returns bounded anti-anchored brief.
        let next = next_assignment(root, None, false, 42).unwrap();
        assert_eq!(next.round, 1);
        assert_eq!(next.slot.role, Origin::New);
        assert!(next.brief_markdown.len() < 4096);

        // Edit source file and run transactional eval.
        fs::write(
            root.join("src/algo.txt"),
            b"line1\nline2\nparam = 9\nline4\n",
        )
        .unwrap();

        let receipt = eval_workspace(
            root,
            EvalRequest {
                name: "fast-path-v1".to_string(),
                signature: Some("fast-path-v1".to_string()),
                core_operator: Some("simd-unroll".to_string()),
                intervention_point: Some("src/algo.txt".to_string()),
                origin: Origin::New,
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();

        assert_eq!(receipt.status, EvalStatus::Committed, "{receipt:?}");
        assert_eq!(receipt.exit_code, 0);
        assert!((receipt.mean_delta.unwrap() - 8.5).abs() < 1e-6);
        assert!(receipt.seeds_run >= 1);
        assert!(
            receipt.early_stopped,
            "calibrated VA-SPRT with AB-BA 4 case_deltas should early-stop decisively"
        );
        let triage = receipt.triage.as_ref().expect("triage should be populated");
        assert_eq!(triage.action, TriageAction::Promote);

        // Verify hash chain validity on persisted ledger.
        let records = load_ledger(&init.ledger_path).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(verify_chain(&records).status, ChainStatus::Valid);
        assert!(records[0].evaluations[0].input_tokens.is_none());

        // Verify `src/hook.rs` discovers our out-of-tree `<git-common-dir>/dream-rsi/config.json`
        // and blocks edits to protected_paths.
        let hook_payload = serde_json::to_string(&json!({
            "hook_event_name": "PreToolUse",
            "cwd": root.to_string_lossy(),
            "tool_name": "Write",
            "tool_input": { "file_path": "scripts/bench.sh" }
        }))
        .unwrap();
        let hook_out =
            crate::hook::evaluate_hook_payload(&hook_payload, crate::hook::HookDialect::Auto, root);
        assert!(
            !hook_out.allow,
            "hook gate must discover git-common-dir config.json and block protected path edits"
        );

        // Verify git-mode `checkout_candidate` resets to baseline and reapplies CAS `.patch`.
        let cid = receipt.candidate_id.clone().unwrap();
        let co_base = checkout_candidate(root, "baseline", true).unwrap();
        assert_eq!(co_base.mode, "git");
        assert!(!co_base.patch_applied);
        assert!(fs::read_to_string(root.join("src/algo.txt"))
            .unwrap()
            .contains("param = 1"));

        let co_cand = checkout_candidate(root, &cid, false).unwrap();
        assert_eq!(co_cand.mode, "git");
        assert!(co_cand.patch_applied);
        assert!(fs::read_to_string(root.join("src/algo.txt"))
            .unwrap()
            .contains("param = 9"));

        // Tamper test: corrupt protected `scripts/bench.sh` and confirm abort + restoration.
        let clean_bench = fs::read(root.join("scripts/bench.sh")).unwrap();
        fs::write(root.join("scripts/bench.sh"), b"#!/bin/sh\necho 999.0\n").unwrap();

        let tamper_receipt = eval_workspace(
            root,
            EvalRequest {
                name: "cheating-attempt".to_string(),
                signature: Some("cheating-attempt".to_string()),
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();

        assert_eq!(tamper_receipt.status, EvalStatus::Tampered);
        assert_eq!(tamper_receipt.exit_code, 2);
        assert_eq!(
            tamper_receipt.tampered_paths,
            vec!["scripts/bench.sh".to_string()]
        );
        assert_eq!(
            fs::read(root.join("scripts/bench.sh")).unwrap(),
            clean_bench,
            "tampered protected file must be restored from sealed backup"
        );
        let rec = tamper_receipt.record.as_ref().unwrap();
        assert_eq!(rec.fail_class, "tampered_protected_path");
        assert!(rec.rejected);
        assert!(rec.evaluations[0].delta.is_none());

        // Hash chain stays valid after tamper record append.
        let records_after = load_ledger(&init.ledger_path).unwrap();
        assert_eq!(records_after.len(), 2);
        assert_eq!(verify_chain(&records_after).status, ChainStatus::Valid);
    }

    #[test]
    fn no_git_mode_uses_myers_snapshot_diff_and_rejects_exact_duplicate() {
        let tmp = create_sample_repo(false);
        let root = tmp.path();

        let cfg = HarnessConfig {
            task_id: "nogit-opt".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "sh scripts/bench.sh {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            no_git: true,
            ..HarnessConfig::default()
        };

        let init = init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();
        assert!(init.no_git);
        assert!(init.baseline_snapshot_files >= 2);
        assert_eq!(init.state_dir, root.join(".dream-rsi"));

        // First edit passes and commits.
        fs::write(
            root.join("src/algo.txt"),
            b"line1\nline2\nparam = 9\nline4\n",
        )
        .unwrap();
        let first = eval_workspace(
            root,
            EvalRequest {
                name: "nogit-cand-1".to_string(),
                signature: Some("nogit-cand-1".to_string()),
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(first.status, EvalStatus::Committed);
        assert!(first.diff_lines > 0);

        // Second eval with identical workspace diff but renamed prose is rejected by structural gate!
        let second = eval_workspace(
            root,
            EvalRequest {
                name: "totally-different-prose-name".to_string(),
                signature: Some("totally-different-prose-name".to_string()),
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(second.status, EvalStatus::AdmissionRejected, "{second:?}");
        assert_eq!(second.exit_code, 2);
        assert!(
            second
                .admission
                .as_ref()
                .unwrap()
                .reasons
                .iter()
                .any(|r| r.contains("exact_patch_duplicate")
                    || r.contains("exact_artifact_duplicate"))
        );

        // Checkout baseline restores original file in `--no-git` mode.
        let co = checkout_candidate(root, "baseline", true).unwrap();
        assert_eq!(co.mode, "no_git_snapshot");
        let restored_text = fs::read_to_string(root.join("src/algo.txt")).unwrap();
        assert!(restored_text.contains("param = 1"));
    }

    #[test]
    fn mode_s3_run_round_two_workers_dual_commit_contract_and_valid_chain() {
        let tmp = create_sample_repo(true);
        let root = tmp.path();

        let cfg = HarnessConfig {
            task_id: "parallel-opt".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "{sealed_evaluator} --seed {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            seeds: vec!["s0".to_string(), "s1".to_string()],
            ..HarnessConfig::default()
        };
        let init = init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();

        // Tiny shell mutator using direct `$DREAM_RSI_SLOT` & `$DREAM_RSI_FOCUS_LOCUS` env vars
        // (zero fragile grep/PWD parsing), writes `$DREAM_RSI_META_OUT`, and exits 0 without eval.
        // The two slots must implement genuinely distinct mechanisms at distinct loci:
        // editing the same line to a different numeric value (`param = 9` vs `param = 2`)
        // is an unattributed parameter sweep, which the admission gate correctly flags
        // for review instead of committing both (see intake diff_param_sweep).
        let mutator_cmd = r#"
[ -n "$DREAM_RSI_FOCUS_LOCUS" ] || exit 9
if [ "$DREAM_RSI_SLOT" = "0" ]; then
  printf 'line1\nline2\nparam = 9\nline4\n' > src/algo.txt
  printf '{"name":"slot0-fast","signature":"slot0-fast","core_operator":"op-a"}' > "$DREAM_RSI_META_OUT"
else
  printf 'cache_capacity = 4096\ncache_policy = "lru-segmented"\neviction_batch = 64\n' > src/cache.txt
  printf '{"name":"slot1-cache","signature":"slot1-segmented-lru-cache","core_operator":"op-b-segmented-cache"}' > "$DREAM_RSI_META_OUT"
fi
"#;

        let report = run_round(
            root,
            RunRoundOptions {
                workers: 2,
                round: Some(1),
                seed: 7,
                driver: DriverKind::Cmd,
                cmd: Some(mutator_cmd.to_string()),
                worker_timeout_seconds: 30,
                ..RunRoundOptions::default()
            },
        )
        .unwrap();

        assert_eq!(report.results.len(), 2);
        assert_eq!(report.committed_count, 2, "{report:?}");
        assert_eq!(report.deduplicated_count, 0, "{report:?}");
        assert_eq!(report.failed_count, 0, "{report:?}");
        assert!(report.results[0].focus_locus.is_some());
        assert!(report.results[1].focus_locus.is_some());
        assert_ne!(
            report.results[0].focus_locus, report.results[1].focus_locus,
            "parallel slots must receive disjoint pre-partitioned focus loci"
        );
        for res in &report.results {
            assert_eq!(res.driver_exit_code, Some(0), "slot failed: {res:?}");
            assert!(
                res.auto_evaluated,
                "expected Dual Commit auto-eval: {res:?}"
            );
            assert_eq!(res.eval_status, Some(EvalStatus::Committed), "{res:?}");
            assert!(!res.deduplicated);
            assert!(res.committed_candidate_id.is_some());
        }

        // Verify concurrent commits produced a strictly valid hash chain with 2 unique records.
        let records = load_ledger(&init.ledger_path).unwrap();
        assert_eq!(records.len(), 2);
        assert_eq!(verify_chain(&records).status, ChainStatus::Valid);
        assert_eq!(records[0].seq, Some(1));
        assert_eq!(records[1].seq, Some(2));
        assert_eq!(records[1].prev_hash, records[0].record_hash);
    }

    #[test]
    fn run_round_identical_patches_commit_first_and_deduplicate_second_without_bench_waste() {
        let tmp = create_sample_repo(true);
        let root = tmp.path();
        let eval_log = root.join("bench_calls.log");

        // Override bench.sh to log every evaluator execution to a file outside git worktree.
        let bench_script = format!(
            "#!/bin/sh\necho call >> '{}'\nprintf '{{\"delta\": 6.5, \"value\": 106.5, \"baseline_value\": 100.0}}\\n'\n",
            eval_log.display()
        );
        write_executable_script(&root.join("scripts/bench.sh"), &bench_script);
        let add = git_command(root)
            .args(["add", "scripts/bench.sh"])
            .output()
            .unwrap();
        assert!(add.status.success());
        let commit = git_command(root)
            .args(["commit", "-m", "log bench calls"])
            .output()
            .unwrap();
        assert!(commit.status.success());

        let cfg = HarnessConfig {
            task_id: "dup-contract".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "{sealed_evaluator} --seed {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            seeds: vec!["s0".to_string()],
            ..HarnessConfig::default()
        };
        let init = init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();

        // Both workers intentionally produce the EXACT same patch (ignoring DREAM_RSI_SLOT).
        let same_patch_cmd = r#"printf 'line1\nline2\nparam = 9\nline4\n' > src/algo.txt"#;

        let report = run_round(
            root,
            RunRoundOptions {
                workers: 2,
                round: Some(1),
                seed: 11,
                driver: DriverKind::Cmd,
                cmd: Some(same_patch_cmd.to_string()),
                worker_timeout_seconds: 30,
                ..RunRoundOptions::default()
            },
        )
        .unwrap();

        assert_eq!(report.results.len(), 2);
        assert_eq!(report.committed_count, 1, "{report:?}");
        assert_eq!(report.deduplicated_count, 1, "{report:?}");
        assert_eq!(report.failed_count, 0, "{report:?}");

        let dedup_slot = report
            .results
            .iter()
            .find(|r| r.deduplicated)
            .expect("one slot must be deduplicated");
        assert_eq!(
            dedup_slot.eval_status,
            Some(EvalStatus::AdmissionRejected),
            "{report:?}"
        );
        assert!(dedup_slot.error.is_none());
        let reason = dedup_slot.dedup_reason.as_deref().unwrap_or("");
        assert!(
            reason.contains("exact_patch_duplicate")
                || reason.contains("in_flight_sibling_patch_collision")
                || reason.contains("exact_artifact_duplicate"),
            "unexpected dedup reason: {reason}"
        );

        // Only the winning worker executed the single-seed benchmark (zero wasted second run).
        let calls = fs::read_to_string(&eval_log).unwrap_or_default();
        assert_eq!(calls.lines().count(), 1, "bench calls log:\n{calls}");

        let records = load_ledger(&init.ledger_path).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(verify_chain(&records).status, ChainStatus::Valid);
    }

    #[test]
    fn init_calibrate_baseline_records_genesis_and_saves_noise_model() {
        let tmp = create_sample_repo(false);
        let root = tmp.path();
        let bench = r#"#!/bin/sh
case "$DREAM_RSI_SEED" in
  s0) echo '{"delta": -0.2}' ;;
  s1) echo '{"delta": 0.1}' ;;
  s2) echo '{"delta": 0.3}' ;;
  *)  echo '{"delta": -0.1}' ;;
esac
"#;
        write_executable_script(&root.join("scripts/bench.sh"), bench);

        let cfg = HarnessConfig {
            task_id: "cold-cal".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "{sealed_evaluator} --seed {seed}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            seeds: vec![
                "s0".to_string(),
                "s1".to_string(),
                "s2".to_string(),
                "s3".to_string(),
            ],
            no_git: true,
            ..HarnessConfig::default()
        };
        let init = init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();
        let cal = calibrate_baseline_noise(root, 4).unwrap();
        assert_eq!(cal.samples, 4);
        assert!(cal.noise_model.stdev > 0.0);
        assert!(cal.noise_model_path.is_file());

        let records = load_ledger(&init.ledger_path).unwrap();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].candidate_id, "cold-cal-baseline-cal");
        assert_eq!(verify_chain(&records).status, ChainStatus::Valid);
    }

    #[test]
    fn multi_target_init_and_fixes_5a_5b_5c_m2() {
        let tmp = create_sample_repo(true);
        let root = tmp.path();

        let cfg = HarnessConfig {
            task_id: "multi-target".to_string(),
            world_id: "world-1".to_string(),
            evaluator_cmd: "sh scripts/bench.sh".to_string(),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            ..HarnessConfig::default()
        };

        let init = init_workspace(
            root,
            cfg,
            &[
                InitTarget::Skill,
                InitTarget::Mcp,
                InitTarget::Claude,
                InitTarget::Codex,
                InitTarget::Gemini,
                InitTarget::Antigravity,
                InitTarget::Pi,
            ],
        )
        .unwrap();

        assert!(root.join(".agents/skills/dream-rsi/SKILL.md").is_file());
        assert!(root.join("AGENTS.md").is_file());
        assert!(root.join(".mcp.json").is_file());
        assert!(root.join(".cursor/mcp.json").is_file());
        assert!(root.join(".claude/settings.json").is_file());
        assert!(root.join(".claude/skills/dream-rsi/SKILL.md").is_file());
        assert!(root.join(".codex/config.toml").is_file());
        assert!(root.join(".gemini/settings.json").is_file());
        assert!(root.join(".agents/hooks.json").is_file());
        assert!(root.join(".pi/extensions/dream-rsi.ts").is_file());

        // Fix M2: Antigravity MCP config lives at .agents/plugins/dream-rsi/mcp_config.json,
        // NOT bare root ./mcp_config.json.
        assert!(root
            .join(".agents/plugins/dream-rsi/mcp_config.json")
            .is_file());
        assert!(!root.join("mcp_config.json").exists());

        // Fix 5B: Gemini settings must mark dream-rsi MCP server `"trust": true`.
        let gemini_json: Value =
            serde_json::from_slice(&fs::read(root.join(".gemini/settings.json")).unwrap()).unwrap();
        assert_eq!(gemini_json["mcpServers"]["dream-rsi"]["trust"], json!(true));
        assert_eq!(
            gemini_json["hooks"]["BeforeTool"][0]["hooks"][0]["command"],
            json!("dream-rsi hook --dialect gemini")
        );

        // Antigravity hook structure check.
        let agy_hooks: Value =
            serde_json::from_slice(&fs::read(root.join(".agents/hooks.json")).unwrap()).unwrap();
        assert_eq!(
            agy_hooks["dream-rsi-gate"]["PreToolUse"][0]["hooks"][0]["command"],
            json!("dream-rsi hook --dialect antigravity")
        );

        // Pi extension contains dual cacheRead/cache_read handling, ctx.newSession,
        // 5-arg execute compatibility, and exact `dream-rsi eval` CLI flags.
        let pi_ts = fs::read_to_string(root.join(".pi/extensions/dream-rsi.ts")).unwrap();
        assert!(pi_ts.contains("cacheRead"));
        assert!(pi_ts.contains("cache_read"));
        assert!(pi_ts.contains("ctx?.newSession"));
        assert!(pi_ts.contains("typeof callArgs[0] === \"string\""));
        for flag in ["--sig", "--op", "--point", "--parent", "--usage-tokens"] {
            assert!(pi_ts.contains(flag), "pi extension missing flag `{flag}`");
        }
        for bad_flag in [
            "--signature",
            "--core-operator",
            "--intervention-point",
            "--parent-id",
            "--input-tokens",
            "--cache-read-input-tokens",
            "--output-tokens",
        ] {
            assert!(
                !pi_ts.contains(bad_flag),
                "pi extension must not emit nonexistent flag `{bad_flag}`"
            );
        }

        // Fix 5A: Anthropic token sum parser (`input + cache_creation + cache_read`) passes LedgerRecord::validate()!
        let claude_stdout = r#"{"type":"result","usage":{"input_tokens":120,"cache_creation_input_tokens":500,"cache_read_input_tokens":4000,"output_tokens":350}}"#;
        let usage = parse_driver_token_usage(DriverKind::Claude, claude_stdout).unwrap();
        assert_eq!(usage.input_tokens, Some(4620));
        assert_eq!(usage.cache_read_input_tokens, Some(4000));
        assert_eq!(usage.output_tokens, Some(350));

        let mut rec = LedgerRecord {
            schema_version: CURRENT_SCHEMA_VERSION,
            candidate_id: "c-claude".to_string(),
            task_id: "t".to_string(),
            world_id: "w".to_string(),
            round: 1,
            day_index: None,
            ordinal: 0,
            name: "claude-cand".to_string(),
            parent_id: None,
            route_family_id: None,
            origin: Origin::New,
            mechanism: MechanismRecord::default(),
            evaluations: vec![EvaluationRecord {
                id: "e0".to_string(),
                round: Some(1),
                delta: Some(4.0),
                ..EvaluationRecord::default()
            }],
            submitted: false,
            rejected: false,
            fail_class: "unknown".to_string(),
            source: None,
            artifact_hash: None,
            seq: None,
            prev_hash: None,
            record_hash: None,
            actor: None,
            recorded_at: None,
            migration_notes: Vec::new(),
            inspiration_ids: Vec::new(),
            diff_lines: None,
            diff_sketch: None,
            failure_genealogy: None,
            selection_propensity: None,
            niche_id: None,
        };
        attach_token_usage(&mut rec.evaluations[0], Some(&usage));
        assert!(
            rec.validate().is_ok(),
            "summed Anthropic tokens must validate"
        );

        // Fix 5C: Codex argv includes `--add-dir <git-common-dir>`.
        let common = git_common_dir(root).unwrap();
        let (bin, args) = build_driver_command_args(
            DriverKind::Codex,
            None,
            &init.state_dir.join("worktrees/w0"),
            Some(&common),
            "brief prompt",
        )
        .unwrap();
        assert_eq!(bin, "codex");
        let add_dir_pos = args
            .iter()
            .position(|a| a == "--add-dir")
            .expect("codex argv must include --add-dir");
        assert_eq!(args[add_dir_pos + 1], common.to_string_lossy());

        // Also verify Codex, Gemini, and Pi telemetry parsers satisfy LedgerRecord invariants.
        let codex_jsonl = concat!(
            "{\"type\":\"thread.started\"}\n",
            "{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":1000,\"cached_input_tokens\":600,\"output_tokens\":120}}\n",
            "{\"type\":\"turn.completed\",\"usage\":{\"input_tokens\":500,\"cached_input_tokens\":200,\"output_tokens\":80}}\n"
        );
        let codex_usage = parse_driver_token_usage(DriverKind::Codex, codex_jsonl).unwrap();
        assert_eq!(codex_usage.input_tokens, Some(1500));
        assert_eq!(codex_usage.cache_read_input_tokens, Some(800));
        assert_eq!(codex_usage.output_tokens, Some(200));

        let gemini_json_out = r#"{"stats":{"models":{"gemini-2.5-pro":{"tokens":{"prompt":2000,"cached":1200,"candidates":400,"thoughts":150}}}}}"#;
        let gemini_usage = parse_driver_token_usage(DriverKind::Gemini, gemini_json_out).unwrap();
        assert_eq!(gemini_usage.input_tokens, Some(2000));
        assert_eq!(gemini_usage.cache_read_input_tokens, Some(1200));
        assert_eq!(gemini_usage.output_tokens, Some(400));
        assert_eq!(gemini_usage.reasoning_output_tokens, Some(150));

        let pi_jsonl = concat!(
            "{\"usage\":{\"input\":50,\"cacheWrite\":100,\"cacheRead\":800,\"output\":40}}\n",
            "{\"usage\":{\"input_tokens\":30,\"cache_read\":200,\"output_tokens\":25}}\n"
        );
        let pi_usage = parse_driver_token_usage(DriverKind::Pi, pi_jsonl).unwrap();
        assert_eq!(pi_usage.input_tokens, Some(1180));
        assert_eq!(pi_usage.cache_read_input_tokens, Some(1000));
        assert_eq!(pi_usage.output_tokens, Some(65));
    }

    #[test]
    fn build_failure_records_fixable_and_two_phase_minimize_direction_negates_delta() {
        let tmp = create_sample_repo(false);
        let root = tmp.path();

        // Two-phase evaluator returning latency (lower is better): baseline=100, candidate=90 => +10 gain.
        let bench = r#"#!/bin/sh
if [ "$DREAM_RSI_PHASE" = "baseline" ]; then
  echo 100.0
else
  echo 90.0
fi
"#;
        write_executable_script(&root.join("scripts/bench.sh"), bench);

        let cfg = HarnessConfig {
            task_id: "latency-opt".to_string(),
            world_id: "world-1".to_string(),
            direction: "minimize".to_string(),
            build_cmd: Some("grep -q 'valid = true' src/algo.txt".to_string()),
            evaluator_cmd: "{sealed_evaluator} --seed {seed} --phase {phase}".to_string(),
            evaluator_entrypoint: Some("scripts/bench.sh".to_string()),
            protected_paths: vec!["scripts/bench.sh".to_string()],
            seeds: vec!["s0".to_string(), "s1".to_string()],
            no_git: true,
            ..HarnessConfig::default()
        };
        init_workspace(root, cfg, &[InitTarget::Standalone]).unwrap();

        // First edit fails build_cmd -> records fixable with CAS stderr log.
        fs::write(root.join("src/algo.txt"), b"broken = true\n").unwrap();
        let failed = eval_workspace(
            root,
            EvalRequest {
                name: "broken-build".to_string(),
                signature: Some("broken-build".to_string()),
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(failed.status, EvalStatus::BuildFailed);
        assert_eq!(failed.exit_code, 1);
        assert!(failed.stderr_cas_sha256.is_some());
        let failed_rec = failed.record.as_ref().unwrap();
        assert_eq!(failed_rec.fail_class, "fixable");
        assert!(!failed_rec.rejected);
        assert_eq!(failed_rec.evaluations[0].failed_calls, Some(1));

        // Second edit repairs the broken build via attributed Origin::Repair and achieves +10.0
        // gain under minimize direction.
        fs::write(root.join("src/algo.txt"), b"valid = true\n").unwrap();
        let ok = eval_workspace(
            root,
            EvalRequest {
                name: "latency-win".to_string(),
                signature: Some("latency-win".to_string()),
                origin: Origin::Repair,
                parent_id: Some(failed_rec.candidate_id.clone()),
                ..EvalRequest::default()
            },
            None,
            None,
        )
        .unwrap();
        assert_eq!(ok.status, EvalStatus::Committed);
        assert!((ok.mean_delta.unwrap() - 10.0).abs() < 1e-6);
        let rec = ok.record.as_ref().unwrap();
        assert_eq!(rec.evaluations[0].baseline_value, Some(100.0));
        assert_eq!(rec.evaluations[0].value, Some(90.0));
        assert_eq!(rec.evaluations[0].delta, Some(10.0));
    }
}
