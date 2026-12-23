use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::cost::CostConfig;
use crate::model::{LedgerRecord, Origin};
use crate::stats::{classify_evidence, classify_evidence_sequential, EvidenceState, NoiseModel};

const DEFAULT_BETA: f64 = 0.5;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReplayConfig {
    pub min_gain: f64,
    pub workers: usize,
    pub parallelism_penalty: f64,
    pub default_beta: f64,
    pub betas: Vec<f64>,
    pub max_confirmations_per_candidate: usize,
    #[serde(default)]
    pub cost_config: Option<CostConfig>,
    #[serde(default)]
    pub noise: Option<NoiseModel>,
}

impl Default for ReplayConfig {
    fn default() -> Self {
        Self {
            min_gain: 3.0,
            workers: 8,
            parallelism_penalty: 0.05,
            default_beta: DEFAULT_BETA,
            betas: vec![0.0, 0.25, 0.5, 0.75, 1.0],
            max_confirmations_per_candidate: 2,
            cost_config: None,
            noise: None,
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[serde(rename_all = "kebab-case")]
pub enum PolicyKind {
    Fixed,
    #[serde(rename = "cap-2")]
    CapTwo,
    AdaptivePoint,
    AdaptiveCautious,
    EarlyStop,
}

impl PolicyKind {
    pub const ALL: [PolicyKind; 5] = [
        PolicyKind::Fixed,
        PolicyKind::CapTwo,
        PolicyKind::AdaptivePoint,
        PolicyKind::AdaptiveCautious,
        PolicyKind::EarlyStop,
    ];

    pub fn name(self) -> &'static str {
        match self {
            PolicyKind::Fixed => "fixed",
            PolicyKind::CapTwo => "cap-2",
            PolicyKind::AdaptivePoint => "adaptive-point",
            PolicyKind::AdaptiveCautious => "adaptive-cautious",
            PolicyKind::EarlyStop => "early-stop",
        }
    }
}

/// Configurable prefix-only exploration policy evaluated during offline
/// dreaming and chronological holdout selection.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParametricPolicy {
    pub name: String,
    pub plateau_narrow_after: usize,
    pub plateau_rest_after: Option<usize>,
    pub narrow_cap: usize,
    pub max_confirmations: usize,
    pub max_confirm_per_batch: usize,
    pub use_confirmed_evidence: bool,
    pub stop_after_plateau: Option<usize>,
    pub protect_repair_slot: bool,
    pub dedup_family_cooldown: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParametricPolicyReport {
    pub policy: ParametricPolicy,
    pub score: Option<f64>,
    pub scored_worlds: usize,
    pub probes: usize,
    pub cost_units: f64,
    pub submitted_total: usize,
    pub eligible_by_submission: Option<bool>,
    pub missed_submitted: Vec<MissedCandidate>,
    pub missed_high_gain: Vec<MissedCandidate>,
    pub unobserved_unknown: usize,
    pub per_world: Vec<WorldPolicyResult>,
}

#[derive(Clone, Copy, Debug)]
enum Controller<'a> {
    Builtin(PolicyKind),
    Parametric(&'a ParametricPolicy),
}

impl Controller<'_> {
    fn allow_confirm(self) -> bool {
        match self {
            Controller::Builtin(PolicyKind::AdaptiveCautious) => true,
            Controller::Builtin(_) => false,
            Controller::Parametric(policy) => {
                policy.max_confirmations > 0 && policy.max_confirm_per_batch > 0
            }
        }
    }

    fn max_confirmations(self, config: &ReplayConfig) -> usize {
        match self {
            Controller::Builtin(_) => config.max_confirmations_per_candidate,
            Controller::Parametric(policy) => policy.max_confirmations,
        }
    }

    fn max_confirm_per_batch(self) -> usize {
        match self {
            Controller::Builtin(PolicyKind::AdaptiveCautious) => 2,
            Controller::Builtin(_) => 0,
            Controller::Parametric(policy) => policy.max_confirm_per_batch,
        }
    }

    fn use_confirmed_evidence(self) -> bool {
        match self {
            Controller::Builtin(PolicyKind::AdaptiveCautious) => true,
            Controller::Builtin(_) => false,
            Controller::Parametric(policy) => policy.use_confirmed_evidence,
        }
    }

    fn protect_repair_slot(self) -> bool {
        match self {
            Controller::Builtin(PolicyKind::Fixed | PolicyKind::CapTwo) => false,
            Controller::Builtin(_) => true,
            Controller::Parametric(policy) => policy.protect_repair_slot,
        }
    }

    fn dedup_family_cooldown(self) -> bool {
        match self {
            Controller::Builtin(_) => false,
            Controller::Parametric(policy) => policy.dedup_family_cooldown,
        }
    }

    fn stop_after_plateau(self) -> Option<usize> {
        match self {
            Controller::Builtin(PolicyKind::EarlyStop) => Some(2),
            Controller::Builtin(_) => None,
            Controller::Parametric(policy) => policy.stop_after_plateau,
        }
    }

    fn is_simple_fifo(self) -> bool {
        matches!(
            self,
            Controller::Builtin(PolicyKind::Fixed | PolicyKind::CapTwo)
        )
    }
}

struct OrderContext<'a> {
    controller: Controller<'a>,
    world: &'a [&'a LedgerRecord],
    runtime: &'a [NodeRuntime],
    batch_size: usize,
    min_gain: f64,
    noise: Option<&'a NoiseModel>,
    max_confirmations: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ReplayReport {
    pub config: ReplayConfig,
    pub policies: Vec<PolicyReport>,
    pub warnings: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PolicyReport {
    pub policy: PolicyKind,
    pub score: Option<f64>,
    pub scored_worlds: usize,
    pub probes: usize,
    pub cost_units: f64,
    pub submitted_total: usize,
    pub eligible_by_submission: Option<bool>,
    pub missed_submitted: Vec<MissedCandidate>,
    pub missed_high_gain: Vec<MissedCandidate>,
    pub unobserved_unknown: usize,
    pub per_world: Vec<WorldPolicyResult>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct WorldPolicyResult {
    pub task_id: String,
    pub world_id: String,
    pub probes: usize,
    pub cost_units: f64,
    pub waves: usize,
    pub best_delta: Option<f64>,
    pub missed_submitted: Vec<MissedCandidate>,
    pub missed_high_gain: Vec<MissedCandidate>,
    pub unobserved_unknown: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct MissedCandidate {
    pub candidate_id: String,
    pub task_id: String,
    pub world_id: String,
    pub round: u32,
    pub name: String,
}

#[derive(Clone, Debug)]
struct NodeRuntime {
    revealed_evals: usize,
    cost_spent: f64,
}

impl NodeRuntime {
    /// Start a candidate in the unrevealed state.
    fn new() -> Self {
        Self {
            revealed_evals: 0,
            cost_spent: 0.0,
        }
    }

    /// Return whether at least one evaluation has been revealed.
    fn is_observed(&self) -> bool {
        self.revealed_evals > 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ActionKind {
    New,
    Confirm,
}

#[derive(Clone, Copy, Debug)]
struct SimAction {
    node_index: usize,
    kind: ActionKind,
}

struct ActionContext<'a> {
    parent_indices: &'a [Option<usize>],
    runtime: &'a [NodeRuntime],
    confirmed_this_round: &'a BTreeSet<usize>,
    min_gain: f64,
    noise: Option<&'a NoiseModel>,
    allow_confirm: bool,
    max_confirmations_per_candidate: usize,
}

#[derive(Clone, Debug)]
struct WaveEvent {
    round: u32,
    cost_units: f64,
    updates: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct WorldRun {
    probes: usize,
    cost_units: f64,
    waves: usize,
    best_delta: Option<f64>,
    runtime: Vec<NodeRuntime>,
    wave_events: Vec<WaveEvent>,
}

#[derive(Clone, Debug)]
struct SimState {
    plateau: usize,
    last_round_was_rest: bool,
    stopped: bool,
}

impl SimState {
    fn new() -> Self {
        Self {
            plateau: 0,
            last_round_was_rest: false,
            stopped: false,
        }
    }
}

/// Replay all built-in policies over task/world partitions using only
/// prefix-visible observations for decisions and strict candidate-level misses.
pub fn replay_all(records: &[LedgerRecord], config: &ReplayConfig) -> ReplayReport {
    let worlds = group_worlds(records);

    let policies = PolicyKind::ALL
        .into_iter()
        .map(|policy| evaluate_policy(policy, &worlds, config))
        .collect();

    let mut warnings = Vec::new();
    match config.noise.as_ref() {
        None => warnings.push(
            "no noise model supplied: single measurements remain points and cannot confirm gain or no-gain"
                .to_string(),
        ),
        Some(model) if model.confidence_tier == "low_confidence_proxy" => warnings.push(format!(
            "using low-confidence proxy noise model (method={}); treat confirmation decisions as provisional",
            model.calibration_method
        )),
        Some(_) => {}
    }
    if let Some(source_task) = config
        .noise
        .as_ref()
        .and_then(|noise| noise.source_task_id.as_deref())
    {
        if records
            .iter()
            .any(|record| record.task_id.as_str() != source_task)
        {
            warnings.push(format!(
                "noise model was calibrated on task `{source_task}` but is applied to other tasks"
            ));
        }
    }
    if records.iter().all(|record| !record.submitted) {
        warnings.push(
            "no submitted labels exist; missed_submitted is empty and not evidence of zero misses"
                .to_string(),
        );
    }
    if let Some(cost) = config.cost_config.as_ref() {
        let mut incomplete = 0;
        for evaluation in records.iter().flat_map(|record| record.evaluations.iter()) {
            if !cost.missing_weighted_components(evaluation).is_empty() {
                incomplete += 1;
            }
        }
        if incomplete > 0 {
            warnings.push(format!(
                "{incomplete} evaluations are missing weighted cost components; missing fields were valued at zero"
            ));
        }
    }

    ReplayReport {
        config: config.clone(),
        policies,
        warnings,
    }
}

/// Replay one or more parametric exploration policies over task/world partitions.
pub fn replay_parametric(
    records: &[LedgerRecord],
    policies: &[ParametricPolicy],
    config: &ReplayConfig,
) -> Vec<ParametricPolicyReport> {
    let worlds = group_worlds(records);
    policies
        .iter()
        .map(|policy| evaluate_parametric_worlds(policy, &worlds, config))
        .collect()
}

/// Evaluate one parametric policy over pre-grouped, deterministically sorted worlds.
pub(crate) fn evaluate_parametric_worlds(
    policy: &ParametricPolicy,
    worlds: &[Vec<&LedgerRecord>],
    config: &ReplayConfig,
) -> ParametricPolicyReport {
    let stats = evaluate_controller(Controller::Parametric(policy), worlds, config);
    ParametricPolicyReport {
        policy: policy.clone(),
        score: stats.score,
        scored_worlds: stats.scored_worlds,
        probes: stats.probes,
        cost_units: stats.cost_units,
        submitted_total: stats.submitted_total,
        eligible_by_submission: stats.eligible_by_submission,
        missed_submitted: stats.missed_submitted,
        missed_high_gain: stats.missed_high_gain,
        unobserved_unknown: stats.unobserved_unknown,
        per_world: stats.per_world,
    }
}

/// Partition ledger records into deterministically sorted `(task_id, world_id)` slices.
pub(crate) fn group_worlds(records: &[LedgerRecord]) -> Vec<Vec<&LedgerRecord>> {
    let mut grouped: BTreeMap<(String, String), Vec<&LedgerRecord>> = BTreeMap::new();
    for record in records {
        grouped
            .entry((record.task_id.clone(), record.world_id.clone()))
            .or_default()
            .push(record);
    }
    grouped
        .into_values()
        .map(|mut world| {
            world.sort_by(|left, right| {
                (left.round, left.ordinal, &left.candidate_id).cmp(&(
                    right.round,
                    right.ordinal,
                    &right.candidate_id,
                ))
            });
            world
        })
        .collect()
}

struct EvalStats {
    score: Option<f64>,
    scored_worlds: usize,
    probes: usize,
    cost_units: f64,
    submitted_total: usize,
    eligible_by_submission: Option<bool>,
    missed_submitted: Vec<MissedCandidate>,
    missed_high_gain: Vec<MissedCandidate>,
    unobserved_unknown: usize,
    per_world: Vec<WorldPolicyResult>,
}

/// Evaluate one built-in policy over all worlds and β points.
fn evaluate_policy(
    policy: PolicyKind,
    worlds: &[Vec<&LedgerRecord>],
    config: &ReplayConfig,
) -> PolicyReport {
    let stats = evaluate_controller(Controller::Builtin(policy), worlds, config);
    PolicyReport {
        policy,
        score: stats.score,
        scored_worlds: stats.scored_worlds,
        probes: stats.probes,
        cost_units: stats.cost_units,
        submitted_total: stats.submitted_total,
        eligible_by_submission: stats.eligible_by_submission,
        missed_submitted: stats.missed_submitted,
        missed_high_gain: stats.missed_high_gain,
        unobserved_unknown: stats.unobserved_unknown,
        per_world: stats.per_world,
    }
}

/// Shared evaluation harness for built-in and parametric controllers.
fn evaluate_controller(
    controller: Controller<'_>,
    worlds: &[Vec<&LedgerRecord>],
    config: &ReplayConfig,
) -> EvalStats {
    let mut world_scores = Vec::new();
    let mut per_world_results = Vec::new();
    let mut total_probes = 0;
    let mut total_cost = 0.0;
    let mut missed_submitted = BTreeMap::new();
    let mut missed_high_gain = BTreeMap::new();
    let mut unobserved_unknown = 0;
    let submitted_total = worlds
        .iter()
        .flat_map(|world| world.iter())
        .filter(|record| record.submitted)
        .count();

    for world in worlds {
        let mut beta_runs = Vec::new();
        let mut default_run = None;
        for beta in &config.betas {
            let run = run_world(controller, world, *beta, config);
            if (*beta - config.default_beta).abs() < f64::EPSILON {
                default_run = Some(run.clone());
            }
            beta_runs.push((*beta, run));
        }
        let default_run = default_run
            .unwrap_or_else(|| run_world(controller, world, config.default_beta, config));
        let misses = summarize_misses(world, &default_run, config.min_gain);
        for missed in &misses.missed_submitted {
            missed_submitted.insert(missed.candidate_id.clone(), missed.clone());
        }
        for missed in &misses.missed_high_gain {
            missed_high_gain.insert(missed.candidate_id.clone(), missed.clone());
        }
        unobserved_unknown += misses.unobserved_unknown;
        total_probes += default_run.probes;
        total_cost += default_run.cost_units;

        per_world_results.push(WorldPolicyResult {
            task_id: world[0].task_id.clone(),
            world_id: world[0].world_id.clone(),
            probes: default_run.probes,
            cost_units: default_run.cost_units,
            waves: default_run.waves,
            best_delta: default_run.best_delta,
            missed_submitted: misses.missed_submitted,
            missed_high_gain: misses.missed_high_gain,
            unobserved_unknown: misses.unobserved_unknown,
        });

        if let Some(score) = score_world(world, &beta_runs, config) {
            world_scores.push(score);
        }
    }

    EvalStats {
        score: (!world_scores.is_empty())
            .then(|| world_scores.iter().sum::<f64>() / world_scores.len() as f64),
        scored_worlds: world_scores.len(),
        probes: total_probes,
        cost_units: total_cost,
        submitted_total,
        eligible_by_submission: (submitted_total > 0).then_some(missed_submitted.is_empty()),
        missed_submitted: missed_submitted.into_values().collect(),
        missed_high_gain: missed_high_gain.into_values().collect(),
        unobserved_unknown,
        per_world: per_world_results,
    }
}

/// Run one controller/world/β episode while exposing only the revealed prefix.
fn run_world(
    controller: Controller<'_>,
    world: &[&LedgerRecord],
    beta: f64,
    config: &ReplayConfig,
) -> WorldRun {
    let index_by_id: BTreeMap<&str, usize> = world
        .iter()
        .enumerate()
        .map(|(index, record)| (record.candidate_id.as_str(), index))
        .collect();
    let parent_indices: Vec<Option<usize>> = world
        .iter()
        .map(|record| {
            record
                .parent_id
                .as_deref()
                .and_then(|parent| index_by_id.get(parent).copied())
        })
        .collect();
    let mut runtime: Vec<NodeRuntime> = (0..world.len()).map(|_| NodeRuntime::new()).collect();
    let mut state = SimState::new();
    let mut probes = 0;
    let mut cost_units = 0.0;
    let mut waves = 0;
    let mut wave_events = Vec::new();
    let max_confirmations = controller.max_confirmations(config);

    let rounds: BTreeSet<u32> = world
        .iter()
        .flat_map(|record| {
            std::iter::once(record.round).chain(
                record
                    .evaluations
                    .iter()
                    .filter_map(|evaluation| evaluation.round),
            )
        })
        .collect();
    for round in rounds {
        if state.stopped {
            break;
        }
        let mut confirmed_this_round = BTreeSet::new();
        let available = available_actions(
            world,
            round,
            &ActionContext {
                parent_indices: &parent_indices,
                runtime: &runtime,
                confirmed_this_round: &confirmed_this_round,
                min_gain: config.min_gain,
                noise: config.noise.as_ref(),
                allow_confirm: controller.allow_confirm(),
                max_confirmations_per_candidate: max_confirmations,
            },
        );
        let initial_available = available.len();
        if initial_available == 0 {
            continue;
        }
        let mut remaining = round_quota(
            controller,
            beta,
            config.workers,
            state.plateau,
            state.last_round_was_rest,
            initial_available,
        );
        let mut selected_any = false;
        let mut round_signals: Vec<EvidenceState> = Vec::new();

        while remaining > 0 {
            let available = available_actions(
                world,
                round,
                &ActionContext {
                    parent_indices: &parent_indices,
                    runtime: &runtime,
                    confirmed_this_round: &confirmed_this_round,
                    min_gain: config.min_gain,
                    noise: config.noise.as_ref(),
                    allow_confirm: controller.allow_confirm(),
                    max_confirmations_per_candidate: max_confirmations,
                },
            );
            if available.is_empty() {
                break;
            }
            let batch_size = config.workers.max(1).min(remaining).min(available.len());
            let batch = order_actions(
                available,
                &OrderContext {
                    controller,
                    world,
                    runtime: &runtime,
                    batch_size,
                    min_gain: config.min_gain,
                    noise: config.noise.as_ref(),
                    max_confirmations,
                },
            );
            if batch.is_empty() {
                break;
            }
            selected_any = true;

            for action in &batch {
                let record = world[action.node_index];
                let evaluation = &record.evaluations[runtime[action.node_index].revealed_evals];
                let evaluation_cost = evaluation.effective_cost(config.cost_config.as_ref());
                runtime[action.node_index].revealed_evals += 1;
                runtime[action.node_index].cost_spent += evaluation_cost;
                cost_units += evaluation_cost;
                probes += 1;
                if action.kind == ActionKind::Confirm {
                    confirmed_this_round.insert(action.node_index);
                }
            }
            waves += (batch.len() as f64 / config.workers.max(1) as f64).ceil() as usize;
            remaining -= batch.len();

            let touched: BTreeSet<usize> = batch.iter().map(|action| action.node_index).collect();
            let updates: Vec<(usize, usize)> = touched
                .iter()
                .map(|&node_index| (node_index, runtime[node_index].revealed_evals))
                .collect();
            wave_events.push(WaveEvent {
                round,
                cost_units,
                updates,
            });
            for node_index in touched {
                let record = world[node_index];
                let samples = revealed_samples(record, &runtime[node_index]);
                round_signals.push(classify_evidence_sequential(
                    &samples,
                    config.min_gain,
                    config.noise.as_ref(),
                    max_confirmations + 1,
                ));
            }
        }

        if controller
            .stop_after_plateau()
            .is_some_and(|limit| state.plateau >= limit)
            && !selected_any
        {
            state.stopped = true;
        }

        if !selected_any {
            state.last_round_was_rest = true;
            state.plateau = state.plateau.saturating_sub(2);
            continue;
        }
        state.last_round_was_rest = false;
        update_plateau(
            controller,
            &mut state.plateau,
            &round_signals,
            config.min_gain,
        );
    }

    let best_delta = world
        .iter()
        .enumerate()
        .flat_map(|(index, record)| {
            record.evaluations[..runtime[index].revealed_evals]
                .iter()
                .filter_map(|evaluation| evaluation.resolved_delta())
        })
        .reduce(f64::max);

    WorldRun {
        probes,
        cost_units,
        waves,
        best_delta,
        runtime,
        wave_events,
    }
}

/// List structural new actions and permitted confirmation actions.
fn available_actions(
    world: &[&LedgerRecord],
    round: u32,
    context: &ActionContext<'_>,
) -> Vec<SimAction> {
    let mut actions = Vec::new();
    for (index, record) in world.iter().enumerate() {
        let node = &context.runtime[index];
        if !node.is_observed() {
            let parent_revealed = context.parent_indices[index]
                .map(|parent| context.runtime[parent].is_observed())
                .unwrap_or(true);
            if record.round == round && parent_revealed {
                actions.push(SimAction {
                    node_index: index,
                    kind: ActionKind::New,
                });
            }
        } else if context.allow_confirm
            && node.revealed_evals < record.evaluations.len()
            && node.revealed_evals <= context.max_confirmations_per_candidate
            && !context.confirmed_this_round.contains(&index)
        {
            let scheduled_round = record.evaluations[node.revealed_evals]
                .round
                .unwrap_or(record.round);
            if scheduled_round > round {
                continue;
            }
            let samples = revealed_samples(record, node);
            let evidence = classify_evidence_sequential(
                &samples,
                context.min_gain,
                context.noise,
                context.max_confirmations_per_candidate + 1,
            );
            if matches!(
                evidence,
                EvidenceState::Unknown
                    | EvidenceState::Point { .. }
                    | EvidenceState::Inconclusive { .. }
            ) {
                actions.push(SimAction {
                    node_index: index,
                    kind: ActionKind::Confirm,
                });
            }
        }
    }
    actions
}

/// Choose this round's probe quota from controller state, beta, and plateau.
fn round_quota(
    controller: Controller<'_>,
    beta: f64,
    workers: usize,
    plateau: usize,
    last_round_was_rest: bool,
    available: usize,
) -> usize {
    let workers = workers.max(1);
    if available == 0 {
        return 0;
    }
    match controller {
        Controller::Builtin(PolicyKind::Fixed) => available,
        Controller::Builtin(PolicyKind::CapTwo) => available.min(2),
        Controller::Builtin(PolicyKind::EarlyStop) => {
            if plateau >= 2 {
                0
            } else {
                available
            }
        }
        Controller::Builtin(PolicyKind::AdaptivePoint | PolicyKind::AdaptiveCautious) => {
            if last_round_was_rest || plateau < 2 {
                return available;
            }
            if plateau >= 4 && beta < 0.75 {
                return 0;
            }
            let scaled = (1.0 + beta.clamp(0.0, 1.0) * (workers - 1) as f64).round();
            available.min((scaled as usize).max(1))
        }
        Controller::Parametric(policy) => {
            if policy
                .stop_after_plateau
                .is_some_and(|limit| plateau >= limit)
            {
                return 0;
            }
            if last_round_was_rest || plateau < policy.plateau_narrow_after {
                return available;
            }
            if policy
                .plateau_rest_after
                .is_some_and(|rest_at| plateau >= rest_at)
                && beta < 0.75
            {
                return 0;
            }
            let scaled = (1.0 + beta.clamp(0.0, 1.0) * (workers - 1) as f64).round() as usize;
            let cap = scaled.min(policy.narrow_cap.max(1)).max(1);
            available.min(cap)
        }
    }
}

/// Build one deterministic batch without consulting unrevealed outcomes or
/// post-hoc audit labels such as `submitted`.
fn order_actions(mut actions: Vec<SimAction>, ctx: &OrderContext<'_>) -> Vec<SimAction> {
    if ctx.controller.is_simple_fifo() {
        actions.retain(|action| action.kind == ActionKind::New);
        actions.sort_by(|left, right| {
            (
                ctx.world[left.node_index].ordinal,
                &ctx.world[left.node_index].candidate_id,
            )
                .cmp(&(
                    ctx.world[right.node_index].ordinal,
                    &ctx.world[right.node_index].candidate_id,
                ))
        });
        return actions.into_iter().take(ctx.batch_size).collect();
    }

    let mut confirmations = Vec::new();
    let mut news = Vec::new();
    for action in actions.drain(..) {
        if action.kind == ActionKind::Confirm {
            if ctx.controller.allow_confirm() {
                confirmations.push(action);
            }
        } else {
            news.push(action);
        }
    }
    confirmations.sort_by(|left, right| {
        let left_mean = evidence_mean(
            ctx.world[left.node_index],
            &ctx.runtime[left.node_index],
            ctx.min_gain,
            ctx.noise,
        )
        .unwrap_or(f64::NEG_INFINITY);
        let right_mean = evidence_mean(
            ctx.world[right.node_index],
            &ctx.runtime[right.node_index],
            ctx.min_gain,
            ctx.noise,
        )
        .unwrap_or(f64::NEG_INFINITY);
        right_mean.total_cmp(&left_mean).then_with(|| {
            ctx.world[left.node_index]
                .candidate_id
                .cmp(&ctx.world[right.node_index].candidate_id)
        })
    });

    let confirm_limit = ctx.batch_size.min(ctx.controller.max_confirm_per_batch());
    let mut selected = confirmations
        .into_iter()
        .take(confirm_limit)
        .collect::<Vec<_>>();
    let observed_families: BTreeSet<String> = ctx
        .world
        .iter()
        .enumerate()
        .filter(|(index, _)| ctx.runtime[*index].is_observed())
        .map(|(_, record)| record.resolved_family())
        .collect();
    let anchored_families: BTreeSet<String> = ctx
        .world
        .iter()
        .enumerate()
        .filter(|(index, record)| {
            if !ctx.runtime[*index].is_observed() {
                return false;
            }
            let samples = revealed_samples(record, &ctx.runtime[*index]);
            if ctx.controller.use_confirmed_evidence() {
                classify_evidence_sequential(
                    &samples,
                    ctx.min_gain,
                    ctx.noise,
                    ctx.max_confirmations + 1,
                )
                .is_confirmed_gain()
            } else {
                samples.into_iter().any(|value| value >= ctx.min_gain)
            }
        })
        .map(|(_, record)| record.resolved_family())
        .collect();

    // Families where every revealed attempt is confirmed no-gain (and none is
    // anchored) are cooled down when `dedup_family_cooldown` is enabled.
    let mut family_revealed_states: BTreeMap<String, Vec<EvidenceState>> = BTreeMap::new();
    for (index, record) in ctx.world.iter().enumerate() {
        if !ctx.runtime[index].is_observed() {
            continue;
        }
        let samples = revealed_samples(record, &ctx.runtime[index]);
        family_revealed_states
            .entry(record.resolved_family())
            .or_default()
            .push(classify_evidence_sequential(
                &samples,
                ctx.min_gain,
                ctx.noise,
                ctx.max_confirmations + 1,
            ));
    }
    let failed_families: BTreeSet<String> = if ctx.controller.dedup_family_cooldown() {
        family_revealed_states
            .into_iter()
            .filter(|(family, states)| {
                !anchored_families.contains(family)
                    && !states.is_empty()
                    && states.iter().all(EvidenceState::is_confirmed_no_gain)
            })
            .map(|(family, _)| family)
            .collect()
    } else {
        BTreeSet::new()
    };

    let mut remaining_news = news;
    let mut picked_families = BTreeSet::new();

    // One structural recovery (when enabled), one genuinely new family, and
    // one anchored exploitation slot get representation before filling.
    for role in 0..3 {
        if role == 0 && !ctx.controller.protect_repair_slot() {
            continue;
        }
        let index = remaining_news.iter().position(|action| {
            let record = ctx.world[action.node_index];
            let family = record.resolved_family();
            match role {
                0 => record.origin == Origin::Repair,
                1 => !observed_families.contains(&family) && !picked_families.contains(&family),
                _ => anchored_families.contains(&family) && !picked_families.contains(&family),
            }
        });
        if let Some(position) = index {
            let action = remaining_news.remove(position);
            if selected.len() < ctx.batch_size {
                picked_families.insert(ctx.world[action.node_index].resolved_family());
                selected.push(action);
            } else {
                remaining_news.insert(position, action);
            }
        }
        if selected.len() >= ctx.batch_size {
            break;
        }
    }

    remaining_news.sort_by(|left, right| {
        (
            news_priority(
                ctx.world[left.node_index],
                &observed_families,
                &anchored_families,
                &failed_families,
                ctx.controller.protect_repair_slot(),
            ),
            ctx.world[left.node_index].ordinal,
            &ctx.world[left.node_index].candidate_id,
        )
            .cmp(&(
                news_priority(
                    ctx.world[right.node_index],
                    &observed_families,
                    &anchored_families,
                    &failed_families,
                    ctx.controller.protect_repair_slot(),
                ),
                ctx.world[right.node_index].ordinal,
                &ctx.world[right.node_index].candidate_id,
            ))
    });
    selected.extend(
        remaining_news
            .into_iter()
            .take(ctx.batch_size.saturating_sub(selected.len())),
    );
    selected
}

/// Rank a new action by prefix-safe structural metadata and revealed outcomes.
fn news_priority(
    record: &LedgerRecord,
    observed_families: &BTreeSet<String>,
    anchored_families: &BTreeSet<String>,
    failed_families: &BTreeSet<String>,
    protect_repair_slot: bool,
) -> u8 {
    let family = record.resolved_family();
    if protect_repair_slot && record.origin == Origin::Repair {
        0
    } else if !observed_families.contains(&family) {
        1
    } else if anchored_families.contains(&family) {
        2
    } else if failed_families.contains(&family) {
        5
    } else if record.origin == Origin::Refine {
        3
    } else {
        4
    }
}

/// Return the observed mean used to prioritize confirmation work.
fn evidence_mean(
    record: &LedgerRecord,
    node: &NodeRuntime,
    min_gain: f64,
    noise: Option<&NoiseModel>,
) -> Option<f64> {
    if !node.is_observed() {
        return None;
    }
    let samples = revealed_samples(record, node);
    classify_evidence(&samples, min_gain, noise).mean()
}

/// Collect numeric deltas from already revealed evaluations.
fn revealed_samples(record: &LedgerRecord, node: &NodeRuntime) -> Vec<f64> {
    record.evaluations[..node.revealed_evals]
        .iter()
        .filter_map(|evaluation| evaluation.resolved_delta())
        .collect()
}

/// Update plateau state using only evidence confirmed under this controller.
fn update_plateau(
    controller: Controller<'_>,
    plateau: &mut usize,
    signals: &[EvidenceState],
    min_gain: f64,
) {
    if signals.is_empty() {
        return;
    }
    if matches!(
        controller,
        Controller::Builtin(PolicyKind::Fixed | PolicyKind::CapTwo)
    ) {
        return;
    }
    if controller.use_confirmed_evidence() {
        if signals.iter().any(EvidenceState::is_confirmed_gain) {
            *plateau = 0;
        } else if signals.iter().all(EvidenceState::is_confirmed_no_gain) {
            *plateau += 1;
        }
    } else {
        let numeric: Vec<f64> = signals.iter().filter_map(EvidenceState::mean).collect();
        if numeric.is_empty() {
            return;
        }
        if numeric.iter().any(|value| *value >= min_gain) {
            *plateau = 0;
        } else {
            *plateau += 1;
        }
    }
}

struct MissSummary {
    missed_submitted: Vec<MissedCandidate>,
    missed_high_gain: Vec<MissedCandidate>,
    unobserved_unknown: usize,
}

/// Compute strict candidate-level misses for a completed replay.
fn summarize_misses(world: &[&LedgerRecord], run: &WorldRun, min_gain: f64) -> MissSummary {
    let mut missed_submitted = Vec::new();
    let mut missed_high_gain = BTreeMap::new();
    let mut unobserved_unknown = 0;

    for (index, record) in world.iter().enumerate() {
        let revealed = run.runtime[index].revealed_evals;
        let reference = MissedCandidate {
            candidate_id: record.candidate_id.clone(),
            task_id: record.task_id.clone(),
            world_id: record.world_id.clone(),
            round: record.round,
            name: record.name.clone(),
        };
        if record.submitted && revealed == 0 {
            missed_submitted.push(reference.clone());
        }
        let high_gain_unrevealed = revealed == 0
            && record.evaluations.iter().any(|evaluation| {
                evaluation
                    .resolved_delta()
                    .is_some_and(|delta| delta >= min_gain)
            });
        if high_gain_unrevealed {
            missed_high_gain.insert(record.candidate_id.clone(), reference);
        }
        if revealed == 0 && record.deltas().is_empty() {
            unobserved_unknown += 1;
        }
    }
    missed_submitted.sort();
    MissSummary {
        missed_submitted,
        missed_high_gain: missed_high_gain.into_values().collect(),
        unobserved_unknown,
    }
}

struct WorldEbScale {
    ref_budget: f64,
    prior_mean: f64,
    prior_strength: f64,
    run_best_eb: f64,
    total_rounds: usize,
}

/// Compute Empirical-Bayes shrinkage scale, confirmation-aware reference budget,
/// and fixed round horizon for one frozen world.
fn compute_world_eb_scale(world: &[&LedgerRecord], config: &ReplayConfig) -> Option<WorldEbScale> {
    let max_evals = config.max_confirmations_per_candidate.saturating_add(1);
    let ref_budget: f64 = world
        .iter()
        .flat_map(|record| record.evaluations.iter().take(max_evals))
        .map(|evaluation| {
            evaluation
                .effective_cost(config.cost_config.as_ref())
                .max(0.0)
        })
        .sum();
    if ref_budget <= 0.0 || !ref_budget.is_finite() {
        return None;
    }

    let mut candidate_means = Vec::new();
    let mut candidate_counts = Vec::new();
    let mut raw_best = f64::NEG_INFINITY;
    for record in world {
        let deltas: Vec<f64> = record
            .evaluations
            .iter()
            .take(max_evals)
            .filter_map(|evaluation| evaluation.resolved_delta())
            .filter(|value| value.is_finite())
            .collect();
        if deltas.is_empty() {
            continue;
        }
        for &d in &deltas {
            raw_best = raw_best.max(d);
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        candidate_means.push(mean);
        candidate_counts.push(deltas.len());
    }
    if candidate_means.is_empty() || raw_best <= 0.0 {
        return None;
    }

    let prior_strength = crate::archive::eb_prior_strength(
        &candidate_means,
        &candidate_counts,
        config.noise.as_ref(),
    );
    let mut prior_mean = crate::archive::median(&candidate_means);
    let best_eb_for = |prior: f64| -> f64 {
        candidate_means
            .iter()
            .zip(candidate_counts.iter())
            .map(|(&mean, &count)| {
                let m = count as f64;
                (m * mean + prior_strength * prior) / (m + prior_strength)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let mut run_best_eb = best_eb_for(prior_mean);
    if run_best_eb <= 0.0 {
        // World has positive raw gain despite strongly negative median; shrink toward 0.0 baseline.
        prior_mean = 0.0;
        run_best_eb = best_eb_for(prior_mean);
    }
    if run_best_eb <= 0.0 || !run_best_eb.is_finite() {
        return None;
    }

    let rounds: BTreeSet<u32> = world
        .iter()
        .flat_map(|record| {
            std::iter::once(record.round).chain(
                record
                    .evaluations
                    .iter()
                    .take(max_evals)
                    .filter_map(|evaluation| evaluation.round),
            )
        })
        .collect();
    let total_rounds = rounds.len().max(1);

    Some(WorldEbScale {
        ref_budget,
        prior_mean,
        prior_strength,
        run_best_eb,
        total_rounds,
    })
}

/// Compute Empirical-Bayes shrunk mean for a candidate's revealed prefix.
fn candidate_eb_mean(
    record: &LedgerRecord,
    revealed_evals: usize,
    prior_mean: f64,
    prior_strength: f64,
) -> Option<f64> {
    let deltas: Vec<f64> = record.evaluations[..revealed_evals]
        .iter()
        .filter_map(|evaluation| evaluation.resolved_delta())
        .filter(|value| value.is_finite())
        .collect();
    if deltas.is_empty() {
        return None;
    }
    let m = deltas.len() as f64;
    let mean = deltas.iter().sum::<f64>() / m;
    Some((m * mean + prior_strength * prior_mean) / (m + prior_strength))
}

/// Score one frozen world from its anytime EB-shrunk quality-cost trajectory
/// normalized against the confirmation-aware reference budget and fixed round horizon.
fn score_world(
    world: &[&LedgerRecord],
    runs: &[(f64, WorldRun)],
    config: &ReplayConfig,
) -> Option<f64> {
    if runs.is_empty() {
        return None;
    }
    let scale = compute_world_eb_scale(world, config)?;

    let mut run_aucs = Vec::with_capacity(runs.len());
    for (_, run) in runs {
        let mut current_eb: Vec<Option<f64>> = vec![None; world.len()];
        let mut points: Vec<(f64, f64)> = Vec::with_capacity(run.wave_events.len());
        for event in &run.wave_events {
            for &(node_index, new_count) in &event.updates {
                current_eb[node_index] = candidate_eb_mean(
                    world[node_index],
                    new_count,
                    scale.prior_mean,
                    scale.prior_strength,
                );
            }
            let best_eb = current_eb.iter().flatten().copied().reduce(f64::max);
            let attainment = match best_eb {
                Some(eb) if eb.is_finite() => {
                    eb.max(0.0).min(scale.run_best_eb) / scale.run_best_eb
                }
                _ => 0.0,
            };
            points.push((event.cost_units, attainment));
        }
        run_aucs.push(normalized_hypervolume(&points, scale.ref_budget));
    }
    let auc = run_aucs.iter().sum::<f64>() / run_aucs.len() as f64;

    let penalties: Vec<f64> = runs
        .iter()
        .filter(|(_, run)| run.probes > 0)
        .map(|(_, run)| run.waves as f64 / scale.total_rounds.max(1) as f64)
        .collect();
    let penalty = if penalties.is_empty() {
        1.0
    } else {
        penalties.iter().sum::<f64>() / penalties.len() as f64
    };
    Some(auc - config.parallelism_penalty.max(0.0) * penalty)
}

/// Compute Dawid's prequential round-stratified gain-per-cost statistic (`Z_preq`)
/// comparing a built-in policy against `PolicyKind::Fixed` across ordered worlds.
pub(crate) fn prequential_gain_per_cost_z_builtin(
    worlds: &[Vec<&LedgerRecord>],
    policy: PolicyKind,
    config: &ReplayConfig,
) -> Option<f64> {
    prequential_gain_per_cost_z(worlds, Controller::Builtin(policy), config)
}

/// Compute Dawid's prequential round-stratified gain-per-cost statistic (`Z_preq`)
/// comparing a parametric policy against `PolicyKind::Fixed` across ordered worlds.
pub(crate) fn prequential_gain_per_cost_z_parametric(
    worlds: &[Vec<&LedgerRecord>],
    policy: &ParametricPolicy,
    config: &ReplayConfig,
) -> Option<f64> {
    prequential_gain_per_cost_z(worlds, Controller::Parametric(policy), config)
}

fn prequential_gain_per_cost_z(
    worlds: &[Vec<&LedgerRecord>],
    controller: Controller<'_>,
    config: &ReplayConfig,
) -> Option<f64> {
    let max_evals = config.max_confirmations_per_candidate.saturating_add(1);
    let mut diffs = Vec::new();

    for world in worlds {
        let Some(scale) = compute_world_eb_scale(world, config) else {
            continue;
        };
        let pol_run = run_world(controller, world, config.default_beta, config);
        let fix_run = run_world(
            Controller::Builtin(PolicyKind::Fixed),
            world,
            config.default_beta,
            config,
        );

        let rounds: BTreeSet<u32> = world
            .iter()
            .flat_map(|record| {
                std::iter::once(record.round).chain(
                    record
                        .evaluations
                        .iter()
                        .take(max_evals)
                        .filter_map(|evaluation| evaluation.round),
                )
            })
            .collect();

        let mut pol_idx = 0usize;
        let mut fix_idx = 0usize;
        let mut pol_cost = 0.0_f64;
        let mut fix_cost = 0.0_f64;
        let mut pol_ebs: Vec<Option<f64>> = vec![None; world.len()];
        let mut fix_ebs: Vec<Option<f64>> = vec![None; world.len()];

        for round in rounds {
            while pol_idx < pol_run.wave_events.len() && pol_run.wave_events[pol_idx].round <= round
            {
                let event = &pol_run.wave_events[pol_idx];
                pol_cost = event.cost_units;
                for &(node_index, count) in &event.updates {
                    pol_ebs[node_index] = candidate_eb_mean(
                        world[node_index],
                        count,
                        scale.prior_mean,
                        scale.prior_strength,
                    );
                }
                pol_idx += 1;
            }
            while fix_idx < fix_run.wave_events.len() && fix_run.wave_events[fix_idx].round <= round
            {
                let event = &fix_run.wave_events[fix_idx];
                fix_cost = event.cost_units;
                for &(node_index, count) in &event.updates {
                    fix_ebs[node_index] = candidate_eb_mean(
                        world[node_index],
                        count,
                        scale.prior_mean,
                        scale.prior_strength,
                    );
                }
                fix_idx += 1;
            }

            let c_pol = pol_cost / scale.ref_budget;
            let c_fix = fix_cost / scale.ref_budget;
            if c_pol <= 0.0 && c_fix <= 0.0 {
                continue;
            }
            let att_pol = match pol_ebs.iter().flatten().copied().reduce(f64::max) {
                Some(eb) if eb.is_finite() => {
                    eb.max(0.0).min(scale.run_best_eb) / scale.run_best_eb
                }
                _ => 0.0,
            };
            let att_fix = match fix_ebs.iter().flatten().copied().reduce(f64::max) {
                Some(eb) if eb.is_finite() => {
                    eb.max(0.0).min(scale.run_best_eb) / scale.run_best_eb
                }
                _ => 0.0,
            };
            let eff_pol = if c_pol > 0.0 { att_pol / c_pol } else { 0.0 };
            let eff_fix = if c_fix > 0.0 { att_fix / c_fix } else { 0.0 };
            diffs.push(eff_pol - eff_fix);
        }
    }

    if diffs.is_empty() {
        return None;
    }
    let sum: f64 = diffs.iter().sum();
    let sum_sq: f64 = diffs.iter().map(|d| d * d).sum();
    if sum_sq <= 1e-18 {
        Some(0.0)
    } else {
        Some(sum / sum_sq.sqrt())
    }
}

/// Compute a normalized quality-cost hypervolume over non-dominated points.
pub fn normalized_hypervolume(points: &[(f64, f64)], ref_budget: f64) -> f64 {
    if points.is_empty() || ref_budget <= 0.0 || !ref_budget.is_finite() {
        return 0.0;
    }
    let mut by_cost: BTreeMap<u64, f64> = BTreeMap::new();
    for (cost, attainment) in points {
        if !cost.is_finite() || !attainment.is_finite() {
            continue;
        }
        let key = (cost.max(0.0) * 1_000_000.0).round() as u64;
        let attainment = attainment.clamp(0.0, 1.0);
        by_cost
            .entry(key)
            .and_modify(|existing| *existing = existing.max(attainment))
            .or_insert(attainment);
    }

    let mut frontier = Vec::new();
    let mut best_attainment = -1.0;
    for (cost_key, attainment) in by_cost {
        if attainment > best_attainment {
            frontier.push((cost_key as f64 / 1_000_000.0, attainment));
            best_attainment = attainment;
        }
    }

    let mut area = 0.0;
    let mut previous = 0.0;
    for (cost, attainment) in frontier {
        area += (attainment - previous) * (ref_budget - cost).max(0.0);
        previous = attainment;
    }
    area / ref_budget
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, EvaluationRecord};

    fn node(
        id: &str,
        round: u32,
        ordinal: u32,
        delta: Option<f64>,
        submitted: bool,
        family: &str,
    ) -> LedgerRecord {
        let mut record = current_test_record(id, id);
        record.round = round;
        record.ordinal = ordinal;
        record.submitted = submitted;
        record.route_family_id = Some(family.to_string());
        record.evaluations = vec![EvaluationRecord {
            id: format!("{id}:eval-0"),
            round: Some(round),
            delta,
            ..EvaluationRecord::default()
        }];
        record
    }

    #[test]
    fn cap_two_misses_a_submitted_third_candidate() {
        let records = vec![
            node("a", 1, 0, Some(1.0), false, "f1"),
            node("b", 1, 1, Some(2.0), false, "f2"),
            node("c", 1, 2, Some(10.0), true, "f3"),
        ];
        let report = replay_all(&records, &ReplayConfig::default());
        let cap_two = report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::CapTwo)
            .unwrap();
        assert_eq!(cap_two.missed_submitted.len(), 1);
        assert_eq!(cap_two.missed_submitted[0].name, "c");
        assert_eq!(cap_two.missed_high_gain.len(), 1);
        assert_eq!(cap_two.missed_high_gain[0].name, "c");
    }

    #[test]
    fn missing_values_do_not_trigger_early_stop() {
        let records = vec![
            node("a", 1, 0, None, false, "f1"),
            node("b", 2, 0, None, false, "f2"),
            node("c", 3, 0, None, false, "f3"),
            node("d", 4, 0, Some(10.0), true, "f4"),
        ];
        let report = replay_all(&records, &ReplayConfig::default());
        let early = report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::EarlyStop)
            .unwrap();
        assert!(early.missed_submitted.is_empty());
        assert_eq!(early.probes, 4);
    }

    #[test]
    fn hypervolume_rewards_cheaper_attainment() {
        let cheap = normalized_hypervolume(&[(1.0, 1.0)], 10.0);
        let expensive = normalized_hypervolume(&[(9.0, 1.0)], 10.0);
        assert!(cheap > expensive);
        assert!((cheap - 0.9).abs() < 1e-9);
    }

    #[test]
    fn parent_must_be_revealed_before_child() {
        let mut parent = node("parent", 1, 0, Some(10.0), true, "f1");
        parent.submitted = true;
        let mut child = node("child", 2, 0, Some(20.0), true, "f1");
        child.parent_id = Some("parent".to_string());
        let records = vec![parent, child];
        let report = replay_all(&records, &ReplayConfig::default());
        let fixed = report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::Fixed)
            .unwrap();
        assert!(fixed.missed_submitted.is_empty());
    }

    #[test]
    fn cautious_policy_uses_later_rounds_to_confirm_inconclusive_results() {
        let mut noisy = node("noisy", 1, 0, None, false, "f1");
        noisy.evaluations = [4.0, 2.0, 3.0]
            .into_iter()
            .enumerate()
            .map(|(index, delta)| EvaluationRecord {
                id: format!("noisy:eval-{index}"),
                round: Some(index as u32 + 1),
                delta: Some(delta),
                ..EvaluationRecord::default()
            })
            .collect();
        let other = node("other", 2, 0, Some(0.0), false, "f2");
        let config = ReplayConfig {
            noise: Some(crate::stats::calibrate_noise(&[-5.0, 0.0, 5.0, 0.0]).unwrap()),
            ..ReplayConfig::default()
        };
        let report = replay_all(&[noisy.clone(), other.clone()], &config);
        let fixed = report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::Fixed)
            .unwrap();
        let cautious = report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::AdaptiveCautious)
            .unwrap();
        assert_eq!(fixed.probes, 2);
        assert!(cautious.probes > fixed.probes);

        let limited_report = replay_all(
            &[noisy, other],
            &ReplayConfig {
                max_confirmations_per_candidate: 0,
                ..config
            },
        );
        let limited = limited_report
            .policies
            .iter()
            .find(|policy| policy.policy == PolicyKind::AdaptiveCautious)
            .unwrap();
        assert_eq!(limited.probes, fixed.probes);
    }

    #[test]
    fn controllers_never_depend_on_submitted_flag() {
        let base = vec![
            node("a", 1, 0, None, false, "f1"),
            node("b", 2, 0, Some(0.1), false, "f2"),
            node("c", 2, 1, Some(0.2), false, "f1"),
            node("d", 3, 0, Some(0.0), false, "f2"),
            node("e", 3, 1, Some(0.0), false, "f1"),
            node("f", 4, 0, Some(5.0), false, "f1"),
            node("g", 4, 1, Some(0.1), false, "f2"),
        ];
        let mut flipped = base.clone();
        flipped[0].submitted = true;

        let config = ReplayConfig {
            noise: Some(crate::stats::calibrate_noise(&[0.0, 0.1, -0.1, 0.0]).unwrap()),
            ..ReplayConfig::default()
        };
        let rep_a = replay_all(&base, &config);
        let rep_b = replay_all(&flipped, &config);
        for (left, right) in rep_a.policies.iter().zip(rep_b.policies.iter()) {
            assert_eq!(left.probes, right.probes, "policy {}", left.policy.name());
            assert_eq!(
                left.cost_units,
                right.cost_units,
                "policy {}",
                left.policy.name()
            );
            assert_eq!(left.score, right.score, "policy {}", left.policy.name());
        }

        let policy = ParametricPolicy {
            name: "param-check".to_string(),
            plateau_narrow_after: 2,
            plateau_rest_after: Some(4),
            narrow_cap: 2,
            max_confirmations: 1,
            max_confirm_per_batch: 1,
            use_confirmed_evidence: true,
            stop_after_plateau: None,
            protect_repair_slot: true,
            dedup_family_cooldown: true,
        };
        let p_a = replay_parametric(&base, std::slice::from_ref(&policy), &config);
        let p_b = replay_parametric(&flipped, &[policy], &config);
        assert_eq!(p_a[0].probes, p_b[0].probes);
        assert_eq!(p_a[0].cost_units, p_b[0].cost_units);
        assert_eq!(p_a[0].score, p_b[0].score);
    }

    #[test]
    fn parametric_policy_respects_family_cooldown_and_confirmation_cap() {
        let mut noisy = node("noisy", 1, 0, None, false, "f-noisy");
        noisy.evaluations = [3.2, 2.9, 3.1, 3.0]
            .into_iter()
            .enumerate()
            .map(|(index, delta)| EvaluationRecord {
                id: format!("noisy:eval-{index}"),
                round: Some(index as u32 + 1),
                delta: Some(delta),
                ..EvaluationRecord::default()
            })
            .collect();
        let bad_1 = node("bad-1", 1, 1, Some(-1.0), false, "f-bad");
        let bad_2 = node("bad-2", 2, 0, Some(-1.0), false, "f-bad");
        let other = node("other", 2, 1, Some(4.0), false, "f-other");
        let config = ReplayConfig {
            noise: Some(crate::stats::calibrate_noise(&[-1.0, 0.0, 1.0, 0.0]).unwrap()),
            workers: 1,
            default_beta: 0.0,
            betas: vec![0.0],
            ..ReplayConfig::default()
        };
        let cooled = ParametricPolicy {
            name: "cooled-cap1".to_string(),
            plateau_narrow_after: 1,
            plateau_rest_after: None,
            narrow_cap: 1,
            max_confirmations: 1,
            max_confirm_per_batch: 1,
            use_confirmed_evidence: true,
            stop_after_plateau: None,
            protect_repair_slot: true,
            dedup_family_cooldown: true,
        };
        let reports = replay_parametric(&[noisy, bad_1, bad_2, other], &[cooled], &config);
        // Round 1 opens noisy (1 eval), then round 2 confirms noisy (capped at 1)
        // or picks other before cooling f-bad. Total noisy reveals <= 2.
        assert!(reports[0].probes <= 5);
        assert_eq!(reports[0].per_world[0].missed_high_gain.len(), 0);
    }

    #[test]
    fn fixed_and_adaptive_cautious_do_not_clamp_auc_to_zero() {
        let mut champ = node("champ", 1, 0, None, true, "f1");
        champ.evaluations = [5.2, 5.0, 5.1]
            .into_iter()
            .enumerate()
            .map(|(idx, delta)| EvaluationRecord {
                id: format!("champ:e{idx}"),
                round: Some(idx as u32 + 1),
                delta: Some(delta),
                cost_units: 1.0,
                ..EvaluationRecord::default()
            })
            .collect();
        let records = vec![
            champ,
            node("other-1", 1, 1, Some(0.5), false, "f2"),
            node("other-2", 2, 0, Some(0.2), false, "f3"),
            node("other-3", 3, 0, Some(0.1), false, "f4"),
        ];
        let config = ReplayConfig {
            noise: Some(crate::stats::calibrate_noise(&[-1.5, 0.0, 1.5, 0.0]).unwrap()),
            max_confirmations_per_candidate: 2,
            parallelism_penalty: 0.0,
            ..ReplayConfig::default()
        };
        let report = replay_all(&records, &config);
        let fixed = report
            .policies
            .iter()
            .find(|p| p.policy == PolicyKind::Fixed)
            .unwrap();
        let cautious = report
            .policies
            .iter()
            .find(|p| p.policy == PolicyKind::AdaptiveCautious)
            .unwrap();
        assert!(
            fixed.score.unwrap() > 0.1,
            "Fixed AUC must not clamp to 0.0000; got {:?}",
            fixed.score
        );
        assert!(
            cautious.score.unwrap() > 0.1,
            "AdaptiveCautious AUC must not clamp to 0.0000; got {:?}",
            cautious.score
        );
        assert!(
            cautious.probes > fixed.probes,
            "AdaptiveCautious should confirm the inconclusive leader"
        );
    }

    #[test]
    fn wave_penalty_denominator_cannot_be_gamed_by_extra_probes() {
        let records = vec![
            node("r1-best", 1, 0, Some(6.0), true, "f1"),
            node("r1-pad1", 1, 1, Some(0.0), false, "f2"),
            node("r1-pad2", 1, 2, Some(0.0), false, "f3"),
            node("r1-pad3", 1, 3, Some(0.0), false, "f4"),
            node("r2-a", 2, 0, Some(0.0), false, "f5"),
            node("r2-b", 2, 1, Some(0.0), false, "f6"),
            node("r2-c", 2, 2, Some(0.0), false, "f7"),
            node("r2-d", 2, 3, Some(0.0), false, "f8"),
        ];
        let config = ReplayConfig {
            workers: 8,
            parallelism_penalty: 0.5,
            betas: vec![0.5],
            default_beta: 0.5,
            ..ReplayConfig::default()
        };
        let report = replay_all(&records, &config);
        let fixed = report
            .policies
            .iter()
            .find(|p| p.policy == PolicyKind::Fixed)
            .unwrap();
        let cap_two = report
            .policies
            .iter()
            .find(|p| p.policy == PolicyKind::CapTwo)
            .unwrap();
        // Both take 2 waves over 2 total rounds -> identical wave penalty (2/2 = 1.0),
        // while CapTwo finds the same optimum at half the cost, so Fixed cannot game
        // the wave penalty by running 4 extra zero-gain probes.
        assert_eq!(fixed.per_world[0].waves, cap_two.per_world[0].waves);
        assert!(fixed.probes > cap_two.probes);
        assert!(
            cap_two.score.unwrap() > fixed.score.unwrap(),
            "extra probes must not beat cheaper policy via wave/probe inflation: cap_two={:?} fixed={:?}",
            cap_two.score,
            fixed.score
        );
    }
}
