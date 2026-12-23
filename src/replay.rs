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
struct WorldRun {
    probes: usize,
    cost_units: f64,
    waves: usize,
    best_delta: Option<f64>,
    runtime: Vec<NodeRuntime>,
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
    let mut grouped: BTreeMap<(String, String), Vec<&LedgerRecord>> = BTreeMap::new();
    for record in records {
        grouped
            .entry((record.task_id.clone(), record.world_id.clone()))
            .or_default()
            .push(record);
    }

    let worlds: Vec<Vec<&LedgerRecord>> = grouped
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
        .collect();

    let policies = PolicyKind::ALL
        .into_iter()
        .map(|policy| evaluate_policy(policy, &worlds, config))
        .collect();

    let mut warnings = Vec::new();
    if config.noise.is_none() {
        warnings.push(
            "no noise model supplied: single measurements remain points and cannot confirm gain or no-gain"
                .to_string(),
        );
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

/// Evaluate one policy over all worlds and β points.
fn evaluate_policy(
    policy: PolicyKind,
    worlds: &[Vec<&LedgerRecord>],
    config: &ReplayConfig,
) -> PolicyReport {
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
            let run = run_world(policy, world, *beta, config);
            if (*beta - config.default_beta).abs() < f64::EPSILON {
                default_run = Some(run.clone());
            }
            beta_runs.push((*beta, run));
        }
        let default_run = default_run
            .unwrap_or_else(|| run_world(policy, world, config.default_beta, config).clone());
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

    PolicyReport {
        policy,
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

/// Run one policy/world/β episode while exposing only the revealed prefix.
fn run_world(
    policy: PolicyKind,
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
                allow_confirm: policy == PolicyKind::AdaptiveCautious,
                max_confirmations_per_candidate: config.max_confirmations_per_candidate,
            },
        );
        let initial_available = available.len();
        if initial_available == 0 {
            continue;
        }
        let mut remaining = round_quota(
            policy,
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
                    allow_confirm: policy == PolicyKind::AdaptiveCautious,
                    max_confirmations_per_candidate: config.max_confirmations_per_candidate,
                },
            );
            if available.is_empty() {
                break;
            }
            let batch_size = config.workers.max(1).min(remaining).min(available.len());
            let batch = order_actions(
                policy,
                world,
                &runtime,
                available,
                batch_size,
                config.min_gain,
                config.noise.as_ref(),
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
            for node_index in touched {
                let record = world[node_index];
                let samples = revealed_samples(record, &runtime[node_index]);
                round_signals.push(classify_evidence_sequential(
                    &samples,
                    config.min_gain,
                    config.noise.as_ref(),
                    config.max_confirmations_per_candidate + 1,
                ));
            }
        }

        if policy == PolicyKind::EarlyStop && state.plateau >= 2 && !selected_any {
            state.stopped = true;
        }

        if !selected_any {
            state.last_round_was_rest = true;
            state.plateau = state.plateau.saturating_sub(2);
            continue;
        }
        state.last_round_was_rest = false;
        update_plateau(policy, &mut state.plateau, &round_signals, config.min_gain);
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

/// Choose this round's probe quota from policy, beta, and confirmed plateau.
fn round_quota(
    policy: PolicyKind,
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
    match policy {
        PolicyKind::Fixed => available,
        PolicyKind::CapTwo => available.min(2),
        PolicyKind::EarlyStop => {
            if plateau >= 2 {
                0
            } else {
                available
            }
        }
        PolicyKind::AdaptivePoint | PolicyKind::AdaptiveCautious => {
            if last_round_was_rest {
                return available;
            }
            if plateau < 2 {
                return available;
            }
            if plateau >= 4 && beta < 0.75 {
                return 0;
            }
            let scaled = (1.0 + beta.clamp(0.0, 1.0) * (workers - 1) as f64).round();
            available.min((scaled as usize).max(1))
        }
    }
}

/// Build one deterministic batch without consulting unrevealed outcomes.
fn order_actions(
    policy: PolicyKind,
    world: &[&LedgerRecord],
    runtime: &[NodeRuntime],
    mut actions: Vec<SimAction>,
    batch_size: usize,
    min_gain: f64,
    noise: Option<&NoiseModel>,
) -> Vec<SimAction> {
    if matches!(policy, PolicyKind::Fixed | PolicyKind::CapTwo) {
        actions.retain(|action| action.kind == ActionKind::New);
        actions.sort_by(|left, right| {
            (
                world[left.node_index].ordinal,
                &world[left.node_index].candidate_id,
            )
                .cmp(&(
                    world[right.node_index].ordinal,
                    &world[right.node_index].candidate_id,
                ))
        });
        return actions.into_iter().take(batch_size).collect();
    }

    let mut confirmations = Vec::new();
    let mut news = Vec::new();
    for action in actions.drain(..) {
        if action.kind == ActionKind::Confirm {
            if policy == PolicyKind::AdaptiveCautious {
                confirmations.push(action);
            }
        } else {
            news.push(action);
        }
    }
    confirmations.sort_by(|left, right| {
        let left_mean = evidence_mean(
            world[left.node_index],
            &runtime[left.node_index],
            min_gain,
            noise,
        )
        .unwrap_or(f64::NEG_INFINITY);
        let right_mean = evidence_mean(
            world[right.node_index],
            &runtime[right.node_index],
            min_gain,
            noise,
        )
        .unwrap_or(f64::NEG_INFINITY);
        right_mean.total_cmp(&left_mean).then_with(|| {
            world[left.node_index]
                .candidate_id
                .cmp(&world[right.node_index].candidate_id)
        })
    });

    let mut selected = confirmations
        .into_iter()
        .take(batch_size.min(2))
        .collect::<Vec<_>>();
    let observed_families: BTreeSet<String> = world
        .iter()
        .enumerate()
        .filter(|(index, _)| runtime[*index].is_observed())
        .map(|(_, record)| record.resolved_family())
        .collect();
    let anchored_families: BTreeSet<String> = world
        .iter()
        .enumerate()
        .filter(|(index, record)| {
            runtime[*index].is_observed()
                && (record.submitted
                    || revealed_samples(record, &runtime[*index])
                        .into_iter()
                        .any(|value| value >= min_gain))
        })
        .map(|(_, record)| record.resolved_family())
        .collect();

    let mut remaining_news = news;
    let mut picked_families = BTreeSet::new();

    // One structural recovery, one genuinely new family, and one anchored
    // exploitation slot get representation before deterministic filling.
    for role in 0..3 {
        let index = remaining_news.iter().position(|action| {
            let record = world[action.node_index];
            let family = record.resolved_family();
            match role {
                0 => record.origin == Origin::Repair,
                1 => !observed_families.contains(&family) && !picked_families.contains(&family),
                _ => anchored_families.contains(&family) && !picked_families.contains(&family),
            }
        });
        if let Some(position) = index {
            let action = remaining_news.remove(position);
            if selected.len() < batch_size {
                picked_families.insert(world[action.node_index].resolved_family());
                selected.push(action);
            } else {
                remaining_news.insert(position, action);
            }
        }
        if selected.len() >= batch_size {
            break;
        }
    }

    remaining_news.sort_by(|left, right| {
        (
            news_priority(
                world[left.node_index],
                &observed_families,
                &anchored_families,
            ),
            world[left.node_index].ordinal,
            &world[left.node_index].candidate_id,
        )
            .cmp(&(
                news_priority(
                    world[right.node_index],
                    &observed_families,
                    &anchored_families,
                ),
                world[right.node_index].ordinal,
                &world[right.node_index].candidate_id,
            ))
    });
    selected.extend(
        remaining_news
            .into_iter()
            .take(batch_size.saturating_sub(selected.len())),
    );
    selected
}

/// Rank a new action by structural metadata only.
fn news_priority(
    record: &LedgerRecord,
    observed_families: &BTreeSet<String>,
    anchored_families: &BTreeSet<String>,
) -> u8 {
    let family = record.resolved_family();
    if record.origin == Origin::Repair {
        0
    } else if !observed_families.contains(&family) {
        1
    } else if anchored_families.contains(&family) {
        2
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

/// Update plateau state using only evidence confirmed under this policy.
fn update_plateau(
    policy: PolicyKind,
    plateau: &mut usize,
    signals: &[EvidenceState],
    min_gain: f64,
) {
    if signals.is_empty() {
        return;
    }
    match policy {
        PolicyKind::AdaptiveCautious => {
            if signals.iter().any(EvidenceState::is_confirmed_gain) {
                *plateau = 0;
            } else if signals.iter().all(EvidenceState::is_confirmed_no_gain) {
                *plateau += 1;
            }
        }
        PolicyKind::AdaptivePoint | PolicyKind::EarlyStop => {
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
        PolicyKind::Fixed | PolicyKind::CapTwo => {}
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

/// Score one frozen world from its cross-beta quality-cost frontier.
fn score_world(
    world: &[&LedgerRecord],
    runs: &[(f64, WorldRun)],
    config: &ReplayConfig,
) -> Option<f64> {
    let run_best = world
        .iter()
        .flat_map(|record| record.deltas())
        .reduce(f64::max)?;
    if run_best <= 0.0 {
        return None;
    }
    let ref_budget: f64 = world
        .iter()
        .filter_map(|record| record.evaluations.first())
        .map(|evaluation| {
            evaluation
                .effective_cost(config.cost_config.as_ref())
                .max(0.0)
        })
        .sum();
    if ref_budget <= 0.0 {
        return None;
    }

    let points: Vec<(f64, f64)> = runs
        .iter()
        .map(|(_, run)| {
            let attainment = run.best_delta.unwrap_or(0.0).max(0.0).min(run_best) / run_best;
            (run.cost_units, attainment)
        })
        .collect();
    let auc = normalized_hypervolume(&points, ref_budget);
    let penalties: Vec<f64> = runs
        .iter()
        .filter(|(_, run)| run.probes > 0)
        .map(|(_, run)| run.waves as f64 / run.probes as f64)
        .collect();
    let penalty = if penalties.is_empty() {
        1.0
    } else {
        penalties.iter().sum::<f64>() / penalties.len() as f64
    };
    Some(auc - config.parallelism_penalty.max(0.0) * penalty)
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
                metric_name: "gain_pct".to_string(),
                seed: None,
                round: Some(index as u32 + 1),
                day_index: None,
                value: None,
                baseline_value: None,
                delta: Some(delta),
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
}
