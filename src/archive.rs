use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::model::{FailureConstraintKind, LedgerRecord, Origin};
use crate::stats::NoiseModel;

/// Canonical arm key representing the virtual AB-MCTS `GEN` (fresh exploration) arm.
pub const GEN_ARM_KEY: &str = "__GEN__";

/// Explicit scope disclaimer required for 1-step myopic SNDR diagnostics.
pub const SNDR_SCOPE_LABEL: &str =
    "1-step myopic off-policy allocation diagnostic (not multi-generation rollout)";

/// Maximum number of non-dominated Pareto stepping-stones retained per archive.
pub const MAX_PARETO_STONES: usize = 6;

/// Uniform exploration probability floor across `{elites..., GEN}` arms.
pub const SELECTION_EPSILON: f64 = 0.10;

/// Minimum descriptor distance required to spawn an additional Voronoi niche centroid.
const MIN_NICHE_RADIUS: f64 = 0.15;

/// Zero-embedding 4D behavioral descriptor used for deterministic Voronoi niche partitioning.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BehavioralDescriptor {
    pub locus_key: String,
    pub b1_locus: f64,
    pub b2_regime_skew: f64,
    pub b3_resource_rank: f64,
    pub b4_occam_simplicity: f64,
}

impl BehavioralDescriptor {
    /// Return the 4D behavioral coordinate vector `[b1_locus, b2_regime_skew, b3_resource_rank, b4_occam_simplicity]`.
    pub fn as_array(&self) -> [f64; 4] {
        [
            self.b1_locus,
            self.b2_regime_skew,
            self.b3_resource_rank,
            self.b4_occam_simplicity,
        ]
    }
}

/// Single Empirical-Bayes-shrunk champion retained for one behavioral niche.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NicheElite {
    pub niche_id: String,
    pub locus_key: String,
    pub candidate_id: String,
    pub name: String,
    pub round: u32,
    pub samples: usize,
    pub raw_mean: f64,
    pub mu_eb: f64,
    pub best_regime_delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_regime_name: Option<String>,
    pub diff_lines: u32,
    pub resource_cost: f64,
    pub descriptor: BehavioralDescriptor,
    pub members_count: usize,
    pub total_children: usize,
    pub consec_non_improving_children: usize,
}

/// Non-dominated stepping-stone over `(mu_eb, best_regime_delta, -diff_lines, -resource_cost)`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParetoSteppingStone {
    pub candidate_id: String,
    pub name: String,
    pub niche_id: String,
    pub round: u32,
    pub mu_eb: f64,
    pub best_regime_delta: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub best_regime_name: Option<String>,
    pub diff_lines: u32,
    pub resource_cost: f64,
    pub descriptor: BehavioralDescriptor,
}

/// Anchored repairable candidate tracked in the separate repair pool.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RepairCandidate {
    pub candidate_id: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub anchor_id: String,
    pub anchor_mu_eb: f64,
    pub round: u32,
    pub fail_class: String,
}

/// Bounded MAP-Elites + Pareto stepping-stone archive for a single task (or task/world).
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct NicheArchive {
    pub task_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_id: Option<String>,
    pub k_target: usize,
    pub total_numeric_candidates: usize,
    pub prior_mean: f64,
    pub prior_strength: f64,
    pub elites: Vec<NicheElite>,
    pub pareto_stones: Vec<ParetoSteppingStone>,
    pub repair_pool: Vec<RepairCandidate>,
    pub candidate_niches: BTreeMap<String, String>,
}

/// One worker's parent/role assignment produced by `allocate_parents`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParentSlot {
    pub slot: usize,
    pub role: Origin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub niche_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inspiration_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repair_target_id: Option<String>,
    pub selection_propensity: f64,
}

/// Complete parent-allocation decision for a parallel exploration round.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ParentSelectionReport {
    pub task_id: String,
    pub round: u32,
    pub seed: u64,
    pub workers: usize,
    pub k_target: usize,
    pub occupied_niches: usize,
    pub gen_successes: usize,
    pub gen_failures: usize,
    pub gen_utility: f64,
    pub propensity_floor: f64,
    pub arm_probabilities: BTreeMap<String, f64>,
    pub slots: Vec<ParentSlot>,
}

/// Result of 1-step myopic Self-Normalized Doubly Robust (SNDR) off-policy evaluation.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SndrDiagnostic {
    pub scope_label: String,
    pub logged_samples: usize,
    pub n_eff: f64,
    pub n_eff_threshold: f64,
    pub promotable: bool,
    pub sndr_estimate: f64,
    pub snips_estimate: f64,
    pub dm_estimate: f64,
    pub logged_mean: f64,
    pub sum_weights: f64,
}

#[derive(Clone, Copy, Debug)]
enum ResourceMetric {
    PeakMemoryMb,
    WallSeconds,
    GpuSeconds,
    CostUnits,
}

struct CandidateFeatures<'a> {
    record: &'a LedgerRecord,
    samples: usize,
    raw_mean: f64,
    mu_eb: f64,
    best_regime_delta: f64,
    best_regime_name: Option<String>,
    diff_lines: u32,
    resource_cost: f64,
    locus_key: String,
    descriptor: BehavioralDescriptor,
}

impl NicheArchive {
    /// Build a zero-embedding Voronoi niche archive with Empirical-Bayes shrinkage,
    /// non-dominated Pareto stepping-stones, and a separate repair pool.
    pub fn build(
        records: &[LedgerRecord],
        task_id: &str,
        world_id: Option<&str>,
        k_override: Option<usize>,
        noise: Option<&NoiseModel>,
    ) -> NicheArchive {
        let task_records: Vec<&LedgerRecord> = records
            .iter()
            .filter(|record| {
                record.task_id == task_id && world_id.is_none_or(|world| record.world_id == world)
            })
            .collect();

        let numeric_records: Vec<(&LedgerRecord, Vec<f64>)> = task_records
            .iter()
            .copied()
            .filter(|record| !is_hard_broken(record))
            .filter_map(|record| {
                let deltas = record.deltas();
                (!deltas.is_empty()).then_some((record, deltas))
            })
            .collect();

        let n = numeric_records.len();
        let k_target = k_override.unwrap_or_else(|| (n / 6).clamp(6, 12)).max(1);
        if n == 0 {
            return NicheArchive {
                task_id: task_id.to_string(),
                world_id: world_id.map(ToOwned::to_owned),
                k_target,
                total_numeric_candidates: 0,
                prior_mean: 0.0,
                prior_strength: 1.0,
                elites: Vec::new(),
                pareto_stones: Vec::new(),
                repair_pool: Vec::new(),
                candidate_niches: BTreeMap::new(),
            };
        }

        let raw_means: Vec<f64> = numeric_records
            .iter()
            .map(|(_, deltas)| deltas.iter().sum::<f64>() / deltas.len() as f64)
            .collect();
        let sample_counts: Vec<usize> = numeric_records
            .iter()
            .map(|(_, deltas)| deltas.len())
            .collect();

        let prior_mean = median(&raw_means);
        let prior_strength = eb_prior_strength(&raw_means, &sample_counts, noise);

        // Build deterministic task-wide vocabularies for loci, regimes, and resource scale.
        let mut locus_keys = Vec::with_capacity(n);
        let mut distinct_loci = BTreeSet::new();
        let mut all_regimes = BTreeSet::new();
        for (record, _) in &numeric_records {
            let locus = primary_locus_key(record);
            distinct_loci.insert(locus.clone());
            locus_keys.push(locus);
            for eval in &record.evaluations {
                for key in eval.regime_deltas.keys() {
                    all_regimes.insert(key.clone());
                }
            }
        }
        let locus_rank_map: BTreeMap<String, f64> = {
            let count = distinct_loci.len();
            distinct_loci
                .into_iter()
                .enumerate()
                .map(|(idx, key)| {
                    let coord = if count <= 1 {
                        0.5
                    } else {
                        idx as f64 / (count - 1) as f64
                    };
                    (key, coord)
                })
                .collect()
        };
        let regime_order: Vec<String> = all_regimes.into_iter().collect();

        let resource_metric = select_resource_metric(&numeric_records);
        let resource_costs: Vec<f64> = numeric_records
            .iter()
            .map(|(record, _)| candidate_resource_cost(record, resource_metric))
            .collect();
        let resource_ranks = compute_resource_ranks(&resource_costs);

        let mut features: Vec<CandidateFeatures<'_>> = Vec::with_capacity(n);
        for (idx, (record, deltas)) in numeric_records.iter().enumerate() {
            let m = deltas.len() as f64;
            let raw_mean = raw_means[idx];
            let mu_eb = (m * raw_mean + prior_strength * prior_mean) / (m + prior_strength);
            let (b2_regime_skew, best_regime_delta, best_regime_name) =
                compute_regime_features(record, &regime_order, mu_eb);
            let diff_lines = resolved_diff_lines(record);
            let b4_occam_simplicity = occam_simplicity(diff_lines);
            let locus_key = locus_keys[idx].clone();
            let b1_locus = *locus_rank_map.get(&locus_key).unwrap_or(&0.5);
            let descriptor = BehavioralDescriptor {
                locus_key: locus_key.clone(),
                b1_locus,
                b2_regime_skew,
                b3_resource_rank: resource_ranks[idx],
                b4_occam_simplicity,
            };
            features.push(CandidateFeatures {
                record,
                samples: deltas.len(),
                raw_mean,
                mu_eb,
                best_regime_delta,
                best_regime_name,
                diff_lines,
                resource_cost: resource_costs[idx],
                locus_key,
                descriptor,
            });
        }

        // Sort deterministically by descending mu_eb so centroid 0 is always the EB leader.
        features.sort_by(|left, right| {
            right
                .mu_eb
                .total_cmp(&left.mu_eb)
                .then_with(|| right.samples.cmp(&left.samples))
                .then_with(|| left.record.candidate_id.cmp(&right.record.candidate_id))
        });

        // Deterministic farthest-point centroid seeding capped at K niches.
        let mut centroids: Vec<usize> = vec![0];
        while centroids.len() < k_target {
            let mut best_candidate: Option<(usize, f64)> = None;
            for idx in 0..features.len() {
                if centroids.contains(&idx) {
                    continue;
                }
                let min_dist = centroids
                    .iter()
                    .map(|&c| descriptor_distance(&features[idx], &features[c]))
                    .fold(f64::INFINITY, f64::min);
                match best_candidate {
                    None => best_candidate = Some((idx, min_dist)),
                    Some((prev_idx, prev_dist)) => {
                        if min_dist > prev_dist + 1e-12
                            || ((min_dist - prev_dist).abs() <= 1e-12
                                && (features[idx].mu_eb > features[prev_idx].mu_eb + 1e-12
                                    || ((features[idx].mu_eb - features[prev_idx].mu_eb).abs()
                                        <= 1e-12
                                        && features[idx].record.candidate_id
                                            < features[prev_idx].record.candidate_id)))
                        {
                            best_candidate = Some((idx, min_dist));
                        }
                    }
                }
            }
            let Some((next_centroid, dist)) = best_candidate else {
                break;
            };
            if dist < MIN_NICHE_RADIUS {
                break;
            }
            centroids.push(next_centroid);
        }

        // Voronoi assignment of every numeric candidate to its nearest centroid.
        let mut niche_members: Vec<Vec<usize>> = vec![Vec::new(); centroids.len()];
        for idx in 0..features.len() {
            let mut best_c = 0usize;
            let mut best_dist = f64::INFINITY;
            for (c_pos, &centroid_idx) in centroids.iter().enumerate() {
                let dist = descriptor_distance(&features[idx], &features[centroid_idx]);
                if dist < best_dist - 1e-12 {
                    best_dist = dist;
                    best_c = c_pos;
                }
            }
            niche_members[best_c].push(idx);
        }

        let mut niche_ids: Vec<String> = Vec::with_capacity(centroids.len());
        for (c_pos, &centroid_idx) in centroids.iter().enumerate() {
            niche_ids.push(format!(
                "niche-{:02}-{}",
                c_pos + 1,
                slug(&features[centroid_idx].locus_key)
            ));
        }

        let mut candidate_niches: BTreeMap<String, String> = BTreeMap::new();
        let mut elites: Vec<NicheElite> = Vec::new();
        for (c_pos, members) in niche_members.iter().enumerate() {
            if members.is_empty() {
                continue;
            }
            let niche_id = niche_ids[c_pos].clone();
            for &m_idx in members {
                candidate_niches.insert(
                    features[m_idx].record.candidate_id.clone(),
                    niche_id.clone(),
                );
            }
            // Retain 1 EB-shrunk champion per niche.
            let &champ_idx = members
                .iter()
                .min_by(|&&a, &&b| {
                    features[b]
                        .mu_eb
                        .total_cmp(&features[a].mu_eb)
                        .then_with(|| features[b].samples.cmp(&features[a].samples))
                        .then_with(|| features[b].record.round.cmp(&features[a].record.round))
                        .then_with(|| {
                            features[a]
                                .record
                                .candidate_id
                                .cmp(&features[b].record.candidate_id)
                        })
                })
                .expect("niche has at least one member");
            let champ = &features[champ_idx];
            let (total_children, consec_non_improving_children) =
                compute_child_rotting_stats(&task_records, &champ.record.candidate_id, champ.mu_eb);
            elites.push(NicheElite {
                niche_id,
                locus_key: champ.locus_key.clone(),
                candidate_id: champ.record.candidate_id.clone(),
                name: champ.record.name.clone(),
                round: champ.record.round,
                samples: champ.samples,
                raw_mean: champ.raw_mean,
                mu_eb: champ.mu_eb,
                best_regime_delta: champ.best_regime_delta,
                best_regime_name: champ.best_regime_name.clone(),
                diff_lines: champ.diff_lines,
                resource_cost: champ.resource_cost,
                descriptor: champ.descriptor.clone(),
                members_count: members.len(),
                total_children,
                consec_non_improving_children,
            });
        }

        elites.sort_by(|left, right| {
            right
                .mu_eb
                .total_cmp(&left.mu_eb)
                .then_with(|| left.niche_id.cmp(&right.niche_id))
        });

        let pareto_stones =
            extract_pareto_stepping_stones(&features, &candidate_niches, MAX_PARETO_STONES);
        let repair_pool = build_repair_pool(&task_records, &features, prior_mean);

        NicheArchive {
            task_id: task_id.to_string(),
            world_id: world_id.map(ToOwned::to_owned),
            k_target,
            total_numeric_candidates: n,
            prior_mean,
            prior_strength,
            elites,
            pareto_stones,
            repair_pool,
            candidate_niches,
        }
    }
}

/// Allocate `workers` parent slots for `round` using MAD-sigmoid elite scoring,
/// rotting survival-hazard decay, AB-MCTS virtual `GEN` arm competition,
/// without-replacement parent diversity, and `epsilon = 0.10`-floored propensities.
pub fn allocate_parents(
    archive: &NicheArchive,
    records: &[LedgerRecord],
    workers: usize,
    round: u32,
    seed: u64,
    noise: Option<&NoiseModel>,
) -> ParentSelectionReport {
    let occupied = archive.elites.len();
    let k_target = archive.k_target.max(occupied).max(1);
    let propensity_floor = SELECTION_EPSILON / (occupied + 1) as f64;

    let (gen_successes, gen_failures) = count_gen_outcomes(archive, records);
    let round_seed = seed
        ^ (round as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (occupied as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
    let mut rng = XorShift64::new(round_seed);

    let unoccupied_bonus = 0.35 * (k_target.saturating_sub(occupied) as f64 / k_target as f64);
    let gen_utility = sample_beta_approx(
        &mut rng,
        1.0 + gen_successes as f64,
        1.0 + gen_failures as f64,
    ) + unoccupied_bonus;

    if occupied == 0 {
        let mut arm_probabilities = BTreeMap::new();
        arm_probabilities.insert(GEN_ARM_KEY.to_string(), 1.0);
        let slots = (0..workers)
            .map(|slot| ParentSlot {
                slot,
                role: Origin::New,
                parent_id: None,
                parent_name: None,
                niche_id: None,
                inspiration_id: None,
                repair_target_id: None,
                selection_propensity: 1.0,
            })
            .collect();
        return ParentSelectionReport {
            task_id: archive.task_id.clone(),
            round,
            seed,
            workers,
            k_target,
            occupied_niches: 0,
            gen_successes,
            gen_failures,
            gen_utility,
            propensity_floor,
            arm_probabilities,
            slots,
        };
    }

    let eb_values: Vec<f64> = archive.elites.iter().map(|elite| elite.mu_eb).collect();
    let median_eb = median(&eb_values);
    let abs_devs: Vec<f64> = eb_values.iter().map(|v| (v - median_eb).abs()).collect();
    let mad_eb = 1.4826 * median(&abs_devs);
    let sigma_noise = noise
        .map(|model| model.stdev.max(model.robust_sigma))
        .unwrap_or(0.0);
    let scale = mad_eb.max(sigma_noise).max(1e-6);

    let base_sigmoids: Vec<f64> = archive
        .elites
        .iter()
        .map(|elite| sigmoid(2.0 * (elite.mu_eb - median_eb) / scale))
        .collect();

    let mut virtual_children = vec![0usize; occupied];
    let mut used_elites = vec![false; occupied];
    let mut used_repairs: BTreeSet<String> = BTreeSet::new();

    // Compute initial arm probabilities across `{elites..., GEN}` for diagnostics & SNDR.
    let initial_probs = compute_arm_probabilities(
        archive,
        &base_sigmoids,
        &virtual_children,
        &used_elites,
        gen_utility,
        true,
    );
    let mut arm_probabilities = BTreeMap::new();
    for (idx, prob) in &initial_probs {
        if *idx == occupied {
            arm_probabilities.insert(GEN_ARM_KEY.to_string(), *prob);
        } else {
            arm_probabilities.insert(archive.elites[*idx].candidate_id.clone(), *prob);
        }
    }

    let mut slots = Vec::with_capacity(workers);
    let mut gen_picks = 0usize;
    for slot_idx in 0..workers {
        let has_unused_elites = used_elites.iter().any(|used| !*used);
        let allow_gen = gen_picks == 0 || !has_unused_elites;
        let probs = compute_arm_probabilities(
            archive,
            &base_sigmoids,
            &virtual_children,
            &used_elites,
            gen_utility,
            allow_gen,
        );
        let (chosen_arm, chosen_prob) = sample_categorical(&mut rng, &probs);
        let propensity = chosen_prob.clamp(propensity_floor, 1.0);

        if chosen_arm == occupied {
            gen_picks += 1;
            slots.push(ParentSlot {
                slot: slot_idx,
                role: Origin::New,
                parent_id: None,
                parent_name: None,
                niche_id: None,
                inspiration_id: None,
                repair_target_id: None,
                selection_propensity: propensity,
            });
            continue;
        }

        used_elites[chosen_arm] = true;
        virtual_children[chosen_arm] += 1;
        let elite = &archive.elites[chosen_arm];

        // Check if an anchored fixable child exists for this elite.
        let repair_match = archive
            .repair_pool
            .iter()
            .find(|rep| {
                !used_repairs.contains(&rep.candidate_id)
                    && (rep.anchor_id == elite.candidate_id
                        || rep.parent_id.as_deref() == Some(elite.candidate_id.as_str()))
            })
            .cloned();

        let (role, inspiration_id, repair_target_id) = if let Some(rep) = repair_match {
            used_repairs.insert(rep.candidate_id.clone());
            (Origin::Repair, None, Some(rep.candidate_id))
        } else if let Some(insp) = select_cross_niche_inspiration(archive, elite, &mut rng) {
            (Origin::Combination, Some(insp), None)
        } else {
            (Origin::Refine, None, None)
        };

        slots.push(ParentSlot {
            slot: slot_idx,
            role,
            parent_id: Some(elite.candidate_id.clone()),
            parent_name: Some(elite.name.clone()),
            niche_id: Some(elite.niche_id.clone()),
            inspiration_id,
            repair_target_id,
            selection_propensity: propensity,
        });
    }

    ParentSelectionReport {
        task_id: archive.task_id.clone(),
        round,
        seed,
        workers,
        k_target,
        occupied_niches: occupied,
        gen_successes,
        gen_failures,
        gen_utility,
        propensity_floor,
        arm_probabilities,
        slots,
    }
}

/// Evaluate a target parent-allocation policy via 1-step myopic Self-Normalized
/// Doubly Robust (SNDR) off-policy estimation over logged propensities.
pub fn evaluate_one_step_sndr(
    records: &[LedgerRecord],
    target_probs: &BTreeMap<String, f64>,
) -> Option<SndrDiagnostic> {
    let mut logged: Vec<(String, f64, f64)> = Vec::new();
    for record in records {
        let Some(p_log) = record.selection_propensity else {
            continue;
        };
        if !p_log.is_finite() || p_log <= 0.0 || p_log > 1.0 {
            continue;
        }
        let deltas = record.deltas();
        if deltas.is_empty() {
            continue;
        }
        let reward = deltas.iter().sum::<f64>() / deltas.len() as f64;
        if !reward.is_finite() {
            continue;
        }
        let arm_key = record
            .parent_id
            .clone()
            .unwrap_or_else(|| GEN_ARM_KEY.to_string());
        logged.push((arm_key, p_log, reward));
    }

    let n = logged.len();
    if n == 0 {
        return None;
    }

    let logged_mean = logged.iter().map(|(_, _, r)| *r).sum::<f64>() / n as f64;
    let mut arm_stats: BTreeMap<&str, (usize, f64)> = BTreeMap::new();
    for (arm, _, reward) in &logged {
        let entry = arm_stats.entry(arm.as_str()).or_insert((0, 0.0));
        entry.0 += 1;
        entry.1 += *reward;
    }

    // Direct-method term E_{a ~ pi}[q_hat(a)] with Empirical-Bayes shrinkage to logged_mean.
    let mut pi_sum = 0.0_f64;
    let mut dm_weighted = 0.0_f64;
    for (arm, &prob) in target_probs {
        if !prob.is_finite() || prob <= 0.0 {
            continue;
        }
        let canonical = canonical_arm_key(arm);
        let q_hat = arm_stats
            .get(canonical)
            .map(|&(cnt, sum)| (sum + logged_mean) / (cnt as f64 + 1.0))
            .unwrap_or(logged_mean);
        pi_sum += prob;
        dm_weighted += prob * q_hat;
    }
    let dm_estimate = if pi_sum > 0.0 {
        dm_weighted / pi_sum
    } else {
        logged_mean
    };

    let mut sum_w = 0.0_f64;
    let mut sum_w2 = 0.0_f64;
    let mut sum_wr = 0.0_f64;
    let mut sum_w_resid = 0.0_f64;

    for (arm, p_log, reward) in &logged {
        let raw_pi = lookup_target_prob(target_probs, arm);
        let pi = if pi_sum > 0.0 {
            (raw_pi / pi_sum).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let w = pi / *p_log;
        let q_hat_loo = match arm_stats.get(arm.as_str()) {
            Some(&(cnt, sum)) if cnt > 1 => (sum - *reward + logged_mean) / (cnt as f64),
            _ => logged_mean,
        };
        sum_w += w;
        sum_w2 += w * w;
        sum_wr += w * *reward;
        sum_w_resid += w * (*reward - q_hat_loo);
    }

    let n_eff = if sum_w2 > 0.0 {
        (sum_w * sum_w) / sum_w2
    } else {
        0.0
    };
    let n_eff_threshold = 15.0_f64.max(0.25 * n as f64);
    let promotable = sum_w > 0.0 && n_eff >= n_eff_threshold;
    let snips_estimate = if sum_w > 0.0 {
        sum_wr / sum_w
    } else {
        logged_mean
    };
    let sndr_estimate = if sum_w > 0.0 {
        dm_estimate + sum_w_resid / sum_w
    } else {
        dm_estimate
    };

    Some(SndrDiagnostic {
        scope_label: SNDR_SCOPE_LABEL.to_string(),
        logged_samples: n,
        n_eff,
        n_eff_threshold,
        promotable,
        sndr_estimate,
        snips_estimate,
        dm_estimate,
        logged_mean,
        sum_weights: sum_w,
    })
}

fn canonical_arm_key(arm: &str) -> &str {
    if arm.is_empty() || arm.eq_ignore_ascii_case("gen") || arm == GEN_ARM_KEY {
        GEN_ARM_KEY
    } else {
        arm
    }
}

fn lookup_target_prob(target_probs: &BTreeMap<String, f64>, arm: &str) -> f64 {
    if arm == GEN_ARM_KEY {
        for key in [GEN_ARM_KEY, "GEN", "gen", ""] {
            if let Some(&val) = target_probs.get(key) {
                if val.is_finite() && val > 0.0 {
                    return val;
                }
            }
        }
        0.0
    } else {
        target_probs
            .get(arm)
            .copied()
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0)
    }
}

fn compute_arm_probabilities(
    archive: &NicheArchive,
    base_sigmoids: &[f64],
    virtual_children: &[usize],
    used_elites: &[bool],
    gen_utility: f64,
    allow_gen: bool,
) -> Vec<(usize, f64)> {
    let occupied = archive.elites.len();
    let mut raw_arms: Vec<(usize, f64)> = Vec::new();
    for (idx, elite) in archive.elites.iter().enumerate() {
        if used_elites[idx] {
            continue;
        }
        let total_c = elite.total_children + virtual_children[idx];
        let hazard = (-0.55 * elite.consec_non_improving_children as f64).exp()
            / (1.0 + 0.35 * total_c as f64).sqrt();
        let weight = (base_sigmoids[idx] * hazard).max(1e-9);
        raw_arms.push((idx, weight));
    }
    // Include virtual GEN when allowed or when all niche elites have already been assigned.
    if allow_gen || raw_arms.is_empty() {
        raw_arms.push((occupied, gen_utility.max(1e-6)));
    }

    let m = raw_arms.len();
    let sum_raw: f64 = raw_arms.iter().map(|(_, w)| *w).sum();
    let uniform_floor = SELECTION_EPSILON / m as f64;
    raw_arms
        .into_iter()
        .map(|(arm_idx, w)| {
            let p = if sum_raw > 0.0 {
                (1.0 - SELECTION_EPSILON) * (w / sum_raw) + uniform_floor
            } else {
                1.0 / m as f64
            };
            (arm_idx, p)
        })
        .collect()
}

fn sample_categorical(rng: &mut XorShift64, probs: &[(usize, f64)]) -> (usize, f64) {
    let total: f64 = probs.iter().map(|(_, p)| *p).sum();
    let target = rng.next_f64() * total;
    let mut acc = 0.0;
    for &(arm, p) in probs {
        acc += p;
        if target <= acc {
            return (arm, p);
        }
    }
    *probs.last().expect("at least GEN arm is available")
}

fn select_cross_niche_inspiration(
    archive: &NicheArchive,
    elite: &NicheElite,
    rng: &mut XorShift64,
) -> Option<String> {
    let mut pool: Vec<&str> = Vec::new();
    for stone in &archive.pareto_stones {
        if stone.niche_id != elite.niche_id && stone.candidate_id != elite.candidate_id {
            pool.push(stone.candidate_id.as_str());
        }
    }
    for other in &archive.elites {
        if other.niche_id != elite.niche_id
            && other.candidate_id != elite.candidate_id
            && !pool.contains(&other.candidate_id.as_str())
        {
            pool.push(other.candidate_id.as_str());
        }
    }
    if pool.is_empty() {
        return None;
    }
    let trigger_combo = elite.consec_non_improving_children >= 1 || rng.next_f64() < 0.25;
    if !trigger_combo {
        return None;
    }
    let pick = (rng.next_u64() as usize) % pool.len();
    Some(pool[pick].to_string())
}

fn count_gen_outcomes(archive: &NicheArchive, records: &[LedgerRecord]) -> (usize, usize) {
    let elite_ids: BTreeSet<&str> = archive
        .elites
        .iter()
        .map(|elite| elite.candidate_id.as_str())
        .collect();
    let mut successes = 0usize;
    let mut failures = 0usize;
    for record in records {
        if record.task_id != archive.task_id {
            continue;
        }
        if archive
            .world_id
            .as_deref()
            .is_some_and(|world| record.world_id != world)
        {
            continue;
        }
        if record.origin != Origin::New && record.parent_id.is_some() {
            continue;
        }
        let deltas = record.deltas();
        if deltas.is_empty() {
            if is_hard_broken(record) || record.rejected {
                failures += 1;
            }
            continue;
        }
        let mean = deltas.iter().sum::<f64>() / deltas.len() as f64;
        if record.submitted
            || elite_ids.contains(record.candidate_id.as_str())
            || (!record.rejected && mean > archive.prior_mean)
        {
            successes += 1;
        } else {
            failures += 1;
        }
    }
    (successes, failures)
}

fn is_hard_broken(record: &LedgerRecord) -> bool {
    let fc = record.fail_class.trim().to_ascii_lowercase();
    if fc == "fixable" {
        return false;
    }
    if matches!(
        fc.as_str(),
        "hard_broken"
            | "hard_fail"
            | "broken"
            | "crash"
            | "compile_error"
            | "build_error"
            | "timeout"
            | "oom"
            | "invariant_violated"
            | "correctness_fail"
            | "invalid"
            | "unfixable"
    ) {
        return true;
    }
    record
        .failure_genealogy
        .as_ref()
        .is_some_and(|g| g.kind == FailureConstraintKind::InvariantViolated)
}

fn primary_locus_key(record: &LedgerRecord) -> String {
    let ip = record
        .mechanism
        .intervention_point
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let op = record
        .mechanism
        .core_operator
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    match (ip, op) {
        (Some(a), Some(b)) if a.eq_ignore_ascii_case(b) => a.to_lowercase(),
        (Some(a), Some(b)) => format!("{}::{}", a.to_lowercase(), b.to_lowercase()),
        (Some(a), None) => a.to_lowercase(),
        (None, Some(b)) => b.to_lowercase(),
        (None, None) => {
            if let Some(hunk) = record
                .diff_sketch
                .as_ref()
                .and_then(|sketch| sketch.hunks.first())
            {
                format!("{}:b{}", hunk.file.trim(), hunk.base_start / 50)
            } else {
                record.resolved_family()
            }
        }
    }
}

fn compute_regime_features(
    record: &LedgerRecord,
    regime_order: &[String],
    fallback_eb: f64,
) -> (f64, f64, Option<String>) {
    let mut by_regime: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut all_cases: Vec<f64> = Vec::new();
    for eval in &record.evaluations {
        for (regime, &delta) in &eval.regime_deltas {
            if delta.is_finite() {
                by_regime.entry(regime.clone()).or_default().push(delta);
            }
        }
        for &cd in &eval.case_deltas {
            if cd.is_finite() {
                all_cases.push(cd);
            }
        }
    }

    if !by_regime.is_empty() {
        let means: BTreeMap<String, f64> = by_regime
            .into_iter()
            .map(|(k, vals)| (k, vals.iter().sum::<f64>() / vals.len() as f64))
            .collect();
        let (best_name, best_val) = means
            .iter()
            .max_by(|(ka, va), (kb, vb)| va.total_cmp(vb).then_with(|| kb.cmp(ka)))
            .map(|(k, v)| (k.clone(), *v))
            .expect("non-empty regime map");
        let skew = if regime_order.len() >= 2 {
            let min_val = means.values().copied().fold(f64::INFINITY, f64::min);
            let denom_idx = (regime_order.len() - 1) as f64;
            let mut weighted_pos = 0.0;
            let mut weight_sum = 0.0;
            for (idx, regime) in regime_order.iter().enumerate() {
                if let Some(&val) = means.get(regime) {
                    let w = (val - min_val).max(0.0) + 1e-3;
                    weighted_pos += w * (idx as f64 / denom_idx);
                    weight_sum += w;
                }
            }
            if weight_sum > 0.0 {
                (weighted_pos / weight_sum).clamp(0.0, 1.0)
            } else {
                0.5
            }
        } else {
            0.5
        };
        return (skew, best_val, Some(best_name));
    }

    if !all_cases.is_empty() {
        let best_case = all_cases.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let min_case = all_cases.iter().copied().fold(f64::INFINITY, f64::min);
        let skew = if all_cases.len() >= 2 && (best_case - min_case) > 1e-9 {
            let med = median(&all_cases);
            ((best_case - med) / (best_case - min_case)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        return (skew, best_case, None);
    }

    (0.5, fallback_eb, None)
}

fn select_resource_metric(numeric_records: &[(&LedgerRecord, Vec<f64>)]) -> ResourceMetric {
    if numeric_records
        .iter()
        .all(|(r, _)| r.evaluations.iter().any(|e| e.peak_memory_mb.is_some()))
    {
        ResourceMetric::PeakMemoryMb
    } else if numeric_records
        .iter()
        .all(|(r, _)| r.evaluations.iter().any(|e| e.wall_seconds.is_some()))
    {
        ResourceMetric::WallSeconds
    } else if numeric_records
        .iter()
        .all(|(r, _)| r.evaluations.iter().any(|e| e.gpu_seconds.is_some()))
    {
        ResourceMetric::GpuSeconds
    } else {
        ResourceMetric::CostUnits
    }
}

fn candidate_resource_cost(record: &LedgerRecord, metric: ResourceMetric) -> f64 {
    let vals: Vec<f64> = match metric {
        ResourceMetric::PeakMemoryMb => record
            .evaluations
            .iter()
            .filter_map(|e| e.peak_memory_mb)
            .collect(),
        ResourceMetric::WallSeconds => record
            .evaluations
            .iter()
            .filter_map(|e| e.wall_seconds)
            .collect(),
        ResourceMetric::GpuSeconds => record
            .evaluations
            .iter()
            .filter_map(|e| e.gpu_seconds)
            .collect(),
        ResourceMetric::CostUnits => record
            .evaluations
            .iter()
            .map(|e| e.cost_units.max(0.0))
            .collect(),
    };
    if vals.is_empty() {
        1.0
    } else {
        (vals.iter().sum::<f64>() / vals.len() as f64).max(0.0)
    }
}

/// Compute mid-ranks in `[0, 1]` using 10%-log-buckets so small timing noise
/// does not fragment identical-tier candidates into spurious niches.
fn compute_resource_ranks(costs: &[f64]) -> Vec<f64> {
    let n = costs.len();
    if n <= 1 {
        return vec![0.5; n];
    }
    let min_c = costs.iter().copied().fold(f64::INFINITY, f64::min);
    let max_c = costs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if max_c <= min_c * 1.05 + 1e-9 {
        return vec![0.5; n];
    }
    let buckets: Vec<i64> = costs
        .iter()
        .map(|&c| ((c.max(0.0) + 1e-6).ln() / 0.10).round() as i64)
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| buckets[i]);

    let mut ranks = vec![0.5; n];
    let mut pos = 0usize;
    while pos < n {
        let mut end = pos + 1;
        while end < n && buckets[order[end]] == buckets[order[pos]] {
            end += 1;
        }
        let avg_rank = 0.5 * (pos + end - 1) as f64 / (n - 1) as f64;
        for &idx in &order[pos..end] {
            ranks[idx] = avg_rank;
        }
        pos = end;
    }
    ranks
}

fn resolved_diff_lines(record: &LedgerRecord) -> u32 {
    if let Some(lines) = record.diff_lines {
        return lines;
    }
    if let Some(sketch) = &record.diff_sketch {
        if !sketch.hunks.is_empty() {
            return sketch.hunks.iter().map(|h| h.add_len.max(h.base_len)).sum();
        }
    }
    25
}

/// Occam simplicity in `(0, 1]` decreasing smoothly with diff line count.
pub fn occam_simplicity(diff_lines: u32) -> f64 {
    1.0 / (1.0 + ((diff_lines as f64) / 25.0).ln_1p())
}

fn descriptor_distance(a: &CandidateFeatures<'_>, b: &CandidateFeatures<'_>) -> f64 {
    let d_locus = if a.locus_key == b.locus_key { 0.0 } else { 1.0 };
    let d_regime = a.descriptor.b2_regime_skew - b.descriptor.b2_regime_skew;
    let d_res = a.descriptor.b3_resource_rank - b.descriptor.b3_resource_rank;
    let d_occam = a.descriptor.b4_occam_simplicity - b.descriptor.b4_occam_simplicity;
    (d_locus * d_locus + d_regime * d_regime + d_res * d_res + d_occam * d_occam).sqrt()
}

fn compute_child_rotting_stats(
    task_records: &[&LedgerRecord],
    parent_id: &str,
    parent_mu_eb: f64,
) -> (usize, usize) {
    let mut children: Vec<&LedgerRecord> = task_records
        .iter()
        .copied()
        .filter(|record| record.parent_id.as_deref() == Some(parent_id))
        .collect();
    children.sort_by(|left, right| {
        (left.round, left.ordinal, &left.candidate_id).cmp(&(
            right.round,
            right.ordinal,
            &right.candidate_id,
        ))
    });
    let total_children = children.len();
    let mut consec_non_improving = 0usize;
    for child in children.iter().rev() {
        let deltas = child.deltas();
        let improved = !child.rejected
            && !is_hard_broken(child)
            && !deltas.is_empty()
            && (deltas.iter().sum::<f64>() / deltas.len() as f64) > parent_mu_eb;
        if improved {
            break;
        }
        consec_non_improving += 1;
    }
    (total_children, consec_non_improving)
}

fn extract_pareto_stepping_stones(
    features: &[CandidateFeatures<'_>],
    candidate_niches: &BTreeMap<String, String>,
    max_stones: usize,
) -> Vec<ParetoSteppingStone> {
    let objectives: Vec<[f64; 4]> = features
        .iter()
        .map(|f| {
            [
                f.mu_eb,
                f.best_regime_delta,
                -(f.diff_lines as f64),
                -f.resource_cost,
            ]
        })
        .collect();

    let mut non_dominated: Vec<usize> = Vec::new();
    for i in 0..features.len() {
        let mut dominated = false;
        for j in 0..features.len() {
            if i == j {
                continue;
            }
            if pareto_dominates(&objectives[j], &objectives[i]) {
                dominated = true;
                break;
            }
        }
        if !dominated {
            non_dominated.push(i);
        }
    }

    if non_dominated.len() > max_stones {
        // Retain objective extremes and rank the remainder by NSGA-II crowding distance.
        let crowding = crowding_distances(&non_dominated, &objectives);
        let mut order: Vec<usize> = (0..non_dominated.len()).collect();
        order.sort_by(|&a, &b| {
            crowding[b]
                .total_cmp(&crowding[a])
                .then_with(|| {
                    features[non_dominated[b]]
                        .best_regime_delta
                        .total_cmp(&features[non_dominated[a]].best_regime_delta)
                })
                .then_with(|| {
                    features[non_dominated[b]]
                        .mu_eb
                        .total_cmp(&features[non_dominated[a]].mu_eb)
                })
                .then_with(|| {
                    features[non_dominated[a]]
                        .record
                        .candidate_id
                        .cmp(&features[non_dominated[b]].record.candidate_id)
                })
        });
        order.truncate(max_stones);
        non_dominated = order.into_iter().map(|pos| non_dominated[pos]).collect();
    }

    non_dominated.sort_by(|&a, &b| {
        features[b]
            .best_regime_delta
            .total_cmp(&features[a].best_regime_delta)
            .then_with(|| features[b].mu_eb.total_cmp(&features[a].mu_eb))
            .then_with(|| {
                features[a]
                    .record
                    .candidate_id
                    .cmp(&features[b].record.candidate_id)
            })
    });

    non_dominated
        .into_iter()
        .map(|idx| {
            let f = &features[idx];
            ParetoSteppingStone {
                candidate_id: f.record.candidate_id.clone(),
                name: f.record.name.clone(),
                niche_id: candidate_niches
                    .get(&f.record.candidate_id)
                    .cloned()
                    .unwrap_or_else(|| "unassigned".to_string()),
                round: f.record.round,
                mu_eb: f.mu_eb,
                best_regime_delta: f.best_regime_delta,
                best_regime_name: f.best_regime_name.clone(),
                diff_lines: f.diff_lines,
                resource_cost: f.resource_cost,
                descriptor: f.descriptor.clone(),
            }
        })
        .collect()
}

fn pareto_dominates(a: &[f64; 4], b: &[f64; 4]) -> bool {
    let mut strictly_better = false;
    for k in 0..4 {
        if a[k] < b[k] - 1e-9 {
            return false;
        }
        if a[k] > b[k] + 1e-9 {
            strictly_better = true;
        }
    }
    strictly_better
}

fn crowding_distances(indices: &[usize], objectives: &[[f64; 4]]) -> Vec<f64> {
    let m = indices.len();
    let mut dist = vec![0.0_f64; m];
    if m <= 2 {
        return vec![f64::INFINITY; m];
    }
    for obj in [0, 1, 2, 3] {
        let mut order: Vec<usize> = (0..m).collect();
        order.sort_by(|&a, &b| objectives[indices[a]][obj].total_cmp(&objectives[indices[b]][obj]));
        let min_v = objectives[indices[order[0]]][obj];
        let max_v = objectives[indices[order[m - 1]]][obj];
        dist[order[0]] = f64::INFINITY;
        dist[order[m - 1]] = f64::INFINITY;
        let span = max_v - min_v;
        if span <= 1e-12 {
            continue;
        }
        for pos in 1..(m - 1) {
            if dist[order[pos]].is_finite() {
                let prev = objectives[indices[order[pos - 1]]][obj];
                let next = objectives[indices[order[pos + 1]]][obj];
                dist[order[pos]] += (next - prev) / span;
            }
        }
    }
    dist
}

fn build_repair_pool(
    task_records: &[&LedgerRecord],
    features: &[CandidateFeatures<'_>],
    prior_mean: f64,
) -> Vec<RepairCandidate> {
    let mut by_id: BTreeMap<&str, f64> = BTreeMap::new();
    let mut best_by_family: BTreeMap<String, (String, f64)> = BTreeMap::new();
    for f in features {
        by_id.insert(f.record.candidate_id.as_str(), f.mu_eb);
        if f.mu_eb > prior_mean || f.record.submitted {
            let fam = f.record.resolved_family();
            best_by_family
                .entry(fam)
                .and_modify(|existing| {
                    if f.mu_eb > existing.1 {
                        *existing = (f.record.candidate_id.clone(), f.mu_eb);
                    }
                })
                .or_insert_with(|| (f.record.candidate_id.clone(), f.mu_eb));
        }
    }

    let mut pool = Vec::new();
    for record in task_records {
        if record.submitted || !record.fail_class.eq_ignore_ascii_case("fixable") {
            continue;
        }
        let anchor = record
            .parent_id
            .as_deref()
            .and_then(|pid| by_id.get(pid).map(|&eb| (pid.to_string(), eb)))
            .or_else(|| {
                best_by_family
                    .get(&record.resolved_family())
                    .filter(|(aid, _)| aid != &record.candidate_id)
                    .cloned()
            });
        let Some((anchor_id, anchor_mu_eb)) = anchor else {
            continue;
        };
        // Skip if this fixable candidate already has a successful child beating its anchor.
        let already_repaired = task_records.iter().any(|child| {
            child.parent_id.as_deref() == Some(record.candidate_id.as_str())
                && !child.rejected
                && (child.submitted
                    || by_id
                        .get(child.candidate_id.as_str())
                        .is_some_and(|&eb| eb > anchor_mu_eb))
        });
        if already_repaired {
            continue;
        }
        pool.push(RepairCandidate {
            candidate_id: record.candidate_id.clone(),
            name: record.name.clone(),
            parent_id: record.parent_id.clone(),
            anchor_id,
            anchor_mu_eb,
            round: record.round,
            fail_class: record.fail_class.clone(),
        });
    }

    pool.sort_by(|left, right| {
        right
            .anchor_mu_eb
            .total_cmp(&left.anchor_mu_eb)
            .then_with(|| right.round.cmp(&left.round))
            .then_with(|| left.candidate_id.cmp(&right.candidate_id))
    });
    pool
}

/// Compute Empirical-Bayes prior strength `tau_0` clamped to `[0.25, 4.0]`.
pub(crate) fn eb_prior_strength(
    means: &[f64],
    counts: &[usize],
    noise: Option<&NoiseModel>,
) -> f64 {
    let Some(model) = noise else {
        return 1.0;
    };
    let sigma_noise = model.stdev.max(model.robust_sigma);
    if !sigma_noise.is_finite() || sigma_noise <= 0.0 || means.len() < 2 {
        return 1.0;
    }
    let n = means.len() as f64;
    let grand_mean = means.iter().sum::<f64>() / n;
    let var_total = means
        .iter()
        .map(|v| {
            let d = v - grand_mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    let avg_m = (counts.iter().sum::<usize>() as f64 / n).max(1.0);
    let noise_var = sigma_noise * sigma_noise;
    let sigma_between_sq = (var_total - noise_var / avg_m).max(1e-6);
    (noise_var / sigma_between_sq).clamp(0.25, 4.0)
}

pub(crate) fn median(values: &[f64]) -> f64 {
    debug_assert!(!values.is_empty());
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        0.5 * (sorted[mid - 1] + sorted[mid])
    } else {
        sorted[mid]
    }
}

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn slug(text: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
        if out.len() >= 24 {
            break;
        }
    }
    let trimmed = out.trim_end_matches('-');
    if trimmed.is_empty() {
        "niche".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Deterministic XorShift64 PRNG (zero external crates).
#[derive(Clone, Debug)]
pub struct XorShift64(u64);

impl XorShift64 {
    /// Seed a deterministic PRNG stream, mapping zero to the golden-ratio constant.
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            seed
        })
    }

    /// Generate the next 64-bit pseudorandom word.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Generate a uniform float strictly inside `(0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }
}

/// Deterministic standard-normal sample via Box-Muller transform.
fn sample_standard_normal(rng: &mut XorShift64) -> f64 {
    let u1 = rng.next_f64().clamp(1e-15, 1.0 - 1e-15);
    let u2 = rng.next_f64();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Deterministic Gamma(shape, 1) sample via Marsaglia-Tsang (2000).
fn sample_gamma(rng: &mut XorShift64, shape: f64) -> f64 {
    let alpha = shape.max(1e-3);
    if alpha < 1.0 {
        let u = rng.next_f64().clamp(1e-15, 1.0);
        return sample_gamma(rng, alpha + 1.0) * u.powf(1.0 / alpha);
    }
    let d = alpha - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..1024 {
        let z = sample_standard_normal(rng);
        let v = 1.0 + c * z;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = rng.next_f64();
        if u < 1.0 - 0.0331 * z * z * z * z {
            return d * v3;
        }
        if u.ln() < 0.5 * z * z + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
    d
}

/// Deterministic Beta(alpha, beta) sample via Gamma ratio.
pub(crate) fn sample_beta_approx(rng: &mut XorShift64, alpha: f64, beta: f64) -> f64 {
    let x = sample_gamma(rng, alpha);
    let y = sample_gamma(rng, beta);
    if x + y <= 0.0 {
        0.5
    } else {
        (x / (x + y)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{current_test_record, EvaluationRecord};

    fn make_cand(
        id: &str,
        round: u32,
        parent: Option<&str>,
        locus: &str,
        delta: f64,
        regimes: &[(&str, f64)],
        diff_lines: u32,
    ) -> LedgerRecord {
        let mut rec = current_test_record(id, id);
        rec.task_id = "opt".to_string();
        rec.world_id = "w1".to_string();
        rec.round = round;
        rec.parent_id = parent.map(ToOwned::to_owned);
        rec.route_family_id = Some(format!("fam:{locus}"));
        rec.mechanism.intervention_point = Some(locus.to_string());
        rec.mechanism.core_operator = Some(locus.to_string());
        rec.diff_lines = Some(diff_lines);
        let mut eval = EvaluationRecord {
            id: format!("{id}:e0"),
            round: Some(round),
            delta: Some(delta),
            cost_units: 1.0,
            ..EvaluationRecord::default()
        };
        for &(rname, rdelta) in regimes {
            eval.regime_deltas.insert(rname.to_string(), rdelta);
        }
        rec.evaluations = vec![eval];
        rec
    }

    #[test]
    fn niche_elites_preserves_large_regime_stepping_stone_despite_15_greedy_children() {
        let mut records = Vec::new();
        let root = make_cand(
            "greedy-root",
            1,
            None,
            "loop-unroll",
            5.0,
            &[("small", 7.0), ("large", 1.0)],
            40,
        );
        records.push(root);

        // 15 greedy children clustered in the same small-regime niche around +5%.
        for i in 1..=15 {
            let child = make_cand(
                &format!("greedy-{i:02}"),
                1 + i as u32,
                Some("greedy-root"),
                "loop-unroll",
                5.0 + (i as f64) * 0.02,
                &[("small", 7.2), ("large", 1.0)],
                40 + (i as u32 % 4),
            );
            records.push(child);
        }

        // One +2.1% large-regime stepping-stone that excels specifically on `large`.
        let stone = make_cand(
            "large-stone",
            2,
            None,
            "cache-tiling",
            2.1,
            &[("small", -1.8), ("large", 9.6)],
            18,
        );
        records.push(stone);

        let archive = NicheArchive::build(&records, "opt", Some("w1"), None, None);
        assert!(
            archive
                .elites
                .iter()
                .any(|e| e.candidate_id == "large-stone"),
            "Niche-Elites must preserve large-regime stepping-stone; elites={:?}",
            archive
                .elites
                .iter()
                .map(|e| (&e.candidate_id, e.mu_eb))
                .collect::<Vec<_>>()
        );
        assert!(
            archive
                .pareto_stones
                .iter()
                .any(|s| s.candidate_id == "large-stone"),
            "Pareto stepping-stones must preserve large-regime specialist"
        );
        // Greedy family should not dominate all K niches (15 near-identical children collapse into 1 niche).
        assert_eq!(archive.elites.len(), 2);
    }

    #[test]
    fn allocate_parents_enforces_propensity_floor_no_duplicates_and_repair_role() {
        let mut records = vec![
            make_cand(
                "e1",
                1,
                None,
                "alloc",
                6.0,
                &[("small", 6.0), ("large", 6.0)],
                20,
            ),
            make_cand(
                "e2",
                1,
                None,
                "prefetch",
                4.0,
                &[("small", 1.0), ("large", 7.0)],
                15,
            ),
            make_cand(
                "e3",
                1,
                None,
                "simd",
                3.5,
                &[("small", 5.0), ("large", 2.0)],
                30,
            ),
        ];
        // Add an anchored fixable child of e1.
        let mut fix = current_test_record("e1-fixable", "e1-fixable");
        fix.task_id = "opt".to_string();
        fix.world_id = "w1".to_string();
        fix.round = 2;
        fix.parent_id = Some("e1".to_string());
        fix.route_family_id = Some("fam:alloc".to_string());
        fix.fail_class = "fixable".to_string();
        fix.rejected = true;
        fix.evaluations[0].delta = None;
        records.push(fix);

        // Add a hard-broken crash that must be filtered out of both elites and repair pool.
        let mut crash = current_test_record("crash-1", "crash-1");
        crash.task_id = "opt".to_string();
        crash.world_id = "w1".to_string();
        crash.round = 2;
        crash.fail_class = "compile_error".to_string();
        crash.rejected = true;
        crash.evaluations[0].delta = Some(99.0);
        records.push(crash);

        let archive = NicheArchive::build(&records, "opt", Some("w1"), None, None);
        assert!(
            !archive.elites.iter().any(|e| e.candidate_id == "crash-1"),
            "hard-broken candidate must be excluded"
        );
        assert_eq!(archive.repair_pool.len(), 1);
        assert_eq!(archive.repair_pool[0].candidate_id, "e1-fixable");

        let report_a = allocate_parents(&archive, &records, 4, 3, 77, None);
        let report_b = allocate_parents(&archive, &records, 4, 3, 77, None);
        assert_eq!(report_a, report_b, "allocation must be deterministic");
        assert_eq!(report_a.slots.len(), 4);

        let floor = SELECTION_EPSILON / (archive.elites.len() + 1) as f64;
        let mut seen_parents = BTreeSet::new();
        for slot in &report_a.slots {
            assert!(
                slot.selection_propensity + 1e-12 >= floor && slot.selection_propensity <= 1.0,
                "propensity {} out of [{floor}, 1.0]",
                slot.selection_propensity
            );
            if let Some(pid) = &slot.parent_id {
                assert!(
                    seen_parents.insert(pid.clone()),
                    "parallel workers must never receive duplicate parent `{pid}`"
                );
                if pid == "e1" {
                    assert_eq!(slot.role, Origin::Repair);
                    assert_eq!(slot.repair_target_id.as_deref(), Some("e1-fixable"));
                }
                if slot.role == Origin::Combination {
                    assert!(slot.inspiration_id.is_some());
                    assert_ne!(slot.inspiration_id.as_deref(), Some(pid.as_str()));
                }
            } else {
                assert_eq!(slot.role, Origin::New);
            }
        }
    }

    #[test]
    fn sndr_gates_promotable_by_effective_sample_size_and_labels_scope() {
        let mut target_probs = BTreeMap::new();
        target_probs.insert("p1".to_string(), 0.5);
        target_probs.insert("p2".to_string(), 0.5);

        // 20 well-covered records (w_t == 1.0) -> n_eff == 20 >= max(15, 5) -> promotable.
        let mut good_records = Vec::new();
        for i in 0..20 {
            let mut rec = current_test_record(&format!("c-{i}"), &format!("c-{i}"));
            rec.round = 2;
            rec.parent_id = Some(if i % 2 == 0 { "p1" } else { "p2" }.to_string());
            rec.selection_propensity = Some(0.5);
            rec.evaluations[0].delta = Some(if i % 2 == 0 { 4.0 } else { 2.0 });
            good_records.push(rec);
        }
        let diag = evaluate_one_step_sndr(&good_records, &target_probs).unwrap();
        assert_eq!(diag.scope_label, SNDR_SCOPE_LABEL);
        assert!(diag.promotable, "expected promotable: {diag:?}");
        assert!((diag.n_eff - 20.0).abs() < 1e-9);
        assert!((diag.sndr_estimate - 3.0).abs() < 1e-6);

        // Small sample (n = 8 < 15) must NOT be promotable even with uniform weights.
        let small_diag = evaluate_one_step_sndr(&good_records[..8], &target_probs).unwrap();
        assert!(!small_diag.promotable);
        assert_eq!(small_diag.n_eff_threshold, 15.0);

        // Extreme importance weight skew collapses n_eff below 0.25 * n -> NOT promotable.
        let mut skewed_probs = BTreeMap::new();
        skewed_probs.insert("p1".to_string(), 0.99);
        skewed_probs.insert("p2".to_string(), 0.01);
        let mut skewed_records = Vec::new();
        for i in 0..40 {
            let mut rec = current_test_record(&format!("s-{i}"), &format!("s-{i}"));
            rec.round = 2;
            if i == 0 {
                rec.parent_id = Some("p1".to_string());
                rec.selection_propensity = Some(0.02);
                rec.evaluations[0].delta = Some(8.0);
            } else {
                rec.parent_id = Some("p2".to_string());
                rec.selection_propensity = Some(0.98);
                rec.evaluations[0].delta = Some(1.0);
            }
            skewed_records.push(rec);
        }
        let skewed_diag = evaluate_one_step_sndr(&skewed_records, &skewed_probs).unwrap();
        assert!(
            !skewed_diag.promotable,
            "skewed weights must fail n_eff gate: {skewed_diag:?}"
        );
        assert!(skewed_diag.n_eff < skewed_diag.n_eff_threshold);
    }

    #[test]
    fn rotting_survival_hazard_demotes_stagnant_elite() {
        let mut records = vec![
            make_cand("stagnant", 1, None, "alloc", 5.0, &[("small", 5.0)], 20),
            make_cand("fresh", 1, None, "cache", 4.8, &[("small", 4.8)], 20),
        ];
        for i in 1..=8 {
            let mut child = make_cand(
                &format!("fail-{i}"),
                1 + i,
                Some("stagnant"),
                "alloc",
                0.5,
                &[("small", 0.5)],
                20,
            );
            child.rejected = true;
            records.push(child);
        }
        let archive = NicheArchive::build(&records, "opt", Some("w1"), None, None);
        let report = allocate_parents(&archive, &records, 2, 10, 42, None);
        let p_stagnant = report.arm_probabilities["stagnant"];
        let p_fresh = report.arm_probabilities["fresh"];
        assert!(
            p_fresh > p_stagnant * 2.0,
            "fresh elite ({p_fresh:.4}) should strongly outrank stagnant elite ({p_stagnant:.4})"
        );
    }

    #[test]
    fn small_sample_k_sizing_eb_shrinkage_diff_sketch_locus_and_pareto_cap() {
        use crate::model::{DiffSketch, HunkLocus};

        // 10 mutually non-dominated candidates across distinct diff_sketch loci:
        // varying (mu_eb, diff_lines) tradeoff so all 10 are Pareto non-dominated.
        let mut records = Vec::new();
        for i in 0..10u32 {
            let mut rec = current_test_record(&format!("p-{i:02}"), &format!("p-{i:02}"));
            rec.task_id = "scale-task".to_string();
            rec.world_id = "w1".to_string();
            rec.round = i + 1;
            rec.route_family_id = None;
            rec.diff_lines = Some(5 + i * 15);
            rec.diff_sketch = Some(DiffSketch {
                patch_sha256: format!("sha-{i}"),
                hunks: vec![HunkLocus {
                    file: format!("src/mod_{i}.rs"),
                    base_start: 100,
                    base_len: 10,
                    add_len: 5 + i * 15,
                }],
                ..DiffSketch::default()
            });
            rec.evaluations[0].delta = Some(1.0 + i as f64 * 1.2);
            records.push(rec);
        }

        // Default small-sample sizing: (10 / 6).clamp(6, 12) == 6.
        let archive = NicheArchive::build(&records, "scale-task", None, None, None);
        assert_eq!(archive.k_target, 6);
        assert!(archive.elites.len() <= 6);
        assert_eq!(archive.pareto_stones.len(), MAX_PARETO_STONES);
        assert!(archive
            .elites
            .iter()
            .all(|e| e.locus_key.starts_with("src/mod_") && e.locus_key.ends_with(":b2")));

        // Verify explicit k_override and calibrated noise tau_0 clamping in [0.25, 4.0].
        let noise = crate::stats::calibrate_noise(&[-1.0, 0.0, 1.0, 0.0]).unwrap();
        let overridden = NicheArchive::build(&records, "scale-task", None, Some(4), Some(&noise));
        assert_eq!(overridden.k_target, 4);
        assert!(overridden.elites.len() <= 4);
        assert!(
            (0.25..=4.0).contains(&overridden.prior_strength),
            "tau_0={} must be clamped to [0.25, 4.0]",
            overridden.prior_strength
        );
    }
}
