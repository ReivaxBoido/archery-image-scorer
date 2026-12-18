use std::cmp::Ordering;
use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::schema::{AbstainReason, ScoreLabel, ScoringMode, ScoringResult};
use crate::scoring::{
    evaluate_point_ring_bounds, score_observation_inputs, EntryPointObservation,
    ScoredObservationInput, ScoringConfig,
};
use crate::target_face::TargetFaceSpec;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiAngleConfig {
    pub association_radius_norm: f64,
    pub min_ray_intersection_angle_deg: f64,
    pub max_ray_extension_norm: f64,
    pub max_entry_disagreement_norm: f64,
    pub min_fused_uncertainty_norm: f64,
    pub ray_triangulation_uncertainty_norm: f64,
    pub require_cross_view_support: bool,
}

impl Default for MultiAngleConfig {
    fn default() -> Self {
        Self {
            association_radius_norm: 0.045,
            min_ray_intersection_angle_deg: 12.0,
            max_ray_extension_norm: 0.12,
            max_entry_disagreement_norm: 0.030,
            min_fused_uncertainty_norm: 0.003,
            ray_triangulation_uncertainty_norm: 0.005,
            require_cross_view_support: true,
        }
    }
}

impl MultiAngleConfig {
    pub fn validate(&self) -> Result<(), ScorerError> {
        let checks = [
            ("association_radius_norm", self.association_radius_norm),
            ("max_ray_extension_norm", self.max_ray_extension_norm),
            (
                "max_entry_disagreement_norm",
                self.max_entry_disagreement_norm,
            ),
            (
                "min_fused_uncertainty_norm",
                self.min_fused_uncertainty_norm,
            ),
            (
                "ray_triangulation_uncertainty_norm",
                self.ray_triangulation_uncertainty_norm,
            ),
        ];
        for (name, val) in checks {
            if !val.is_finite() || val <= 0.0 {
                return Err(ScorerError::InvalidObservation(format!(
                    "{name} ({val}) must be finite and > 0.0"
                )));
            }
        }
        if !self.min_ray_intersection_angle_deg.is_finite()
            || self.min_ray_intersection_angle_deg <= 0.0
            || self.min_ray_intersection_angle_deg >= 90.0
        {
            return Err(ScorerError::InvalidObservation(format!(
                "min_ray_intersection_angle_deg ({}) must be within (0.0, 90.0)",
                self.min_ray_intersection_angle_deg
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewArrowObservation {
    pub view_index: usize,
    pub entry_xy_norm: [f64; 2],
    pub tail_xy_norm: Option<[f64; 2]>,
    pub radial_uncertainty_norm: f64,
    pub confidence: f64,
    pub upstream_abstain: Option<AbstainReason>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewObservationSet {
    pub source_image: String,
    pub severe_target_distortion: bool,
    pub warnings: Vec<String>,
    pub observations: Vec<ViewArrowObservation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedArrowDetail {
    pub view_indices: Vec<usize>,
    pub fused_entry_xy_norm: [f64; 2],
    pub radial_uncertainty_norm: f64,
    pub confidence: f64,
    pub ray_intersection_xy_norm: Option<[f64; 2]>,
    pub abstain_reason: Option<AbstainReason>,
    pub candidate_scores: Option<Vec<ScoreLabel>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultiAngleFusionOutput {
    pub result: ScoringResult,
    pub fused_arrows: Vec<FusedArrowDetail>,
}

#[derive(Clone, Copy)]
struct IndexedObs<'a> {
    obs: &'a ViewArrowObservation,
    view_idx: usize,
}

#[derive(Clone, Copy)]
struct Edge {
    i: usize,
    j: usize,
    cost: f64,
}

#[derive(Clone, Copy)]
struct EvaluatedCluster {
    detail_xy: [f64; 2],
    radial_uncertainty_norm: f64,
    confidence: f64,
    abstain_reason: Option<AbstainReason>,
    missing_flag: bool,
}

pub fn fuse_multi_angle_observations(
    face: &TargetFaceSpec,
    scoring_cfg: &ScoringConfig,
    multi_cfg: &MultiAngleConfig,
    views: &[ViewObservationSet],
) -> Result<MultiAngleFusionOutput, ScorerError> {
    if views.len() < 2 {
        return Err(ScorerError::InsufficientMultiAngleViews(views.len()));
    }
    scoring_cfg.validate()?;
    multi_cfg.validate()?;

    let mut all_obs: Vec<IndexedObs<'_>> = Vec::new();
    let mut distorted_sources: BTreeSet<String> = BTreeSet::new();
    let mut clean_view_exists = false;
    let mut warnings_set: BTreeSet<String> = BTreeSet::new();

    for (v_idx, view) in views.iter().enumerate() {
        if view.severe_target_distortion {
            distorted_sources.insert(view.source_image.clone());
        } else {
            clean_view_exists = true;
        }
        for w in &view.warnings {
            warnings_set.insert(format!("[{}] {w}", view.source_image));
        }
        for obs in &view.observations {
            validate_view_obs(obs)?;
            all_obs.push(IndexedObs {
                obs,
                view_idx: v_idx,
            });
        }
    }

    if clean_view_exists {
        for src in &distorted_sources {
            warnings_set.insert(format!(
                "excluded severely distorted view '{src}' from multi-angle fusion"
            ));
        }
    }

    let clusters = build_cross_view_clusters(&all_obs, scoring_cfg, multi_cfg);
    let mut inputs: Vec<ScoredObservationInput> = Vec::with_capacity(clusters.len());
    let mut details: Vec<FusedArrowDetail> = Vec::with_capacity(clusters.len());

    for cluster in clusters {
        let mut members: Vec<IndexedObs<'_>> =
            cluster.into_iter().map(|idx| all_obs[idx]).collect();
        members.sort_by(|a, b| compare_obs_coord(a.obs, b.obs));

        let (input, detail) = fuse_single_cluster(
            &members,
            views,
            face,
            scoring_cfg,
            multi_cfg,
            &mut warnings_set,
        )?;
        inputs.push(input);
        details.push(detail);
    }

    // Sort inputs & details canonically together so detail indices track ScoringResult.arrows
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| compare_fused_canonical(&details[a], &details[b], face));

    let ordered_inputs: Vec<ScoredObservationInput> =
        order.iter().map(|&idx| inputs[idx].clone()).collect();
    let ordered_details: Vec<FusedArrowDetail> =
        order.iter().map(|&idx| details[idx].clone()).collect();

    let source_images: Vec<String> = views.iter().map(|v| v.source_image.clone()).collect();
    let mut result = score_observation_inputs(
        face,
        scoring_cfg,
        ScoringMode::MultiAngle,
        source_images,
        &ordered_inputs,
    )?;

    for w in warnings_set {
        if !result.warnings.contains(&w) {
            result.warnings.push(w);
        }
    }
    result.warnings.sort();

    Ok(MultiAngleFusionOutput {
        result,
        fused_arrows: ordered_details,
    })
}

fn validate_view_obs(obs: &ViewArrowObservation) -> Result<(), ScorerError> {
    if !obs.entry_xy_norm[0].is_finite() || !obs.entry_xy_norm[1].is_finite() {
        return Err(ScorerError::InvalidObservation(
            "entry_xy_norm must be finite".to_string(),
        ));
    }
    if let Some(tail) = obs.tail_xy_norm {
        if !tail[0].is_finite() || !tail[1].is_finite() {
            return Err(ScorerError::InvalidObservation(
                "tail_xy_norm must be finite".to_string(),
            ));
        }
    }
    if !obs.radial_uncertainty_norm.is_finite() || obs.radial_uncertainty_norm < 0.0 {
        return Err(ScorerError::InvalidObservation(format!(
            "radial_uncertainty_norm ({}) must be finite and >= 0.0",
            obs.radial_uncertainty_norm
        )));
    }
    if !obs.confidence.is_finite() || !(0.0..=1.0).contains(&obs.confidence) {
        return Err(ScorerError::InvalidObservation(format!(
            "confidence ({}) must be finite and within [0.0, 1.0]",
            obs.confidence
        )));
    }
    Ok(())
}

fn build_cross_view_clusters(
    all_obs: &[IndexedObs<'_>],
    scoring_cfg: &ScoringConfig,
    multi_cfg: &MultiAngleConfig,
) -> Vec<Vec<usize>> {
    let n = all_obs.len();
    if n == 0 {
        return Vec::new();
    }

    let mut edges: Vec<Edge> = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            if all_obs[i].view_idx == all_obs[j].view_idx {
                continue;
            }
            if let Some(cost) = association_cost(&all_obs[i], &all_obs[j], scoring_cfg, multi_cfg) {
                edges.push(Edge { i, j, cost });
            }
        }
    }

    // Sort strictly by geometry/coordinates (NEVER by view_idx) for permutation invariance
    edges.sort_by(|ea, eb| {
        ea.cost.total_cmp(&eb.cost).then_with(|| {
            let (min_a, max_a) = canonical_edge_pair(all_obs[ea.i].obs, all_obs[ea.j].obs);
            let (min_b, max_b) = canonical_edge_pair(all_obs[eb.i].obs, all_obs[eb.j].obs);
            compare_obs_coord(min_a, min_b).then_with(|| compare_obs_coord(max_a, max_b))
        })
    });

    let mut parent: Vec<usize> = (0..n).collect();
    let mut component_views: Vec<BTreeSet<usize>> = all_obs
        .iter()
        .map(|item| {
            let mut s = BTreeSet::new();
            s.insert(item.view_idx);
            s
        })
        .collect();

    for e in edges {
        let ri = find_root(&mut parent, e.i);
        let rj = find_root(&mut parent, e.j);
        if ri == rj {
            continue;
        }
        // Maintain 1-to-1 per-view uniqueness within each cluster
        if !component_views[ri].is_disjoint(&component_views[rj]) {
            continue;
        }
        let merged_views: BTreeSet<usize> = component_views[ri]
            .union(&component_views[rj])
            .copied()
            .collect();
        parent[rj] = ri;
        component_views[ri] = merged_views;
    }

    let mut buckets: Vec<(usize, Vec<usize>)> = Vec::new();
    for idx in 0..n {
        let root = find_root(&mut parent, idx);
        if let Some((_, list)) = buckets.iter_mut().find(|(r, _)| *r == root) {
            list.push(idx);
        } else {
            buckets.push((root, vec![idx]));
        }
    }

    buckets.into_iter().map(|(_, list)| list).collect()
}

fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

fn association_cost(
    a: &IndexedObs<'_>,
    b: &IndexedObs<'_>,
    scoring_cfg: &ScoringConfig,
    multi_cfg: &MultiAngleConfig,
) -> Option<f64> {
    let d_entry = dist2(a.obs.entry_xy_norm, b.obs.entry_xy_norm);
    if d_entry <= multi_cfg.association_radius_norm {
        return Some(d_entry);
    }

    let ray_thresh = multi_cfg.association_radius_norm * 0.6;
    let a_clear = is_clear_obs(a.obs, scoring_cfg.min_confidence);
    let b_clear = is_clear_obs(b.obs, scoring_cfg.min_confidence);

    if a_clear != b_clear {
        let (clear_obs, abstained_obs) = if a_clear {
            (a.obs, b.obs)
        } else {
            (b.obs, a.obs)
        };
        if let Some(d_ray) = point_to_forward_ray_dist(
            clear_obs.entry_xy_norm,
            abstained_obs,
            -multi_cfg.association_radius_norm,
            multi_cfg.max_ray_extension_norm,
        ) {
            if d_ray <= ray_thresh {
                return Some(d_ray * 1.15);
            }
        }
    }

    None
}

fn point_to_forward_ray_dist(
    point: [f64; 2],
    ray_obs: &ViewArrowObservation,
    min_t: f64,
    max_t: f64,
) -> Option<f64> {
    let tail = ray_obs.tail_xy_norm?;
    let dx = ray_obs.entry_xy_norm[0] - tail[0];
    let dy = ray_obs.entry_xy_norm[1] - tail[1];
    let len = dx.hypot(dy);
    if len < 1e-4 {
        return None;
    }
    let ux = dx / len;
    let uy = dy / len;
    let px = point[0] - ray_obs.entry_xy_norm[0];
    let py = point[1] - ray_obs.entry_xy_norm[1];
    let proj = px * ux + py * uy;
    if proj < min_t || proj > max_t {
        return None;
    }
    let perp = (-px * uy + py * ux).abs();
    Some(perp)
}

fn is_clear_obs(obs: &ViewArrowObservation, min_confidence: f64) -> bool {
    obs.upstream_abstain.is_none() && obs.confidence >= min_confidence
}

fn fuse_single_cluster(
    members: &[IndexedObs<'_>],
    views: &[ViewObservationSet],
    face: &TargetFaceSpec,
    scoring_cfg: &ScoringConfig,
    multi_cfg: &MultiAngleConfig,
    warnings: &mut BTreeSet<String>,
) -> Result<(ScoredObservationInput, FusedArrowDetail), ScorerError> {
    let mut view_indices: Vec<usize> = members.iter().map(|m| m.view_idx).collect();
    view_indices.sort_unstable();

    let non_distorted: Vec<IndexedObs<'_>> = members
        .iter()
        .copied()
        .filter(|m| !views[m.view_idx].severe_target_distortion)
        .collect();

    if non_distorted.is_empty() {
        let mean_xy = canonical_mean(members);
        let unc = members
            .iter()
            .map(|m| m.obs.radial_uncertainty_norm)
            .fold(0.0_f64, f64::max);
        let conf = members
            .iter()
            .map(|m| m.obs.confidence)
            .fold(0.0_f64, f64::max);
        return Ok(build_abstained_pair(
            view_indices,
            mean_xy,
            unc,
            conf,
            None,
            AbstainReason::SevereTargetDistortion,
            None,
        ));
    }

    if multi_cfg.require_cross_view_support && non_distorted.len() < 2 {
        let single = non_distorted[0].obs;
        let reason = single
            .upstream_abstain
            .unwrap_or(AbstainReason::LowDetectionConfidence);
        warnings.insert("single-view detection lacks cross-view support".to_string());
        return Ok(build_abstained_pair(
            view_indices,
            single.entry_xy_norm,
            single.radial_uncertainty_norm,
            single.confidence,
            None,
            reason,
            None,
        ));
    }

    let clear: Vec<IndexedObs<'_>> = non_distorted
        .iter()
        .copied()
        .filter(|m| is_clear_obs(m.obs, scoring_cfg.min_confidence))
        .collect();

    if clear.is_empty() {
        let mean_xy = canonical_mean(&non_distorted);
        let unc = non_distorted
            .iter()
            .map(|m| m.obs.radial_uncertainty_norm)
            .fold(0.0_f64, f64::max);
        let conf = non_distorted
            .iter()
            .map(|m| m.obs.confidence)
            .fold(0.0_f64, f64::max);
        let reason = if non_distorted
            .iter()
            .any(|m| m.obs.upstream_abstain == Some(AbstainReason::OccludedEntryPoint))
        {
            AbstainReason::OccludedEntryPoint
        } else {
            non_distorted
                .iter()
                .filter_map(|m| m.obs.upstream_abstain)
                .min()
                .unwrap_or(AbstainReason::LowDetectionConfidence)
        };
        return Ok(build_abstained_pair(
            view_indices,
            mean_xy,
            unc,
            conf,
            None,
            reason,
            None,
        ));
    }

    let (p_mean, sigma_stat) = inverse_variance_mean(&clear);
    let ray_xy = triangulate_cluster_rays(&non_distorted, p_mean, &clear, multi_cfg);

    let (fused_xy, sigma_combined) = if let Some(rx) = ray_xy {
        let w_mean = 1.0 / (sigma_stat * sigma_stat).max(1e-8);
        let w_ray = 1.0
            / (multi_cfg.ray_triangulation_uncertainty_norm
                * multi_cfg.ray_triangulation_uncertainty_norm)
                .max(1e-8);
        let w_sum = w_mean + w_ray;
        (
            [
                (w_mean * p_mean[0] + w_ray * rx[0]) / w_sum,
                (w_mean * p_mean[1] + w_ray * rx[1]) / w_sum,
            ],
            (1.0 / w_sum).sqrt(),
        )
    } else {
        (p_mean, sigma_stat)
    };

    let spread = clear
        .iter()
        .map(|c| dist2(c.obs.entry_xy_norm, fused_xy))
        .fold(0.0_f64, f64::max);

    let mut max_pair_dist = 0.0_f64;
    for a in 0..clear.len() {
        for b in (a + 1)..clear.len() {
            max_pair_dist = max_pair_dist.max(dist2(
                clear[a].obs.entry_xy_norm,
                clear[b].obs.entry_xy_norm,
            ));
        }
    }

    let mut bounds = Vec::with_capacity(clear.len());
    for c in &clear {
        bounds.push(evaluate_point_ring_bounds(
            face,
            scoring_cfg.shaft_diameter_mm,
            c.obs.entry_xy_norm,
            c.obs.radial_uncertainty_norm,
        )?);
    }

    let has_disjoint_rings = has_disjoint_ring_intervals(&bounds);
    let max_conf = clear
        .iter()
        .map(|c| c.obs.confidence)
        .fold(0.0_f64, f64::max);

    if max_pair_dist > multi_cfg.max_entry_disagreement_norm
        || spread > multi_cfg.max_entry_disagreement_norm
        || has_disjoint_rings
    {
        let mut innermost = bounds[0].0;
        let mut outermost = bounds[0].1;
        for &(lo, hi) in &bounds {
            if lo < innermost {
                innermost = lo;
            }
            if hi > outermost {
                outermost = hi;
            }
        }
        let candidates = face.rings_between(innermost, outermost);
        let conflict_unc = sigma_combined
            .hypot(spread)
            .max(multi_cfg.min_fused_uncertainty_norm);
        return Ok(build_abstained_pair(
            view_indices,
            fused_xy,
            conflict_unc,
            max_conf,
            ray_xy,
            AbstainReason::MultiAngleConflict,
            Some(candidates),
        ));
    }

    let fused_unc = sigma_combined
        .hypot(spread)
        .max(multi_cfg.min_fused_uncertainty_norm);

    let input = ScoredObservationInput {
        observation: EntryPointObservation {
            target_plane_xy: fused_xy,
            radial_uncertainty_norm: fused_unc,
            confidence: max_conf,
            upstream_abstain: None,
        },
        upstream_candidates: None,
    };
    let detail = FusedArrowDetail {
        view_indices,
        fused_entry_xy_norm: fused_xy,
        radial_uncertainty_norm: fused_unc,
        confidence: max_conf,
        ray_intersection_xy_norm: ray_xy,
        abstain_reason: None,
        candidate_scores: None,
    };
    Ok((input, detail))
}

fn has_disjoint_ring_intervals(bounds: &[(ScoreLabel, ScoreLabel)]) -> bool {
    for a in 0..bounds.len() {
        for b in (a + 1)..bounds.len() {
            let (in_a, out_a) = bounds[a];
            let (in_b, out_b) = bounds[b];
            // ScoreLabel enum order is descending (X < Ten < ... < Miss)
            if out_a < in_b || out_b < in_a {
                return true;
            }
        }
    }
    false
}

fn inverse_variance_mean(clear: &[IndexedObs<'_>]) -> ([f64; 2], f64) {
    let mut w_sum = 0.0_f64;
    let mut wx_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    for item in clear {
        let var = (item.obs.radial_uncertainty_norm * item.obs.radial_uncertainty_norm).max(1e-8);
        let w = 1.0 / var;
        w_sum += w;
        wx_sum += w * item.obs.entry_xy_norm[0];
        wy_sum += w * item.obs.entry_xy_norm[1];
    }
    ([wx_sum / w_sum, wy_sum / w_sum], (1.0 / w_sum).sqrt())
}

fn triangulate_cluster_rays(
    non_distorted: &[IndexedObs<'_>],
    p_mean: [f64; 2],
    clear: &[IndexedObs<'_>],
    multi_cfg: &MultiAngleConfig,
) -> Option<[f64; 2]> {
    let sin_min = multi_cfg.min_ray_intersection_angle_deg.to_radians().sin();
    let rays: Vec<([f64; 2], [f64; 2])> = non_distorted
        .iter()
        .filter_map(|item| {
            let tail = item.obs.tail_xy_norm?;
            let dx = item.obs.entry_xy_norm[0] - tail[0];
            let dy = item.obs.entry_xy_norm[1] - tail[1];
            let len = dx.hypot(dy);
            if len < 1e-4 {
                return None;
            }
            Some((item.obs.entry_xy_norm, [dx / len, dy / len]))
        })
        .collect();

    if rays.len() < 2 {
        return None;
    }

    let mut w_sum = 0.0_f64;
    let mut wx_sum = 0.0_f64;
    let mut wy_sum = 0.0_f64;
    for a in 0..rays.len() {
        for b in (a + 1)..rays.len() {
            let (pa, da) = rays[a];
            let (pb, db) = rays[b];
            let det = da[0] * db[1] - da[1] * db[0];
            if det.abs() < sin_min {
                continue;
            }
            let rx = pb[0] - pa[0];
            let ry = pb[1] - pa[1];
            let ta = (rx * db[1] - ry * db[0]) / det;
            let tb = (rx * da[1] - ry * da[0]) / det;
            if ta < -0.04
                || ta > multi_cfg.max_ray_extension_norm
                || tb < -0.04
                || tb > multi_cfg.max_ray_extension_norm
            {
                continue;
            }
            let px = pa[0] + ta * da[0];
            let py = pa[1] + ta * da[1];
            if dist2([px, py], p_mean) > multi_cfg.max_entry_disagreement_norm {
                continue;
            }
            let w = det * det;
            w_sum += w;
            wx_sum += w * px;
            wy_sum += w * py;
        }
    }

    if w_sum <= 0.0 {
        return None;
    }
    let ray_xy = [wx_sum / w_sum, wy_sum / w_sum];
    let consistent = clear
        .iter()
        .all(|c| dist2(c.obs.entry_xy_norm, ray_xy) <= multi_cfg.max_entry_disagreement_norm);
    if consistent {
        Some(ray_xy)
    } else {
        None
    }
}

fn build_abstained_pair(
    view_indices: Vec<usize>,
    entry_xy: [f64; 2],
    radial_uncertainty_norm: f64,
    confidence: f64,
    ray_intersection_xy_norm: Option<[f64; 2]>,
    reason: AbstainReason,
    candidate_scores: Option<Vec<ScoreLabel>>,
) -> (ScoredObservationInput, FusedArrowDetail) {
    let input = ScoredObservationInput {
        observation: EntryPointObservation {
            target_plane_xy: entry_xy,
            radial_uncertainty_norm,
            confidence,
            upstream_abstain: Some(reason),
        },
        upstream_candidates: candidate_scores.clone(),
    };
    let detail = FusedArrowDetail {
        view_indices,
        fused_entry_xy_norm: entry_xy,
        radial_uncertainty_norm,
        confidence,
        ray_intersection_xy_norm,
        abstain_reason: Some(reason),
        candidate_scores,
    };
    (input, detail)
}

fn canonical_mean(items: &[IndexedObs<'_>]) -> [f64; 2] {
    let n = items.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    for item in items {
        sx += item.obs.entry_xy_norm[0];
        sy += item.obs.entry_xy_norm[1];
    }
    [sx / n, sy / n]
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn canonical_edge_pair<'a>(
    a: &'a ViewArrowObservation,
    b: &'a ViewArrowObservation,
) -> (&'a ViewArrowObservation, &'a ViewArrowObservation) {
    if compare_obs_coord(a, b) != Ordering::Greater {
        (a, b)
    } else {
        (b, a)
    }
}

fn compare_obs_coord(a: &ViewArrowObservation, b: &ViewArrowObservation) -> Ordering {
    let ra = a.entry_xy_norm[0].hypot(a.entry_xy_norm[1]);
    let rb = b.entry_xy_norm[0].hypot(b.entry_xy_norm[1]);
    ra.total_cmp(&rb)
        .then_with(|| a.entry_xy_norm[0].total_cmp(&b.entry_xy_norm[0]))
        .then_with(|| a.entry_xy_norm[1].total_cmp(&b.entry_xy_norm[1]))
        .then_with(|| {
            let ta = a.tail_xy_norm.map_or(f64::INFINITY, |p| p[0]);
            let tb = b.tail_xy_norm.map_or(f64::INFINITY, |p| p[0]);
            ta.total_cmp(&tb)
        })
        .then_with(|| {
            let ta = a.tail_xy_norm.map_or(f64::INFINITY, |p| p[1]);
            let tb = b.tail_xy_norm.map_or(f64::INFINITY, |p| p[1]);
            ta.total_cmp(&tb)
        })
        .then_with(|| a.abstain_reason_ord().cmp(&b.abstain_reason_ord()))
        .then_with(|| b.confidence.total_cmp(&a.confidence))
}

trait AbstainOrdExt {
    fn abstain_reason_ord(&self) -> Option<AbstainReason>;
}

impl AbstainOrdExt for ViewArrowObservation {
    fn abstain_reason_ord(&self) -> Option<AbstainReason> {
        self.upstream_abstain
    }
}

fn compare_fused_canonical(
    a: &FusedArrowDetail,
    b: &FusedArrowDetail,
    face: &TargetFaceSpec,
) -> Ordering {
    let score_a = if a.abstain_reason.is_some() {
        ScoreLabel::Uncertain
    } else {
        face.ring_for_radius(a.fused_entry_xy_norm[0].hypot(a.fused_entry_xy_norm[1]))
    };
    let score_b = if b.abstain_reason.is_some() {
        ScoreLabel::Uncertain
    } else {
        face.ring_for_radius(b.fused_entry_xy_norm[0].hypot(b.fused_entry_xy_norm[1]))
    };

    let eval_a = EvaluatedCluster {
        detail_xy: a.fused_entry_xy_norm,
        radial_uncertainty_norm: a.radial_uncertainty_norm,
        confidence: a.confidence,
        abstain_reason: a.abstain_reason,
        missing_flag: matches!(a.abstain_reason, Some(AbstainReason::MissingExpectedArrow)),
    };
    let eval_b = EvaluatedCluster {
        detail_xy: b.fused_entry_xy_norm,
        radial_uncertainty_norm: b.radial_uncertainty_norm,
        confidence: b.confidence,
        abstain_reason: b.abstain_reason,
        missing_flag: matches!(b.abstain_reason, Some(AbstainReason::MissingExpectedArrow)),
    };

    eval_a
        .missing_flag
        .cmp(&eval_b.missing_flag)
        .then_with(|| {
            if score_a == ScoreLabel::Uncertain && score_b == ScoreLabel::Uncertain {
                Ordering::Equal
            } else {
                score_a.cmp(&score_b)
            }
        })
        .then_with(|| {
            let ra = eval_a.detail_xy[0] * eval_a.detail_xy[0]
                + eval_a.detail_xy[1] * eval_a.detail_xy[1];
            let rb = eval_b.detail_xy[0] * eval_b.detail_xy[0]
                + eval_b.detail_xy[1] * eval_b.detail_xy[1];
            ra.total_cmp(&rb)
        })
        .then_with(|| eval_a.detail_xy[0].total_cmp(&eval_b.detail_xy[0]))
        .then_with(|| eval_a.detail_xy[1].total_cmp(&eval_b.detail_xy[1]))
        .then_with(|| eval_a.abstain_reason.cmp(&eval_b.abstain_reason))
        .then_with(|| {
            eval_a
                .radial_uncertainty_norm
                .total_cmp(&eval_b.radial_uncertainty_norm)
        })
        .then_with(|| eval_b.confidence.total_cmp(&eval_a.confidence))
}
