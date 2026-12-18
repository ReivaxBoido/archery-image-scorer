use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::schema::{
    canonicalize_arrows, AbstainReason, ArrowResult, ScoreLabel, ScoreSummary, ScoringMode,
    ScoringResult, SCHEMA_VERSION,
};
use crate::target_face::TargetFaceSpec;

pub const DEFAULT_SHAFT_DIAMETER_MM: f64 = 5.5;
pub const MAX_WA_SHAFT_DIAMETER_MM: f64 = 9.3;
pub const DEFAULT_MIN_CONFIDENCE: f64 = 0.85;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoringConfig {
    pub shaft_diameter_mm: f64,
    pub min_confidence: f64,
    pub expected_arrows: Option<usize>,
}

impl Default for ScoringConfig {
    fn default() -> Self {
        Self {
            shaft_diameter_mm: DEFAULT_SHAFT_DIAMETER_MM,
            min_confidence: DEFAULT_MIN_CONFIDENCE,
            expected_arrows: None,
        }
    }
}

impl ScoringConfig {
    pub fn validate(&self) -> Result<(), ScorerError> {
        if !self.shaft_diameter_mm.is_finite()
            || self.shaft_diameter_mm <= 0.0
            || self.shaft_diameter_mm > MAX_WA_SHAFT_DIAMETER_MM
        {
            return Err(ScorerError::InvalidShaftDiameter(self.shaft_diameter_mm));
        }

        if !self.min_confidence.is_finite() || !(0.0..=1.0).contains(&self.min_confidence) {
            return Err(ScorerError::InvalidConfidenceThreshold(self.min_confidence));
        }

        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntryPointObservation {
    pub target_plane_xy: [f64; 2],
    pub radial_uncertainty_norm: f64,
    pub confidence: f64,
    pub upstream_abstain: Option<AbstainReason>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredObservationInput {
    pub observation: EntryPointObservation,
    pub upstream_candidates: Option<Vec<ScoreLabel>>,
}

/// Evaluates the inner and outer ring labels spanned by the shaft radius + uncertainty band.
pub fn evaluate_point_ring_bounds(
    face: &TargetFaceSpec,
    shaft_diameter_mm: f64,
    target_plane_xy: [f64; 2],
    radial_uncertainty_norm: f64,
) -> Result<(ScoreLabel, ScoreLabel), ScorerError> {
    if !shaft_diameter_mm.is_finite()
        || shaft_diameter_mm <= 0.0
        || shaft_diameter_mm > MAX_WA_SHAFT_DIAMETER_MM
    {
        return Err(ScorerError::InvalidShaftDiameter(shaft_diameter_mm));
    }
    let target_radius_mm = face.radius_mm();
    if !target_radius_mm.is_finite() || target_radius_mm <= 0.0 {
        return Err(ScorerError::InvalidTargetDiameter(face.diameter_cm));
    }
    if !target_plane_xy[0].is_finite() || !target_plane_xy[1].is_finite() {
        return Err(ScorerError::InvalidObservation(
            "target_plane_xy coordinates must be finite".to_string(),
        ));
    }
    if !radial_uncertainty_norm.is_finite() || radial_uncertainty_norm < 0.0 {
        return Err(ScorerError::InvalidObservation(format!(
            "radial_uncertainty_norm ({radial_uncertainty_norm}) must be finite and >= 0.0"
        )));
    }

    let r_shaft_norm = (shaft_diameter_mm / 2.0) / target_radius_mm;
    let r_center = target_plane_xy[0].hypot(target_plane_xy[1]);
    let r_min = (r_center - r_shaft_norm - radial_uncertainty_norm).max(0.0);
    let r_max = (r_center - r_shaft_norm + radial_uncertainty_norm).max(0.0);
    Ok((face.ring_for_radius(r_min), face.ring_for_radius(r_max)))
}

/// Evaluates localized target-plane entry points using World Archery line-cutter geometry
/// and precision-first `?` abstention rules.
pub fn score_observations(
    face: &TargetFaceSpec,
    config: &ScoringConfig,
    mode: ScoringMode,
    source_images: Vec<String>,
    observations: &[EntryPointObservation],
) -> Result<ScoringResult, ScorerError> {
    let inputs: Vec<ScoredObservationInput> = observations
        .iter()
        .cloned()
        .map(|observation| ScoredObservationInput {
            observation,
            upstream_candidates: None,
        })
        .collect();
    score_observation_inputs(face, config, mode, source_images, &inputs)
}

/// Evaluates localized target-plane entry points while preserving optional upstream candidate scores
/// for uncertain (`?`) observations (e.g., `multi_angle_conflict`).
pub fn score_observation_inputs(
    face: &TargetFaceSpec,
    config: &ScoringConfig,
    mode: ScoringMode,
    source_images: Vec<String>,
    inputs: &[ScoredObservationInput],
) -> Result<ScoringResult, ScorerError> {
    config.validate()?;

    let target_radius_mm = face.radius_mm();
    if !target_radius_mm.is_finite() || target_radius_mm <= 0.0 {
        return Err(ScorerError::InvalidTargetDiameter(face.diameter_cm));
    }

    let r_shaft_norm = (config.shaft_diameter_mm / 2.0) / target_radius_mm;
    let mut arrows = Vec::with_capacity(
        config
            .expected_arrows
            .map_or(inputs.len(), |n| n.max(inputs.len())),
    );

    for input in inputs {
        validate_observation(&input.observation)?;
        arrows.push(evaluate_single_observation(
            face,
            config.min_confidence,
            r_shaft_norm,
            &input.observation,
            input.upstream_candidates.as_deref(),
        ));
    }

    let detected_count = inputs.len();
    let mut warnings = Vec::new();

    if let Some(expected) = config.expected_arrows {
        if detected_count < expected {
            let missing = expected - detected_count;
            for _ in 0..missing {
                arrows.push(ArrowResult {
                    id: 0,
                    score: ScoreLabel::Uncertain,
                    points: None,
                    is_x: false,
                    confidence: 0.0,
                    target_plane_xy: None,
                    abstain_reason: Some(AbstainReason::MissingExpectedArrow),
                    candidate_scores: None,
                });
            }
            warnings.push(format!(
                "detected {detected_count} arrows, expected {expected}; added {missing} missing_expected_arrow '?' entries"
            ));
        } else if detected_count > expected {
            warnings.push(format!(
                "detected {detected_count} arrows, exceeding expected {expected}; all detections preserved"
            ));
        }
    }

    canonicalize_arrows(&mut arrows);
    let summary = compute_summary(detected_count, &arrows);

    Ok(ScoringResult {
        schema_version: SCHEMA_VERSION.to_string(),
        mode,
        target_face: face.kind,
        source_images,
        expected_arrows: config.expected_arrows,
        arrows,
        summary,
        warnings,
    })
}

fn validate_observation(obs: &EntryPointObservation) -> Result<(), ScorerError> {
    let [x, y] = obs.target_plane_xy;
    if !x.is_finite() || !y.is_finite() {
        return Err(ScorerError::InvalidObservation(
            "target_plane_xy coordinates must be finite".to_string(),
        ));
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

fn evaluate_single_observation(
    face: &TargetFaceSpec,
    min_confidence: f64,
    r_shaft_norm: f64,
    obs: &EntryPointObservation,
    upstream_candidates: Option<&[ScoreLabel]>,
) -> ArrowResult {
    if let Some(reason) = obs.upstream_abstain {
        return ArrowResult {
            id: 0,
            score: ScoreLabel::Uncertain,
            points: None,
            is_x: false,
            confidence: obs.confidence,
            target_plane_xy: Some(obs.target_plane_xy),
            abstain_reason: Some(reason),
            candidate_scores: upstream_candidates.map(<[ScoreLabel]>::to_vec),
        };
    }

    if obs.confidence < min_confidence {
        return ArrowResult {
            id: 0,
            score: ScoreLabel::Uncertain,
            points: None,
            is_x: false,
            confidence: obs.confidence,
            target_plane_xy: Some(obs.target_plane_xy),
            abstain_reason: Some(AbstainReason::LowDetectionConfidence),
            candidate_scores: None,
        };
    }

    let [x, y] = obs.target_plane_xy;
    let r_center = x.hypot(y);
    let r_min = (r_center - r_shaft_norm - obs.radial_uncertainty_norm).max(0.0);
    let r_max = (r_center - r_shaft_norm + obs.radial_uncertainty_norm).max(0.0);

    let inner_label = face.ring_for_radius(r_min);
    let outer_label = face.ring_for_radius(r_max);

    if inner_label == outer_label {
        ArrowResult {
            id: 0,
            score: inner_label,
            points: inner_label.points(),
            is_x: inner_label.is_x(),
            confidence: obs.confidence,
            target_plane_xy: Some(obs.target_plane_xy),
            abstain_reason: None,
            candidate_scores: None,
        }
    } else {
        let candidates = face.rings_between(inner_label, outer_label);
        ArrowResult {
            id: 0,
            score: ScoreLabel::Uncertain,
            points: None,
            is_x: false,
            confidence: obs.confidence,
            target_plane_xy: Some(obs.target_plane_xy),
            abstain_reason: Some(AbstainReason::AmbiguousLineCutter),
            candidate_scores: Some(candidates),
        }
    }
}

fn compute_summary(detected_count: usize, arrows: &[ArrowResult]) -> ScoreSummary {
    let mut confirmed_count = 0usize;
    let mut uncertain_count = 0usize;
    let mut confirmed_total = 0u32;
    let mut min_possible_total = 0u32;
    let mut max_possible_total = 0u32;
    let mut x_count = 0usize;
    let mut ten_count = 0usize;

    for arrow in arrows {
        match arrow.points {
            Some(pts) => {
                confirmed_count += 1;
                confirmed_total += u32::from(pts);
                min_possible_total += u32::from(pts);
                max_possible_total += u32::from(pts);
                if arrow.is_x {
                    x_count += 1;
                }
                if pts == 10 {
                    ten_count += 1;
                }
            }
            None => {
                uncertain_count += 1;
                let (c_min, c_max) = arrow
                    .candidate_scores
                    .as_deref()
                    .and_then(candidate_point_bounds)
                    .unwrap_or((0, 10));
                min_possible_total += u32::from(c_min);
                max_possible_total += u32::from(c_max);
            }
        }
    }

    ScoreSummary {
        detected_count,
        confirmed_count,
        uncertain_count,
        confirmed_total,
        min_possible_total,
        max_possible_total,
        x_count,
        ten_count,
    }
}

fn candidate_point_bounds(candidates: &[ScoreLabel]) -> Option<(u8, u8)> {
    let mut min_pts: Option<u8> = None;
    let mut max_pts: Option<u8> = None;

    for label in candidates {
        if let Some(pts) = label.points() {
            min_pts = Some(min_pts.map_or(pts, |m| m.min(pts)));
            max_pts = Some(max_pts.map_or(pts, |m| m.max(pts)));
        }
    }

    min_pts.zip(max_pts)
}
