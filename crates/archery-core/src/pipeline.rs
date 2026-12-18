use image::RgbImage;

use crate::arrow_detect::{ArrowDetectConfig, ArrowDetector, DetectedArrow};
use crate::error::ScorerError;
use crate::geometry::rectify_image;
use crate::multi_angle::{
    fuse_multi_angle_observations, FusedArrowDetail, MultiAngleConfig, ViewArrowObservation,
    ViewObservationSet,
};
use crate::schema::{AbstainReason, ScoringMode, ScoringResult};
use crate::scoring::{score_observations, EntryPointObservation, ScoringConfig};
use crate::target_detect::{
    detect_target_geometry, TargetDetectConfig, TargetGeometryReport, CANONICAL_RECTIFIED_SIZE,
    CANONICAL_RING1_RADIUS_PX,
};
use crate::target_face::TargetFaceSpec;

#[derive(Debug, Clone)]
pub struct ScoredImageArtifacts {
    pub result: ScoringResult,
    pub geometry: TargetGeometryReport,
    pub detected_arrows: Vec<DetectedArrow>,
    pub rectified: RgbImage,
}

#[allow(clippy::too_many_arguments)]
pub fn score_image<D: ArrowDetector>(
    image: &RgbImage,
    face: &TargetFaceSpec,
    scoring_cfg: &ScoringConfig,
    target_cfg: &TargetDetectConfig,
    arrow_cfg: &ArrowDetectConfig,
    detector: &D,
    mode: ScoringMode,
    source_images: Vec<String>,
) -> Result<ScoredImageArtifacts, ScorerError> {
    scoring_cfg.validate()?;

    let geometry = detect_target_geometry(image, face, target_cfg)?;
    let rectified = rectify_image(
        image,
        &geometry.homography,
        CANONICAL_RECTIFIED_SIZE,
        CANONICAL_RING1_RADIUS_PX,
    );
    let detected_arrows = detector.detect_arrows(&rectified, &geometry, arrow_cfg)?;

    let observations: Vec<EntryPointObservation> = detected_arrows
        .iter()
        .map(|a| {
            let radial_uncertainty_norm = geometry
                .homography_uncertainty_norm
                .hypot(a.tip_uncertainty_norm);
            let upstream_abstain = if geometry.severe_target_distortion {
                Some(AbstainReason::SevereTargetDistortion)
            } else {
                a.abstain_reason
            };
            EntryPointObservation {
                target_plane_xy: a.entry_xy_norm,
                radial_uncertainty_norm,
                confidence: a.confidence,
                upstream_abstain,
            }
        })
        .collect();

    let mut result = score_observations(face, scoring_cfg, mode, source_images, &observations)?;
    for w in &geometry.warnings {
        if !result.warnings.contains(w) {
            result.warnings.push(w.clone());
        }
    }
    result.warnings.sort();

    Ok(ScoredImageArtifacts {
        result,
        geometry,
        detected_arrows,
        rectified,
    })
}

pub fn score_batch<D: ArrowDetector>(
    images: &[(&RgbImage, String)],
    face: &TargetFaceSpec,
    scoring_cfg: &ScoringConfig,
    target_cfg: &TargetDetectConfig,
    arrow_cfg: &ArrowDetectConfig,
    detector: &D,
) -> Result<Vec<ScoredImageArtifacts>, ScorerError> {
    let mut out = Vec::with_capacity(images.len());
    for (img, name) in images {
        out.push(score_image(
            img,
            face,
            scoring_cfg,
            target_cfg,
            arrow_cfg,
            detector,
            ScoringMode::Batch,
            vec![name.clone()],
        )?);
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct MultiAngleArtifacts {
    pub result: ScoringResult,
    pub views: Vec<ScoredImageArtifacts>,
    pub fused_arrows: Vec<FusedArrowDetail>,
}

#[allow(clippy::too_many_arguments)]
pub fn score_multi_angle<D: ArrowDetector>(
    images: &[(&RgbImage, String)],
    face: &TargetFaceSpec,
    scoring_cfg: &ScoringConfig,
    target_cfg: &TargetDetectConfig,
    arrow_cfg: &ArrowDetectConfig,
    multi_cfg: &MultiAngleConfig,
    detector: &D,
) -> Result<MultiAngleArtifacts, ScorerError> {
    if images.len() < 2 {
        return Err(ScorerError::InsufficientMultiAngleViews(images.len()));
    }
    scoring_cfg.validate()?;
    multi_cfg.validate()?;

    let per_view_cfg = ScoringConfig {
        shaft_diameter_mm: scoring_cfg.shaft_diameter_mm,
        min_confidence: scoring_cfg.min_confidence,
        expected_arrows: None,
    };

    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let mut views_artifacts = Vec::with_capacity(images.len());
    let mut view_sets = Vec::with_capacity(images.len());

    for (v_idx, (img, name)) in images.iter().enumerate() {
        let artifacts = score_image(
            img,
            face,
            &per_view_cfg,
            target_cfg,
            arrow_cfg,
            detector,
            ScoringMode::Batch,
            vec![name.clone()],
        )?;

        let observations: Vec<ViewArrowObservation> = artifacts
            .detected_arrows
            .iter()
            .map(|a| ViewArrowObservation {
                view_index: v_idx,
                entry_xy_norm: a.entry_xy_norm,
                tail_xy_norm: Some([
                    (a.tail_px_rectified[0] - center) / CANONICAL_RING1_RADIUS_PX,
                    (a.tail_px_rectified[1] - center) / CANONICAL_RING1_RADIUS_PX,
                ]),
                radial_uncertainty_norm: artifacts
                    .geometry
                    .homography_uncertainty_norm
                    .hypot(a.tip_uncertainty_norm),
                confidence: a.confidence,
                upstream_abstain: a.abstain_reason,
            })
            .collect();

        view_sets.push(ViewObservationSet {
            source_image: name.clone(),
            severe_target_distortion: artifacts.geometry.severe_target_distortion,
            warnings: artifacts.result.warnings.clone(),
            observations,
        });
        views_artifacts.push(artifacts);
    }

    let fused = fuse_multi_angle_observations(face, scoring_cfg, multi_cfg, &view_sets)?;
    Ok(MultiAngleArtifacts {
        result: fused.result,
        views: views_artifacts,
        fused_arrows: fused.fused_arrows,
    })
}
