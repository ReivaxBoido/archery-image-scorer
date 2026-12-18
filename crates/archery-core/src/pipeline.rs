use image::RgbImage;

use crate::arrow_detect::{ArrowDetectConfig, ArrowDetector, DetectedArrow};
use crate::error::ScorerError;
use crate::geometry::rectify_image;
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
