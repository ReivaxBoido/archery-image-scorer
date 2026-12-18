use archery_core::{
    DatasetSplit, EvalReport, GroundTruthManifest, ScoringResult, SplitMetrics, TargetFaceKind,
    TargetGeometryReport,
};
use serde::Serialize;
use std::fmt::Write as _;

#[derive(Debug, Serialize)]
pub struct ManifestSummaryJson<'a> {
    pub valid: bool,
    pub schema_version: &'a str,
    pub target_face: TargetFaceKind,
    pub target_diameter_cm: f64,
    pub images: usize,
    pub dev_validation_images: usize,
    pub eval_holdout_images: usize,
    pub total_arrows: usize,
}

pub fn summarize_manifest(manifest: &GroundTruthManifest) -> ManifestSummaryJson<'_> {
    let dev_validation_images = manifest
        .images
        .iter()
        .filter(|i| i.split == DatasetSplit::DevValidation)
        .count();
    let eval_holdout_images = manifest
        .images
        .iter()
        .filter(|i| i.split == DatasetSplit::EvalHoldout)
        .count();
    let total_arrows = manifest.images.iter().map(|i| i.arrow_count).sum();

    ManifestSummaryJson {
        valid: true,
        schema_version: &manifest.schema_version,
        target_face: manifest.target_face,
        target_diameter_cm: manifest.target_diameter_cm,
        images: manifest.images.len(),
        dev_validation_images,
        eval_holdout_images,
        total_arrows,
    }
}

pub fn format_manifest_text(manifest: &GroundTruthManifest) -> String {
    let s = summarize_manifest(manifest);
    format!(
        "Manifest VALID (schema {}): {} images ({} dev_validation, {} eval_holdout), {} arrows, face {:?} ({:.1} cm)",
        s.schema_version,
        s.images,
        s.dev_validation_images,
        s.eval_holdout_images,
        s.total_arrows,
        s.target_face,
        s.target_diameter_cm
    )
}

pub fn format_eval_text(report: &EvalReport) -> String {
    let mut out = String::new();
    let status = if report.passed { "PASSED" } else { "FAILED" };
    let _ = writeln!(
        out,
        "Evaluation {status} ({}/{} images, determinism_verified={}, min_precision={:.2}%)",
        report.evaluated_images,
        report.manifest_images,
        report.determinism_verified,
        report.min_precision_threshold * 100.0
    );
    append_split(&mut out, "overall", &report.overall);
    if let Some(dev) = &report.dev_validation {
        append_split(&mut out, "dev_validation", dev);
    }
    if let Some(holdout) = &report.eval_holdout {
        append_split(&mut out, "eval_holdout", holdout);
    }
    out
}

fn append_split(out: &mut String, name: &str, m: &SplitMetrics) {
    let _ = writeln!(
        out,
        "  {name}: images={} arrows={} confirmed={} uncertain={} correct={} wrong={} precision={:.2}% abstention={:.2}%",
        m.images,
        m.total_arrows,
        m.confirmed_arrows,
        m.uncertain_arrows,
        m.correct_confirmed,
        m.incorrect_confirmed,
        m.non_uncertain_precision * 100.0,
        m.abstention_rate * 100.0
    );
    if !m.abstain_reason_counts.is_empty() {
        let _ = writeln!(out, "    abstain_reasons: {:?}", m.abstain_reason_counts);
    }
}

pub fn format_scoring_text(result: &ScoringResult) -> String {
    let mut out = String::new();
    let mode_str = match result.mode {
        archery_core::ScoringMode::Single => "single",
        archery_core::ScoringMode::Batch => "batch",
        archery_core::ScoringMode::MultiAngle => "multi_angle",
    };
    let _ = writeln!(
        out,
        "Target ({:?}, mode={}): {} confirmed, {} uncertain ('?')",
        result.target_face,
        mode_str,
        result.summary.confirmed_count,
        result.summary.uncertain_count
    );
    if !result.source_images.is_empty() {
        let _ = writeln!(out, "  sources: {}", result.source_images.join(", "));
    }
    for arrow in &result.arrows {
        let coords = match arrow.target_plane_xy {
            Some([x, y]) => format!("xy=({x:.4}, {y:.4})"),
            None => "xy=(n/a)".to_string(),
        };
        let reason = arrow
            .abstain_reason
            .map_or(String::new(), |r| format!(" [{}]", r.as_str()));
        let candidates = arrow.candidate_scores.as_ref().map_or(String::new(), |cs| {
            let list: Vec<&str> = cs.iter().map(|c| c.as_str()).collect();
            format!(" candidates=[{}]", list.join(", "))
        });
        let _ = writeln!(
            out,
            "  #{}: {} (conf={:.2}, {}){}{}",
            arrow.id,
            arrow.score.as_str(),
            arrow.confidence,
            coords,
            reason,
            candidates
        );
    }
    if result.summary.uncertain_count > 0 {
        let _ = writeln!(
            out,
            "Total: {} confirmed (possible range: {}-{}), {} X, {} 10s",
            result.summary.confirmed_total,
            result.summary.min_possible_total,
            result.summary.max_possible_total,
            result.summary.x_count,
            result.summary.ten_count
        );
    } else {
        let _ = writeln!(
            out,
            "Total: {} ({} X, {} 10s)",
            result.summary.confirmed_total, result.summary.x_count, result.summary.ten_count
        );
    }
    for w in &result.warnings {
        let _ = writeln!(out, "  warning: {w}");
    }
    out
}

pub fn format_batch_text(results: &[ScoringResult]) -> String {
    let mut out = String::new();
    let mut total_confirmed = 0usize;
    let mut total_uncertain = 0usize;
    let mut sum_confirmed = 0u32;
    let mut sum_min = 0u32;
    let mut sum_max = 0u32;
    let mut sum_x = 0usize;
    let mut sum_ten = 0usize;

    for res in results {
        if let Some(src) = res.source_images.first() {
            let _ = writeln!(out, "=== {src} ===");
        }
        out.push_str(&format_scoring_text(res));
        total_confirmed += res.summary.confirmed_count;
        total_uncertain += res.summary.uncertain_count;
        sum_confirmed += res.summary.confirmed_total;
        sum_min += res.summary.min_possible_total;
        sum_max += res.summary.max_possible_total;
        sum_x += res.summary.x_count;
        sum_ten += res.summary.ten_count;
    }

    let _ = writeln!(
        out,
        "Batch Summary: {} targets, {} confirmed, {} uncertain ('?'), Total: {} (possible range: {}-{}), {} X, {} 10s",
        results.len(),
        total_confirmed,
        total_uncertain,
        sum_confirmed,
        sum_min,
        sum_max,
        sum_x,
        sum_ten
    );
    out
}

pub fn format_target_geometry_text(report: &TargetGeometryReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "Target ({:?}, {}x{} px): center=({:.1}, {:.1}) inliers={} rmse={:.4} p95={:.4} uncertainty={:.4} coverage={:.1}% distorted={}",
        report.target_face,
        report.image_width,
        report.image_height,
        report.center_px[0],
        report.center_px[1],
        report.inlier_count,
        report.inlier_rmse_norm,
        report.inlier_p95_norm,
        report.homography_uncertainty_norm,
        report.angular_coverage * 100.0,
        report.severe_target_distortion,
    );
    for b in &report.detected_boundaries {
        let _ = writeln!(
            out,
            "  boundary {:<12} (r={:.2}): inliers={:<3} rmse={:.4}",
            b.boundary, b.radius_norm, b.inlier_count, b.rmse_norm
        );
    }
    for w in &report.warnings {
        let _ = writeln!(out, "  warning: {w}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use archery_core::{
        score_observations, EntryPointObservation, ScoringConfig, ScoringMode, TargetFaceSpec,
    };

    #[test]
    fn format_scoring_text_highlights_uncertain_range() {
        let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
        let cfg = ScoringConfig::default();
        let obs = vec![EntryPointObservation {
            target_plane_xy: [0.105, 0.0],
            radial_uncertainty_norm: 0.004,
            confidence: 0.99,
            upstream_abstain: None,
        }];
        let res = score_observations(&face, &cfg, ScoringMode::Single, vec!["a.jpg".into()], &obs)
            .unwrap();
        let txt = format_scoring_text(&res);
        assert!(txt.contains("?"));
        assert!(txt.contains("ambiguous_line_cutter"));
        assert!(txt.contains("9-10"));
    }

    #[test]
    fn format_scoring_and_batch_text_cover_multi_angle_and_aggregate() {
        let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
        let cfg = ScoringConfig::default();
        let r1 = score_observations(
            &face,
            &cfg,
            ScoringMode::MultiAngle,
            vec!["v1.jpg".into(), "v2.jpg".into()],
            &[EntryPointObservation {
                target_plane_xy: [0.15, 0.0],
                radial_uncertainty_norm: 0.004,
                confidence: 0.99,
                upstream_abstain: None,
            }],
        )
        .unwrap();
        let ma_txt = format_scoring_text(&r1);
        assert!(ma_txt.contains("mode=multi_angle"));
        assert!(ma_txt.contains("v1.jpg, v2.jpg"));
        assert!(ma_txt.contains("xy=(0.1500, 0.0000)"));

        let r2 = score_observations(
            &face,
            &cfg,
            ScoringMode::Batch,
            vec!["b.jpg".into()],
            &[EntryPointObservation {
                target_plane_xy: [0.02, 0.0],
                radial_uncertainty_norm: 0.004,
                confidence: 0.99,
                upstream_abstain: None,
            }],
        )
        .unwrap();
        let batch_txt = format_batch_text(&[r1, r2]);
        assert!(batch_txt.contains("Batch Summary: 2 targets"));
        assert!(batch_txt.contains("Total: 19"));
    }
}
