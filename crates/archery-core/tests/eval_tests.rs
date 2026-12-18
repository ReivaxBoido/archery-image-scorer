#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    evaluate_predictions, load_manifest, validate_manifest, AbstainReason, ArrowResult,
    DatasetSplit, GroundTruthImage, GroundTruthManifest, ScoreLabel, ScoreSummary, ScorerError,
    ScoringMode, ScoringResult, TargetFaceKind, SCHEMA_VERSION,
};
use std::fs;
use tempfile::TempDir;

fn make_arrow(id: usize, score: ScoreLabel, abstain: Option<AbstainReason>) -> ArrowResult {
    ArrowResult {
        id,
        score,
        points: score.points(),
        is_x: score.is_x(),
        confidence: if abstain.is_some() { 0.5 } else { 0.99 },
        target_plane_xy: Some([0.1, 0.1]),
        abstain_reason: abstain,
        candidate_scores: None,
    }
}

fn make_result(filename: &str, arrows: Vec<ArrowResult>) -> ScoringResult {
    let confirmed_count = arrows
        .iter()
        .filter(|a| a.score != ScoreLabel::Uncertain)
        .count();
    let uncertain_count = arrows.len() - confirmed_count;
    let confirmed_total: u32 = arrows.iter().filter_map(|a| a.points.map(u32::from)).sum();
    let x_count = arrows.iter().filter(|a| a.is_x).count();
    let ten_count = arrows
        .iter()
        .filter(|a| matches!(a.score, ScoreLabel::X | ScoreLabel::Ten))
        .count();

    ScoringResult {
        schema_version: SCHEMA_VERSION.to_string(),
        mode: ScoringMode::Batch,
        target_face: TargetFaceKind::Wa10RingFull,
        source_images: vec![filename.to_string()],
        expected_arrows: Some(arrows.len()),
        arrows,
        summary: ScoreSummary {
            detected_count: confirmed_count + uncertain_count,
            confirmed_count,
            uncertain_count,
            confirmed_total,
            min_possible_total: confirmed_total,
            max_possible_total: confirmed_total + (uncertain_count as u32) * 10,
            x_count,
            ten_count,
        },
        warnings: vec![],
    }
}

fn write_temp_manifest(
    dir: &TempDir,
    manifest: &GroundTruthManifest,
    create_images: bool,
) -> std::path::PathBuf {
    if create_images {
        for img in &manifest.images {
            fs::write(dir.path().join(&img.filename), b"stub-jpg").unwrap();
        }
    }
    let path = dir.path().join("ground_truth.json");
    fs::write(&path, serde_json::to_string_pretty(manifest).unwrap()).unwrap();
    path
}

fn sample_manifest() -> GroundTruthManifest {
    GroundTruthManifest {
        schema_version: "1.0.0".into(),
        created_date: "2026-12-18".into(),
        target_face: TargetFaceKind::Wa10RingFull,
        target_diameter_cm: 122.0,
        notes: None,
        images: vec![
            GroundTruthImage {
                filename: "dev_1.jpg".into(),
                end_label: "end_1".into(),
                chronological_order: 1,
                split: DatasetSplit::DevValidation,
                arrow_count: 3,
                scores: vec!["X".into(), "9".into(), "7".into()],
                total: 26,
                x_count: 1,
                ten_count: 1,
                notes: None,
            },
            GroundTruthImage {
                filename: "holdout_1.jpg".into(),
                end_label: "end_2".into(),
                chronological_order: 2,
                split: DatasetSplit::EvalHoldout,
                arrow_count: 3,
                scores: vec!["10".into(), "8".into(), "5".into()],
                total: 23,
                x_count: 0,
                ten_count: 1,
                notes: None,
            },
        ],
    }
}

#[test]
fn validate_manifest_accepts_valid_and_rejects_corrupt_manifests() {
    let dir = TempDir::new().unwrap();
    let manifest = sample_manifest();
    let valid_path = write_temp_manifest(&dir, &manifest, true);

    let loaded = validate_manifest(&valid_path).unwrap();
    assert_eq!(loaded.images.len(), 2);

    // Missing image file
    let dir_missing = TempDir::new().unwrap();
    let missing_path = write_temp_manifest(&dir_missing, &manifest, false);
    assert!(matches!(
        validate_manifest(&missing_path).unwrap_err(),
        ScorerError::ManifestValidation(_)
    ));

    // Wrong total arithmetic
    let mut bad_total = manifest.clone();
    bad_total.images[0].total = 999;
    let dir_bad = TempDir::new().unwrap();
    let bad_path = write_temp_manifest(&dir_bad, &bad_total, true);
    assert!(matches!(
        validate_manifest(&bad_path).unwrap_err(),
        ScorerError::ManifestValidation(_)
    ));
}

#[test]
fn evaluate_predictions_computes_per_split_precision_and_abstention() {
    let dir = TempDir::new().unwrap();
    let manifest = sample_manifest();
    let path = write_temp_manifest(&dir, &manifest, true);
    let loaded = load_manifest(&path).unwrap();

    // 5 confirmed correct, 1 abstained (?), 0 wrong => precision = 1.0, abstention_rate = 1/6
    let preds = vec![
        make_result(
            "dev_1.jpg",
            vec![
                make_arrow(1, ScoreLabel::X, None),
                make_arrow(2, ScoreLabel::Nine, None),
                make_arrow(
                    3,
                    ScoreLabel::Uncertain,
                    Some(AbstainReason::AmbiguousLineCutter),
                ),
            ],
        ),
        make_result(
            "holdout_1.jpg",
            vec![
                make_arrow(1, ScoreLabel::Ten, None),
                make_arrow(2, ScoreLabel::Eight, None),
                make_arrow(3, ScoreLabel::Five, None),
            ],
        ),
    ];

    let report = evaluate_predictions(&loaded, &preds, 0.99).unwrap();
    assert!(report.passed);
    assert!(report.determinism_verified);
    assert_eq!(report.overall.total_arrows, 6);
    assert_eq!(report.overall.confirmed_arrows, 5);
    assert_eq!(report.overall.uncertain_arrows, 1);
    assert_eq!(report.overall.correct_confirmed, 5);
    assert_eq!(report.overall.incorrect_confirmed, 0);
    assert!((report.overall.non_uncertain_precision - 1.0).abs() < 1e-9);
    assert_eq!(
        report
            .overall
            .abstain_reason_counts
            .get("ambiguous_line_cutter"),
        Some(&1)
    );

    // One wrong confirmed prediction drops precision to 4/5 = 0.80 -> fails 0.99 gate
    let mut bad_preds = preds;
    bad_preds[0].arrows[1] = make_arrow(2, ScoreLabel::Eight, None); // should be 9
    let failed_report = evaluate_predictions(&loaded, &bad_preds, 0.99).unwrap();
    assert!(!failed_report.passed);
    assert_eq!(failed_report.overall.incorrect_confirmed, 1);
    assert!((failed_report.overall.non_uncertain_precision - 0.8).abs() < 1e-9);
}
