#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    compute_sha256_hex, decode_onnx_detections, read_sidecar_sha256, rectified_to_nchw_rgb,
    verify_model_sha256, AbstainReason, ArrowDetectConfig, ArrowDetector, DetectedArrow,
    Homography, HybridArrowDetector, HybridDetectorConfig, OnnxArrowDetector, OnnxDetectorConfig,
    ScorerError, TargetDetectConfig, TargetFaceSpec, TargetGeometryReport,
    CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX, DEFAULT_ONNX_INPUT_SIZE,
    ONNX_DETECTION_STRIDE,
};
use image::{Rgb, RgbImage};
use std::fs;
use tempfile::TempDir;

struct MockMlDetector(Vec<DetectedArrow>);

impl ArrowDetector for MockMlDetector {
    fn detect_arrows(
        &self,
        _rectified: &RgbImage,
        _geometry: &TargetGeometryReport,
        _config: &ArrowDetectConfig,
    ) -> Result<Vec<DetectedArrow>, ScorerError> {
        Ok(self.0.clone())
    }
}

fn dummy_geometry() -> TargetGeometryReport {
    TargetGeometryReport {
        schema_version: archery_core::SCHEMA_VERSION.to_string(),
        target_face: archery_core::TargetFaceKind::Wa10RingFull,
        image_width: 1024,
        image_height: 1024,
        center_px: [512.0, 512.0],
        homography: Homography::from_correspondences(
            &[[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
            &[[52.0, 52.0], [972.0, 52.0], [972.0, 972.0], [52.0, 972.0]],
        )
        .unwrap(),
        inlier_count: 100,
        inlier_rmse_norm: 0.002,
        inlier_p95_norm: 0.004,
        homography_uncertainty_norm: 0.003,
        angular_coverage: 1.0,
        severe_target_distortion: false,
        detected_boundaries: vec![],
        warnings: vec![],
    }
}

fn render_rectified_target_with_one_shaft(
    entry_xy: [f64; 2],
    tail_xy: [f64; 2],
    with_nock_and_vanes: bool,
) -> RgbImage {
    let size = CANONICAL_RECTIFIED_SIZE;
    let center = f64::from(size) / 2.0;
    let dx = tail_xy[0] - entry_xy[0];
    let dy = tail_xy[1] - entry_xy[1];
    let len2 = dx * dx + dy * dy;

    let mut img = RgbImage::from_pixel(size, size, Rgb([215, 218, 222]));
    for v in 0..size {
        for u in 0..size {
            let x = (f64::from(u) - center) / CANONICAL_RING1_RADIUS_PX;
            let y = (f64::from(v) - center) / CANONICAL_RING1_RADIUS_PX;
            let r = x.hypot(y);
            let mut rgb = if r <= 0.20 {
                [240, 210, 25]
            } else if r <= 0.40 {
                [205, 35, 35]
            } else if r <= 0.60 {
                [30, 145, 215]
            } else if r <= 0.80 {
                [28, 28, 32]
            } else if r <= 1.00 {
                [235, 235, 238]
            } else {
                [215, 218, 222]
            };

            let t = (((x - entry_xy[0]) * dx + (y - entry_xy[1]) * dy) / len2).clamp(0.0, 1.0);
            let d = (x - (entry_xy[0] + t * dx)).hypot(y - (entry_xy[1] + t * dy));
            if d <= 0.010 {
                rgb = [22, 22, 25];
            } else if with_nock_and_vanes && (0.76..=0.93).contains(&t) && d <= 0.028 {
                rgb = [242, 242, 245];
            }
            if with_nock_and_vanes && (x - tail_xy[0]).hypot(y - tail_xy[1]) <= 0.020 {
                rgb = [250, 95, 20];
            }
            img.put_pixel(u, v, Rgb(rgb));
        }
    }
    img
}

#[test]
fn verify_model_sha256_accepts_exact_match_and_rejects_tampered_bytes() {
    let dir = TempDir::new().unwrap();
    let model_path = dir.path().join("detector.onnx");
    let bytes = b"synthetic onnx weights payload";
    fs::write(&model_path, bytes).unwrap();

    let expected_lower = compute_sha256_hex(bytes);
    assert_eq!(expected_lower.len(), 64);

    let loaded = verify_model_sha256(&model_path, &expected_lower).unwrap();
    assert_eq!(loaded, bytes);

    // Uppercase hex with surrounding whitespace is also accepted
    let expected_upper = format!("  {} \n", expected_lower.to_ascii_uppercase());
    assert_eq!(
        verify_model_sha256(&model_path, &expected_upper).unwrap(),
        bytes
    );

    // Tampered bytes fail with ModelChecksumMismatch
    let wrong_hex = "0".repeat(64);
    let mismatch = verify_model_sha256(&model_path, &wrong_hex).unwrap_err();
    assert!(matches!(
        mismatch,
        ScorerError::ModelChecksumMismatch { .. }
    ));

    // Malformed hex fails with InvalidModelConfig
    let bad_hex = verify_model_sha256(&model_path, "not-a-sha256").unwrap_err();
    assert!(matches!(bad_hex, ScorerError::InvalidModelConfig(_)));

    // Sidecar `<model>.sha256` file reads checksum cleanly
    assert_eq!(read_sidecar_sha256(&model_path).unwrap(), None);
    let sidecar_path = dir.path().join("detector.onnx.sha256");
    fs::write(&sidecar_path, format!("{expected_lower}  detector.onnx\n")).unwrap();
    assert_eq!(
        read_sidecar_sha256(&model_path).unwrap(),
        Some(expected_lower)
    );
}

#[test]
fn rectified_to_nchw_rgb_produces_deterministic_normalized_chw_tensor() {
    let size = CANONICAL_RECTIFIED_SIZE;
    let mut img = RgbImage::new(size, size);
    for y in 0..size {
        for x in 0..size {
            img.put_pixel(x, y, Rgb([255, 128, 0]));
        }
    }

    let t1 = rectified_to_nchw_rgb(&img, DEFAULT_ONNX_INPUT_SIZE).unwrap();
    let t2 = rectified_to_nchw_rgb(&img, DEFAULT_ONNX_INPUT_SIZE).unwrap();
    assert_eq!(t1, t2);

    let hw = (DEFAULT_ONNX_INPUT_SIZE as usize) * (DEFAULT_ONNX_INPUT_SIZE as usize);
    assert_eq!(t1.len(), 3 * hw);
    assert!((t1[0] - 1.0).abs() < 1e-5);
    assert!((t1[hw] - (128.0 / 255.0)).abs() < 1e-2);
    assert!(t1[2 * hw].abs() < 1e-5);

    let wrong_dim = RgbImage::new(512, 512);
    assert!(matches!(
        rectified_to_nchw_rgb(&wrong_dim, DEFAULT_ONNX_INPUT_SIZE),
        Err(ScorerError::InvalidObservation(_))
    ));
}

#[test]
fn decode_onnx_detections_applies_nms_uncertainty_floor_occlusion_and_determinism() {
    let arrow_cfg = ArrowDetectConfig::default();
    let onnx_cfg = OnnxDetectorConfig::default();

    // 4 rows * 7 cols = 28 floats:
    // Row 0: clear arrow near (0.15, 0.00), conf 0.96, raw unc 0.001 (< min floor 0.005)
    // Row 1: duplicate near Row 0 at (0.158, 0.002), lower conf 0.88 -> suppressed by NMS
    // Row 2: occluded arrow at (-0.25, 0.30), conf 0.94, occluded_prob 0.62 (>= 0.35) -> OccludedEntryPoint
    // Row 3: weak arrow at (0.45, -0.20), conf 0.60 (< min_confidence 0.85) -> LowDetectionConfidence
    #[rustfmt::skip]
    let raw: Vec<f32> = vec![
        0.15,  0.00, 0.48, -0.18, 0.001, 0.96, 0.05,
        0.158, 0.002, 0.49, -0.17, 0.006, 0.88, 0.04,
       -0.25,  0.30, -0.55, 0.48, 0.007, 0.94, 0.62,
        0.45, -0.20, 0.72, -0.35, 0.008, 0.60, 0.05,
    ];
    assert_eq!(raw.len(), 4 * ONNX_DETECTION_STRIDE);

    let decoded = decode_onnx_detections(&raw, &arrow_cfg, &onnx_cfg).unwrap();
    assert_eq!(decoded.len(), 3);

    // Canonically sorted: (-0.25, 0.30), (0.15, 0.00), (0.45, -0.20)
    assert!((decoded[0].entry_xy_norm[0] + 0.25).abs() < 1e-6);
    assert!((decoded[0].entry_xy_norm[1] - 0.30).abs() < 1e-6);
    assert_eq!(
        decoded[0].abstain_reason,
        Some(AbstainReason::OccludedEntryPoint)
    );

    assert!((decoded[1].entry_xy_norm[0] - 0.15).abs() < 1e-6);
    assert!(decoded[1].entry_xy_norm[1].abs() < 1e-6);
    assert_eq!(decoded[1].abstain_reason, None);
    assert!(decoded[1].tip_uncertainty_norm >= onnx_cfg.min_tip_uncertainty_norm);

    assert!((decoded[2].entry_xy_norm[0] - 0.45).abs() < 1e-6);
    assert!((decoded[2].entry_xy_norm[1] + 0.20).abs() < 1e-6);
    assert_eq!(
        decoded[2].abstain_reason,
        Some(AbstainReason::LowDetectionConfidence)
    );

    // Reversed row order yields identical canonical result
    #[rustfmt::skip]
    let reversed: Vec<f32> = vec![
        0.45, -0.20, 0.72, -0.35, 0.008, 0.60, 0.05,
       -0.25,  0.30, -0.55, 0.48, 0.007, 0.94, 0.62,
        0.158, 0.002, 0.49, -0.17, 0.006, 0.88, 0.04,
        0.15,  0.00, 0.48, -0.18, 0.001, 0.96, 0.05,
    ];
    let decoded_rev = decode_onnx_detections(&reversed, &arrow_cfg, &onnx_cfg).unwrap();
    assert_eq!(decoded, decoded_rev);

    // Non-finite inputs must error
    let nan_raw = [0.1_f32, f32::NAN, 0.2, 0.2, 0.01, 0.9, 0.0];
    assert!(matches!(
        decode_onnx_detections(&nan_raw, &arrow_cfg, &onnx_cfg),
        Err(ScorerError::InvalidObservation(_))
    ));
}

#[test]
fn hybrid_detector_resolves_classical_abstention_and_abstains_on_conflict() {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let arrow_cfg = ArrowDetectConfig::default();
    let geom = dummy_geometry();
    let _face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let to_px = |xy: [f64; 2]| {
        [
            center + xy[0] * CANONICAL_RING1_RADIUS_PX,
            center + xy[1] * CANONICAL_RING1_RADIUS_PX,
        ]
    };

    // Case A: Shaft without nock/vanes -> Classical detects segment but emits LowDetectionConfidence.
    // Mock ML provides confirmed entry at [0.15, 0.00] -> Hybrid confirms!
    let img_no_nock = render_rectified_target_with_one_shaft([0.15, 0.0], [0.46, -0.18], false);
    let ml_confirm = MockMlDetector(vec![DetectedArrow {
        entry_px_rectified: to_px([0.15, 0.0]),
        tail_px_rectified: to_px([0.46, -0.18]),
        entry_xy_norm: [0.15, 0.0],
        tip_uncertainty_norm: 0.006,
        confidence: 0.96,
        abstain_reason: None,
    }]);
    let hybrid_a = HybridArrowDetector::new(ml_confirm, HybridDetectorConfig::default()).unwrap();
    let res_a = hybrid_a
        .detect_arrows(&img_no_nock, &geom, &arrow_cfg)
        .unwrap();
    assert_eq!(res_a.len(), 1);
    assert_eq!(res_a[0].abstain_reason, None);
    assert!((res_a[0].entry_xy_norm[0] - 0.15).abs() < 0.01);

    // Clean shaft with nock & vanes -> Classical confirms near [0.04, 0.34]
    let img_clean = render_rectified_target_with_one_shaft([0.04, 0.34], [0.42, 0.52], true);

    // Case B: Agreeing confirmed ML within max_disagreement_norm (0.025) -> stays confirmed
    let ml_agree = MockMlDetector(vec![DetectedArrow {
        entry_px_rectified: to_px([0.05, 0.35]),
        tail_px_rectified: to_px([0.42, 0.52]),
        entry_xy_norm: [0.05, 0.35],
        tip_uncertainty_norm: 0.006,
        confidence: 0.97,
        abstain_reason: None,
    }]);
    let hybrid_b = HybridArrowDetector::new(ml_agree, HybridDetectorConfig::default()).unwrap();
    let res_b = hybrid_b
        .detect_arrows(&img_clean, &geom, &arrow_cfg)
        .unwrap();
    assert_eq!(res_b.len(), 1);
    assert_eq!(res_b[0].abstain_reason, None);

    // Case C: Confirmed ML disagrees by > max_disagreement_norm (0.025) within match_radius (0.040) -> abstains '?'
    let ml_conflict = MockMlDetector(vec![DetectedArrow {
        entry_px_rectified: to_px([0.066, 0.345]),
        tail_px_rectified: to_px([0.42, 0.52]),
        entry_xy_norm: [0.066, 0.345],
        tip_uncertainty_norm: 0.006,
        confidence: 0.97,
        abstain_reason: None,
    }]);
    let hybrid_c = HybridArrowDetector::new(ml_conflict, HybridDetectorConfig::default()).unwrap();
    let res_c = hybrid_c
        .detect_arrows(&img_clean, &geom, &arrow_cfg)
        .unwrap();
    assert_eq!(res_c.len(), 1);
    assert_eq!(
        res_c[0].abstain_reason,
        Some(AbstainReason::LowDetectionConfidence)
    );

    // Case D: ML misses arrow -> Classical confirmed detection is preserved
    let ml_empty = MockMlDetector(vec![]);
    let hybrid_d = HybridArrowDetector::new(ml_empty, HybridDetectorConfig::default()).unwrap();
    let res_d = hybrid_d
        .detect_arrows(&img_clean, &geom, &arrow_cfg)
        .unwrap();
    assert_eq!(res_d.len(), 1);
    assert_eq!(res_d[0].abstain_reason, None);
}

#[test]
fn onnx_detector_rejects_missing_file_and_bad_checksum_before_session_init() {
    let dir = TempDir::new().unwrap();
    let missing_path = dir.path().join("missing.onnx");
    let cfg = OnnxDetectorConfig {
        expected_sha256: "a".repeat(64),
        ..OnnxDetectorConfig::default()
    };
    assert!(matches!(
        OnnxArrowDetector::from_model_file(&missing_path, cfg),
        Err(ScorerError::Io(_))
    ));

    let dummy_onnx = dir.path().join("dummy.onnx");
    fs::write(&dummy_onnx, b"not valid onnx bytes").unwrap();
    let wrong_cfg = OnnxDetectorConfig {
        expected_sha256: "0".repeat(64),
        ..OnnxDetectorConfig::default()
    };
    assert!(matches!(
        OnnxArrowDetector::from_model_file(&dummy_onnx, wrong_cfg),
        Err(ScorerError::ModelChecksumMismatch { .. })
    ));

    let _ = TargetDetectConfig::default();
}
