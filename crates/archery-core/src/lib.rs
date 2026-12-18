#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod arrow_detect;
pub mod error;
pub mod eval;
pub mod geometry;
pub mod multi_angle;
pub mod onnx_detect;
pub mod overlay;
pub mod pipeline;
pub mod schema;
pub mod scoring;
pub mod target_detect;
pub mod target_face;

pub use arrow_detect::{ArrowDetectConfig, ArrowDetector, ClassicalArrowDetector, DetectedArrow};
pub use error::ScorerError;
pub use eval::{
    evaluate_predictions, load_manifest, validate_manifest, DatasetSplit, EvalReport,
    GroundTruthImage, GroundTruthManifest, PredictionSet, SplitMetrics,
};
pub use geometry::{rectify_image, Homography};
pub use multi_angle::{
    fuse_multi_angle_observations, FusedArrowDetail, MultiAngleConfig, MultiAngleFusionOutput,
    ViewArrowObservation, ViewObservationSet,
};
pub use onnx_detect::{
    compute_sha256_hex, decode_onnx_detections, read_sidecar_sha256, rectified_to_nchw_rgb,
    verify_model_sha256, HybridArrowDetector, HybridDetectorConfig, OnnxArrowDetector,
    OnnxDetectorConfig, RawOnnxDetection, DEFAULT_ONNX_INPUT_SIZE, ONNX_DETECTION_STRIDE,
};
pub use overlay::{
    render_multi_angle_debug_overlay, render_rectified_target, render_scored_debug_overlay,
    render_target_debug_overlay,
};
pub use pipeline::{
    score_batch, score_image, score_multi_angle, MultiAngleArtifacts, ScoredImageArtifacts,
};
pub use schema::{
    AbstainReason, ArrowResult, ScoreLabel, ScoreSummary, ScoringMode, ScoringResult,
    SCHEMA_VERSION,
};
pub use scoring::{
    evaluate_point_ring_bounds, score_observation_inputs, score_observations,
    EntryPointObservation, ScoredObservationInput, ScoringConfig, DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SHAFT_DIAMETER_MM, MAX_WA_SHAFT_DIAMETER_MM,
};
pub use target_detect::{
    detect_target_geometry, BoundaryStats, TargetDetectConfig, TargetGeometryReport,
    CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX, DEFAULT_RANSAC_SEED,
};
pub use target_face::{RingColor, RingZone, TargetFaceKind, TargetFaceSpec};
