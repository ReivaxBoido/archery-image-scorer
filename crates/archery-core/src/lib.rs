#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod error;
pub mod eval;
pub mod geometry;
pub mod overlay;
pub mod schema;
pub mod scoring;
pub mod target_detect;
pub mod target_face;

pub use error::ScorerError;
pub use eval::{
    evaluate_predictions, load_manifest, validate_manifest, DatasetSplit, EvalReport,
    GroundTruthImage, GroundTruthManifest, PredictionSet, SplitMetrics,
};
pub use geometry::{rectify_image, Homography};
pub use overlay::{render_rectified_target, render_target_debug_overlay};
pub use schema::{
    AbstainReason, ArrowResult, ScoreLabel, ScoreSummary, ScoringMode, ScoringResult,
    SCHEMA_VERSION,
};
pub use scoring::{
    score_observations, EntryPointObservation, ScoringConfig, DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SHAFT_DIAMETER_MM, MAX_WA_SHAFT_DIAMETER_MM,
};
pub use target_detect::{
    detect_target_geometry, BoundaryStats, TargetDetectConfig, TargetGeometryReport,
    CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX, DEFAULT_RANSAC_SEED,
};
pub use target_face::{RingColor, RingZone, TargetFaceKind, TargetFaceSpec};
