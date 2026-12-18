#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

pub mod error;
pub mod eval;
pub mod schema;
pub mod scoring;
pub mod target_face;

pub use error::ScorerError;
pub use eval::{
    evaluate_predictions, load_manifest, validate_manifest, DatasetSplit, EvalReport,
    GroundTruthImage, GroundTruthManifest, PredictionSet, SplitMetrics,
};
pub use schema::{
    AbstainReason, ArrowResult, ScoreLabel, ScoreSummary, ScoringMode, ScoringResult,
    SCHEMA_VERSION,
};
pub use scoring::{
    score_observations, EntryPointObservation, ScoringConfig, DEFAULT_MIN_CONFIDENCE,
    DEFAULT_SHAFT_DIAMETER_MM, MAX_WA_SHAFT_DIAMETER_MM,
};
pub use target_face::{RingColor, RingZone, TargetFaceKind, TargetFaceSpec};
