use thiserror::Error;

#[derive(Debug, Error)]
pub enum ScorerError {
    #[error("invalid arrow shaft diameter {0} mm: must be finite and within (0.0, 9.3]")]
    InvalidShaftDiameter(f64),

    #[error("invalid target diameter {0} cm: must be finite and > 0.0")]
    InvalidTargetDiameter(f64),

    #[error("invalid confidence threshold {0}: must be finite and within [0.0, 1.0]")]
    InvalidConfidenceThreshold(f64),

    #[error("invalid observation: {0}")]
    InvalidObservation(String),

    #[error("manifest validation failed: {0}")]
    ManifestValidation(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("image decode/encode error: {0}")]
    ImageDecode(String),

    #[error("target detection failed: {0}")]
    TargetDetectionFailed(String),

    #[error("image scoring pipeline is not yet implemented (scheduled for Specs 002-003)")]
    VisionPipelineNotImplemented,

    #[error("multi-angle fusion is not yet implemented (scheduled for Spec 004)")]
    MultiAngleNotImplemented,

    #[error("multi-angle fusion requires at least 2 images, got {0}")]
    InsufficientMultiAngleViews(usize),

    #[error("invalid model configuration: {0}")]
    InvalidModelConfig(String),

    #[error("model SHA-256 checksum mismatch: expected {expected}, actual {actual}")]
    ModelChecksumMismatch { expected: String, actual: String },

    #[error("ONNX inference failed: {0}")]
    InferenceFailed(String),
}
