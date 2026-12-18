use clap::{Parser, Subcommand, ValueEnum};
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum OutputFormat {
    Text,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum SplitFilter {
    All,
    DevValidation,
    EvalHoldout,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum DetectorKind {
    Classical,
    Onnx,
    Hybrid,
}

#[derive(Debug, Parser)]
#[command(name = "archery-image-scorer")]
#[command(about = "Offline, precision-first archery target face scorer")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Debug, Subcommand)]
pub enum Commands {
    Score {
        #[arg(required = true)]
        images: Vec<PathBuf>,
        #[arg(long)]
        multi_angle: bool,
        #[arg(long)]
        expected_arrows: Option<usize>,
        #[arg(long, default_value_t = 5.5, allow_hyphen_values = true)]
        shaft_diameter_mm: f64,
        #[arg(long, default_value = "wa_10_ring_full")]
        target_face: String,
        #[arg(long, default_value_t = 122.0, allow_hyphen_values = true)]
        target_diameter_cm: f64,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
        #[arg(long)]
        debug_image: Option<PathBuf>,
        #[arg(long)]
        debug_dir: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = DetectorKind::Classical)]
        detector: DetectorKind,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        onnx_sha256: Option<String>,
        #[arg(long)]
        ort_dylib_path: Option<PathBuf>,
    },
    ValidateManifest {
        manifest: PathBuf,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    Eval {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        predictions: PathBuf,
        #[arg(long, default_value_t = 0.99)]
        min_precision: f64,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    InspectTarget {
        image: PathBuf,
        #[arg(long, default_value_t = 122.0, allow_hyphen_values = true)]
        target_diameter_cm: f64,
        #[arg(long)]
        debug_image: Option<PathBuf>,
        #[arg(long)]
        rectified_image: Option<PathBuf>,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
    },
    EvalDataset {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, value_enum, default_value_t = SplitFilter::All)]
        split: SplitFilter,
        #[arg(long)]
        expected_arrows_from_manifest: bool,
        #[arg(long, default_value_t = 5.5, allow_hyphen_values = true)]
        shaft_diameter_mm: f64,
        #[arg(long)]
        debug_dir: Option<PathBuf>,
        #[arg(long, default_value_t = 0.99)]
        min_precision: f64,
        #[arg(long, value_enum, default_value_t = OutputFormat::Text)]
        format: OutputFormat,
        #[arg(long, value_enum, default_value_t = DetectorKind::Classical)]
        detector: DetectorKind,
        #[arg(long)]
        onnx_model: Option<PathBuf>,
        #[arg(long)]
        onnx_sha256: Option<String>,
        #[arg(long)]
        ort_dylib_path: Option<PathBuf>,
    },
}
