#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod cli;
mod format;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use archery_core::{
    detect_target_geometry, evaluate_predictions, render_rectified_target,
    render_target_debug_overlay, validate_manifest, PredictionSet, ScorerError, ScoringConfig,
    TargetDetectConfig, TargetFaceSpec, DEFAULT_MIN_CONFIDENCE,
};
use clap::Parser;
use image::ImageReader;

use cli::{Cli, Commands, OutputFormat};
use format::{
    format_eval_text, format_manifest_text, format_target_geometry_text, summarize_manifest,
};

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::from(0),
        Err(CliExit { code, message }) => {
            eprintln!("error: {message}");
            ExitCode::from(code)
        }
    }
}

struct CliExit {
    code: u8,
    message: String,
}

impl From<ScorerError> for CliExit {
    fn from(err: ScorerError) -> Self {
        let code = match &err {
            ScorerError::VisionPipelineNotImplemented | ScorerError::TargetDetectionFailed(_) => 3,
            ScorerError::InvalidShaftDiameter(_)
            | ScorerError::InvalidTargetDiameter(_)
            | ScorerError::InvalidConfidenceThreshold(_)
            | ScorerError::InvalidObservation(_)
            | ScorerError::ManifestValidation(_)
            | ScorerError::Io(_)
            | ScorerError::Json(_)
            | ScorerError::ImageDecode(_) => 2,
        };
        Self {
            code,
            message: err.to_string(),
        }
    }
}

fn run(cli: Cli) -> Result<(), CliExit> {
    match cli.command {
        Commands::Score {
            images,
            multi_angle,
            expected_arrows,
            shaft_diameter_mm,
            target_face,
            target_diameter_cm,
            format: _,
            debug_image,
        } => {
            let config = ScoringConfig {
                shaft_diameter_mm,
                min_confidence: DEFAULT_MIN_CONFIDENCE,
                expected_arrows,
            };
            config.validate()?;

            if target_face != "wa_10_ring_full" {
                return Err(CliExit {
                    code: 2,
                    message: format!(
                        "unsupported target face '{target_face}'; supported: wa_10_ring_full"
                    ),
                });
            }

            let _face = TargetFaceSpec::wa_10_ring_full(target_diameter_cm)?;

            if multi_angle && images.len() < 2 {
                return Err(CliExit {
                    code: 2,
                    message: "--multi-angle requires at least 2 input images".to_string(),
                });
            }

            for img in &images {
                if !img.is_file() {
                    return Err(CliExit {
                        code: 2,
                        message: format!("input image not found: {}", img.display()),
                    });
                }
            }

            if let Some(debug_path) = debug_image {
                if let Some(parent) = debug_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    if !parent.is_dir() {
                        return Err(CliExit {
                            code: 2,
                            message: format!(
                                "debug image output directory does not exist: {}",
                                parent.display()
                            ),
                        });
                    }
                }
            }

            Err(ScorerError::VisionPipelineNotImplemented.into())
        }
        Commands::ValidateManifest { manifest, format } => {
            let loaded = validate_manifest(&manifest)?;
            match format {
                OutputFormat::Text => println!("{}", format_manifest_text(&loaded)),
                OutputFormat::Json => {
                    let summary = summarize_manifest(&loaded);
                    let json = serde_json::to_string_pretty(&summary)
                        .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                    println!("{json}");
                }
            }
            Ok(())
        }
        Commands::Eval {
            manifest,
            predictions,
            min_precision,
            format,
        } => {
            let gt = validate_manifest(&manifest)?;
            let raw_preds = read_predictions(&predictions)?;
            let report = evaluate_predictions(&gt, &raw_preds.results, min_precision)?;

            match format {
                OutputFormat::Text => print!("{}", format_eval_text(&report)),
                OutputFormat::Json => {
                    let json = serde_json::to_string_pretty(&report)
                        .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                    println!("{json}");
                }
            }

            if report.passed {
                Ok(())
            } else {
                Err(CliExit {
                    code: 1,
                    message: format!(
                        "evaluation gate failed: precision {:.2}% < required {:.2}%",
                        report.overall.non_uncertain_precision * 100.0,
                        report.min_precision_threshold * 100.0
                    ),
                })
            }
        }
        Commands::InspectTarget {
            image,
            target_diameter_cm,
            debug_image,
            rectified_image,
            format,
        } => {
            let face = TargetFaceSpec::wa_10_ring_full(target_diameter_cm)?;

            if !image.is_file() {
                return Err(CliExit {
                    code: 2,
                    message: format!("input image not found: {}", image.display()),
                });
            }

            validate_output_parent(debug_image.as_deref())?;
            validate_output_parent(rectified_image.as_deref())?;

            let reader = ImageReader::open(&image)
                .map_err(|e| CliExit::from(ScorerError::Io(e)))?
                .with_guessed_format()
                .map_err(|e| CliExit::from(ScorerError::Io(e)))?;
            let rgb = reader
                .decode()
                .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?
                .into_rgb8();

            let report = detect_target_geometry(&rgb, &face, &TargetDetectConfig::default())?;

            if let Some(debug_path) = debug_image {
                let overlay = render_target_debug_overlay(&rgb, &report.homography, &face);
                overlay
                    .save(&debug_path)
                    .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
            }

            if let Some(rect_path) = rectified_image {
                let rect = render_rectified_target(&rgb, &report.homography, &face, true);
                rect.save(&rect_path)
                    .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
            }

            match format {
                OutputFormat::Text => print!("{}", format_target_geometry_text(&report)),
                OutputFormat::Json => {
                    let json = serde_json::to_string_pretty(&report)
                        .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                    println!("{json}");
                }
            }
            Ok(())
        }
    }
}

fn validate_output_parent(path: Option<&Path>) -> Result<(), CliExit> {
    if let Some(p) = path {
        if let Some(parent) = p.parent().filter(|parent| !parent.as_os_str().is_empty()) {
            if !parent.is_dir() {
                return Err(CliExit {
                    code: 2,
                    message: format!("output directory does not exist: {}", parent.display()),
                });
            }
        }
    }
    Ok(())
}

fn read_predictions(path: &Path) -> Result<PredictionSet, CliExit> {
    let raw = fs::read_to_string(path).map_err(|e| CliExit::from(ScorerError::Io(e)))?;
    let parsed: PredictionSet =
        serde_json::from_str(&raw).map_err(|e| CliExit::from(ScorerError::Json(e)))?;
    Ok(parsed)
}
