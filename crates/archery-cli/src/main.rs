#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod cli;
mod format;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use archery_core::{
    evaluate_predictions, validate_manifest, PredictionSet, ScorerError, ScoringConfig,
    TargetFaceSpec, DEFAULT_MIN_CONFIDENCE,
};
use clap::Parser;

use cli::{Cli, Commands, OutputFormat};
use format::{format_eval_text, format_manifest_text, summarize_manifest};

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
            ScorerError::VisionPipelineNotImplemented => 3,
            ScorerError::InvalidShaftDiameter(_)
            | ScorerError::InvalidTargetDiameter(_)
            | ScorerError::InvalidConfidenceThreshold(_)
            | ScorerError::InvalidObservation(_)
            | ScorerError::ManifestValidation(_)
            | ScorerError::Io(_)
            | ScorerError::Json(_) => 2,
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
    }
}

fn read_predictions(path: &Path) -> Result<PredictionSet, CliExit> {
    let raw = fs::read_to_string(path).map_err(|e| CliExit::from(ScorerError::Io(e)))?;
    let parsed: PredictionSet =
        serde_json::from_str(&raw).map_err(|e| CliExit::from(ScorerError::Json(e)))?;
    Ok(parsed)
}
