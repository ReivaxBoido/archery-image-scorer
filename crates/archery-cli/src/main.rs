#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

mod cli;
mod format;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use archery_core::{
    detect_target_geometry, evaluate_predictions, render_multi_angle_debug_overlay,
    render_rectified_target, render_scored_debug_overlay, render_target_debug_overlay, score_batch,
    score_image, score_multi_angle, validate_manifest, ArrowDetectConfig, ClassicalArrowDetector,
    DatasetSplit, MultiAngleConfig, PredictionSet, ScorerError, ScoringConfig, ScoringMode,
    TargetDetectConfig, TargetFaceSpec, DEFAULT_MIN_CONFIDENCE,
};
use clap::Parser;
use image::{ImageReader, RgbImage};

use cli::{Cli, Commands, OutputFormat, SplitFilter};
use format::{
    format_batch_text, format_eval_text, format_manifest_text, format_scoring_text,
    format_target_geometry_text, summarize_manifest,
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
            ScorerError::VisionPipelineNotImplemented
            | ScorerError::TargetDetectionFailed(_)
            | ScorerError::MultiAngleNotImplemented => 3,
            ScorerError::InvalidShaftDiameter(_)
            | ScorerError::InvalidTargetDiameter(_)
            | ScorerError::InvalidConfidenceThreshold(_)
            | ScorerError::InvalidObservation(_)
            | ScorerError::ManifestValidation(_)
            | ScorerError::InsufficientMultiAngleViews(_)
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
            format,
            debug_image,
            debug_dir,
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

            let face = TargetFaceSpec::wa_10_ring_full(target_diameter_cm)?;

            if multi_angle && images.len() < 2 {
                return Err(ScorerError::InsufficientMultiAngleViews(images.len()).into());
            }

            if debug_image.is_some() && !multi_angle && images.len() > 1 {
                return Err(CliExit {
                    code: 2,
                    message:
                        "--debug-image is only supported for single-image or --multi-angle scoring"
                            .to_string(),
                });
            }

            validate_output_parent(debug_image.as_deref())?;
            if let Some(dir) = &debug_dir {
                fs::create_dir_all(dir).map_err(|e| CliExit::from(ScorerError::Io(e)))?;
            }

            for img in &images {
                if !img.is_file() {
                    return Err(CliExit {
                        code: 2,
                        message: format!("input image not found: {}", img.display()),
                    });
                }
            }

            let target_cfg = TargetDetectConfig::default();
            let arrow_cfg = ArrowDetectConfig::default();
            let multi_cfg = MultiAngleConfig::default();
            let detector = ClassicalArrowDetector;

            if multi_angle {
                let mut decoded = Vec::with_capacity(images.len());
                for path in &images {
                    decoded.push((decode_rgb_image(path)?, path.display().to_string()));
                }
                let view_refs: Vec<(&RgbImage, String)> = decoded
                    .iter()
                    .map(|(rgb, name)| (rgb, name.clone()))
                    .collect();

                let artifacts = score_multi_angle(
                    &view_refs,
                    &face,
                    &config,
                    &target_cfg,
                    &arrow_cfg,
                    &multi_cfg,
                    &detector,
                )?;

                if let Some(debug_path) = debug_image {
                    let overlay = render_multi_angle_debug_overlay(&artifacts, &face);
                    overlay
                        .save(&debug_path)
                        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                }

                if let Some(dir) = &debug_dir {
                    let fused_path = dir.join("multi_angle_fused.png");
                    let overlay = render_multi_angle_debug_overlay(&artifacts, &face);
                    overlay
                        .save(&fused_path)
                        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                    for (idx, view) in artifacts.views.iter().enumerate() {
                        let stem = path_stem_or_default(&images[idx], "view");
                        let view_path = dir.join(format!("{:02}_{stem}_scored.png", idx + 1));
                        let v_overlay = render_scored_debug_overlay(view, &face);
                        v_overlay
                            .save(&view_path)
                            .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                    }
                }

                for w in &artifacts.result.warnings {
                    eprintln!("warning: {w}");
                }

                match format {
                    OutputFormat::Text => print!("{}", format_scoring_text(&artifacts.result)),
                    OutputFormat::Json => {
                        let json = serde_json::to_string_pretty(&artifacts.result)
                            .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                        println!("{json}");
                    }
                }
                Ok(())
            } else if images.len() == 1 {
                let path = &images[0];
                let rgb = decode_rgb_image(path)?;
                let artifacts = score_image(
                    &rgb,
                    &face,
                    &config,
                    &target_cfg,
                    &arrow_cfg,
                    &detector,
                    ScoringMode::Single,
                    vec![path.display().to_string()],
                )?;

                if let Some(debug_path) = debug_image {
                    let overlay = render_scored_debug_overlay(&artifacts, &face);
                    overlay
                        .save(&debug_path)
                        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                }

                if let Some(dir) = &debug_dir {
                    let stem = path_stem_or_default(path, "image");
                    let out_path = dir.join(format!("01_{stem}_scored.png"));
                    let overlay = render_scored_debug_overlay(&artifacts, &face);
                    overlay
                        .save(&out_path)
                        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                }

                for w in &artifacts.result.warnings {
                    eprintln!("warning: {w}");
                }

                match format {
                    OutputFormat::Text => print!("{}", format_scoring_text(&artifacts.result)),
                    OutputFormat::Json => {
                        let json = serde_json::to_string_pretty(&artifacts.result)
                            .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                        println!("{json}");
                    }
                }
                Ok(())
            } else {
                let mut decoded = Vec::with_capacity(images.len());
                for path in &images {
                    decoded.push((decode_rgb_image(path)?, path.display().to_string()));
                }
                let refs: Vec<(&RgbImage, String)> = decoded
                    .iter()
                    .map(|(rgb, name)| (rgb, name.clone()))
                    .collect();

                let all_artifacts =
                    score_batch(&refs, &face, &config, &target_cfg, &arrow_cfg, &detector)?;

                let mut results = Vec::with_capacity(all_artifacts.len());
                for (idx, artifacts) in all_artifacts.into_iter().enumerate() {
                    if let Some(dir) = &debug_dir {
                        let stem = path_stem_or_default(&images[idx], "image");
                        let out_path = dir.join(format!("{:02}_{stem}_scored.png", idx + 1));
                        let overlay = render_scored_debug_overlay(&artifacts, &face);
                        overlay
                            .save(&out_path)
                            .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                    }
                    for w in &artifacts.result.warnings {
                        eprintln!("warning ({}): {w}", images[idx].display());
                    }
                    results.push(artifacts.result);
                }

                match format {
                    OutputFormat::Text => print!("{}", format_batch_text(&results)),
                    OutputFormat::Json => {
                        let json = serde_json::to_string_pretty(&PredictionSet { results })
                            .map_err(|e| CliExit::from(ScorerError::Json(e)))?;
                        println!("{json}");
                    }
                }
                Ok(())
            }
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

            let rgb = decode_rgb_image(&image)?;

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
        Commands::EvalDataset {
            manifest,
            split,
            expected_arrows_from_manifest,
            shaft_diameter_mm,
            debug_dir,
            min_precision,
            format,
        } => {
            let gt = validate_manifest(&manifest)?;
            let base_dir = manifest.parent().unwrap_or_else(|| Path::new("."));
            let face = TargetFaceSpec::wa_10_ring_full(gt.target_diameter_cm)?;

            let base_cfg = ScoringConfig {
                shaft_diameter_mm,
                min_confidence: DEFAULT_MIN_CONFIDENCE,
                expected_arrows: None,
            };
            base_cfg.validate()?;

            if let Some(dir) = &debug_dir {
                fs::create_dir_all(dir).map_err(|e| CliExit::from(ScorerError::Io(e)))?;
            }

            let target_cfg = TargetDetectConfig::default();
            let arrow_cfg = ArrowDetectConfig::default();
            let detector = ClassicalArrowDetector;

            let mut results = Vec::new();
            for img_meta in &gt.images {
                let keep = match split {
                    SplitFilter::All => true,
                    SplitFilter::DevValidation => img_meta.split == DatasetSplit::DevValidation,
                    SplitFilter::EvalHoldout => img_meta.split == DatasetSplit::EvalHoldout,
                };
                if !keep {
                    continue;
                }

                let img_path = base_dir.join(&img_meta.filename);
                let rgb = decode_rgb_image(&img_path)?;
                let mut img_cfg = base_cfg.clone();
                if expected_arrows_from_manifest {
                    img_cfg.expected_arrows = Some(img_meta.arrow_count);
                }

                let artifacts = score_image(
                    &rgb,
                    &face,
                    &img_cfg,
                    &target_cfg,
                    &arrow_cfg,
                    &detector,
                    ScoringMode::Batch,
                    vec![img_meta.filename.clone()],
                )?;

                if let Some(dir) = &debug_dir {
                    let stem = Path::new(&img_meta.filename)
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("image");
                    let out_path = dir.join(format!("{stem}_scored.png"));
                    let overlay = render_scored_debug_overlay(&artifacts, &face);
                    overlay
                        .save(&out_path)
                        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?;
                }

                results.push(artifacts.result);
            }

            let report = evaluate_predictions(&gt, &results, min_precision)?;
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

fn decode_rgb_image(path: &Path) -> Result<RgbImage, CliExit> {
    let reader = ImageReader::open(path)
        .map_err(|e| CliExit::from(ScorerError::Io(e)))?
        .with_guessed_format()
        .map_err(|e| CliExit::from(ScorerError::Io(e)))?;
    let rgb = reader
        .decode()
        .map_err(|e| CliExit::from(ScorerError::ImageDecode(e.to_string())))?
        .into_rgb8();
    Ok(rgb)
}

fn path_stem_or_default<'a>(path: &'a Path, fallback: &'a str) -> &'a str {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback)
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
