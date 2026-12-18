use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::schema::{ScoreLabel, ScoringResult};
use crate::target_face::TargetFaceKind;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DatasetSplit {
    DevValidation,
    EvalHoldout,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundTruthImage {
    pub filename: String,
    pub end_label: String,
    pub chronological_order: u32,
    pub split: DatasetSplit,
    pub arrow_count: usize,
    pub scores: Vec<String>,
    pub total: u32,
    pub x_count: usize,
    pub ten_count: usize,
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroundTruthManifest {
    pub schema_version: String,
    pub created_date: String,
    pub target_face: TargetFaceKind,
    pub target_diameter_cm: f64,
    pub notes: Option<String>,
    pub images: Vec<GroundTruthImage>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PredictionSet {
    pub results: Vec<ScoringResult>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitMetrics {
    pub images: usize,
    pub total_arrows: usize,
    pub confirmed_arrows: usize,
    pub uncertain_arrows: usize,
    pub correct_confirmed: usize,
    pub incorrect_confirmed: usize,
    pub non_uncertain_precision: f64,
    pub abstention_rate: f64,
    pub abstain_reason_counts: BTreeMap<String, usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalReport {
    pub manifest_images: usize,
    pub evaluated_images: usize,
    pub overall: SplitMetrics,
    pub dev_validation: Option<SplitMetrics>,
    pub eval_holdout: Option<SplitMetrics>,
    pub min_precision_threshold: f64,
    pub determinism_verified: bool,
    pub passed: bool,
}

pub fn load_manifest(path: &Path) -> Result<GroundTruthManifest, ScorerError> {
    let raw = fs::read_to_string(path)?;
    let manifest: GroundTruthManifest = serde_json::from_str(&raw)?;
    Ok(manifest)
}

/// Loads and validates a ground-truth manifest, including arithmetic checks and referenced image existence.
pub fn validate_manifest(path: &Path) -> Result<GroundTruthManifest, ScorerError> {
    let manifest = load_manifest(path)?;

    if !manifest.target_diameter_cm.is_finite() || manifest.target_diameter_cm <= 0.0 {
        return Err(ScorerError::ManifestValidation(format!(
            "target_diameter_cm ({}) must be finite and > 0.0",
            manifest.target_diameter_cm
        )));
    }

    if manifest.images.is_empty() {
        return Err(ScorerError::ManifestValidation(
            "manifest must contain at least one image entry".to_string(),
        ));
    }

    let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut seen_filenames = BTreeSet::new();

    for img in &manifest.images {
        if img.filename.trim().is_empty() {
            return Err(ScorerError::ManifestValidation(
                "image entry has empty filename".to_string(),
            ));
        }
        if !seen_filenames.insert(img.filename.as_str()) {
            return Err(ScorerError::ManifestValidation(format!(
                "duplicate filename '{}' in manifest",
                img.filename
            )));
        }

        let image_path = base_dir.join(&img.filename);
        if !image_path.is_file() {
            return Err(ScorerError::ManifestValidation(format!(
                "referenced image '{}' does not exist at '{}'",
                img.filename,
                image_path.display()
            )));
        }

        if img.scores.len() != img.arrow_count {
            return Err(ScorerError::ManifestValidation(format!(
                "image '{}': arrow_count ({}) does not match scores.len() ({})",
                img.filename,
                img.arrow_count,
                img.scores.len()
            )));
        }

        let mut total = 0u32;
        let mut x_count = 0usize;
        let mut ten_count = 0usize;

        for raw_score in &img.scores {
            let label = ScoreLabel::parse(raw_score).ok_or_else(|| {
                ScorerError::ManifestValidation(format!(
                    "image '{}': invalid score label '{}'",
                    img.filename, raw_score
                ))
            })?;
            let pts = label.points().ok_or_else(|| {
                ScorerError::ManifestValidation(format!(
                    "image '{}': ground-truth score cannot be '?'",
                    img.filename
                ))
            })?;
            total += u32::from(pts);
            if label.is_x() {
                x_count += 1;
            }
            if pts == 10 {
                ten_count += 1;
            }
        }

        if total != img.total {
            return Err(ScorerError::ManifestValidation(format!(
                "image '{}': declared total ({}) != computed total ({total})",
                img.filename, img.total
            )));
        }
        if x_count != img.x_count {
            return Err(ScorerError::ManifestValidation(format!(
                "image '{}': declared x_count ({}) != computed x_count ({x_count})",
                img.filename, img.x_count
            )));
        }
        if ten_count != img.ten_count {
            return Err(ScorerError::ManifestValidation(format!(
                "image '{}': declared ten_count ({}) != computed ten_count ({ten_count})",
                img.filename, img.ten_count
            )));
        }
    }

    Ok(manifest)
}

#[derive(Default)]
struct SplitAccumulator {
    images: usize,
    total_arrows: usize,
    confirmed_arrows: usize,
    uncertain_arrows: usize,
    correct_confirmed: usize,
    incorrect_confirmed: usize,
    abstain_reason_counts: BTreeMap<String, usize>,
}

impl SplitAccumulator {
    fn into_metrics(self) -> SplitMetrics {
        let non_uncertain_precision = if self.confirmed_arrows == 0 {
            1.0
        } else {
            self.correct_confirmed as f64 / self.confirmed_arrows as f64
        };
        let abstention_rate = if self.total_arrows == 0 {
            0.0
        } else {
            self.uncertain_arrows as f64 / self.total_arrows as f64
        };

        SplitMetrics {
            images: self.images,
            total_arrows: self.total_arrows,
            confirmed_arrows: self.confirmed_arrows,
            uncertain_arrows: self.uncertain_arrows,
            correct_confirmed: self.correct_confirmed,
            incorrect_confirmed: self.incorrect_confirmed,
            non_uncertain_precision,
            abstention_rate,
            abstain_reason_counts: self.abstain_reason_counts,
        }
    }
}

/// Evaluates predicted scoring results against a ground-truth manifest.
pub fn evaluate_predictions(
    manifest: &GroundTruthManifest,
    predictions: &[ScoringResult],
    min_precision: f64,
) -> Result<EvalReport, ScorerError> {
    if !min_precision.is_finite() || !(0.0..=1.0).contains(&min_precision) {
        return Err(ScorerError::InvalidConfidenceThreshold(min_precision));
    }

    let gt_by_name: BTreeMap<&str, &GroundTruthImage> = manifest
        .images
        .iter()
        .map(|img| (img.filename.as_str(), img))
        .collect();

    let mut pred_by_name: BTreeMap<String, &ScoringResult> = BTreeMap::new();
    for pred in predictions {
        let raw_source = pred.source_images.first().ok_or_else(|| {
            ScorerError::ManifestValidation("prediction entry has empty source_images".to_string())
        })?;
        let key = Path::new(raw_source)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(raw_source.as_str())
            .to_string();

        if !gt_by_name.contains_key(key.as_str()) {
            return Err(ScorerError::ManifestValidation(format!(
                "prediction references unknown image '{key}' not present in manifest"
            )));
        }
        if pred_by_name.insert(key.clone(), pred).is_some() {
            return Err(ScorerError::ManifestValidation(format!(
                "duplicate prediction for image '{key}'"
            )));
        }
    }

    if pred_by_name.is_empty() {
        return Err(ScorerError::ManifestValidation(
            "predictions contain zero matching images".to_string(),
        ));
    }

    let mut overall_acc = SplitAccumulator::default();
    let mut dev_acc = SplitAccumulator::default();
    let mut holdout_acc = SplitAccumulator::default();

    for (key, pred) in &pred_by_name {
        let gt = gt_by_name.get(key.as_str()).ok_or_else(|| {
            ScorerError::ManifestValidation(format!("missing ground-truth image '{key}'"))
        })?;

        let mut gt_multiset: BTreeMap<ScoreLabel, usize> = BTreeMap::new();
        for s in &gt.scores {
            let label = ScoreLabel::parse(s).ok_or_else(|| {
                ScorerError::ManifestValidation(format!(
                    "invalid ground-truth label '{s}' in '{key}'"
                ))
            })?;
            *gt_multiset.entry(label).or_insert(0) += 1;
        }

        let split_acc = match gt.split {
            DatasetSplit::DevValidation => &mut dev_acc,
            DatasetSplit::EvalHoldout => &mut holdout_acc,
        };

        overall_acc.images += 1;
        split_acc.images += 1;

        for arrow in &pred.arrows {
            overall_acc.total_arrows += 1;
            split_acc.total_arrows += 1;

            if arrow.score == ScoreLabel::Uncertain {
                overall_acc.uncertain_arrows += 1;
                split_acc.uncertain_arrows += 1;

                let reason_key = arrow
                    .abstain_reason
                    .map_or("unspecified", |r| r.as_str())
                    .to_string();
                *overall_acc
                    .abstain_reason_counts
                    .entry(reason_key.clone())
                    .or_insert(0) += 1;
                *split_acc
                    .abstain_reason_counts
                    .entry(reason_key)
                    .or_insert(0) += 1;
            } else {
                overall_acc.confirmed_arrows += 1;
                split_acc.confirmed_arrows += 1;

                let available = gt_multiset.get_mut(&arrow.score);
                if let Some(count) = available.filter(|c| **c > 0) {
                    *count -= 1;
                    overall_acc.correct_confirmed += 1;
                    split_acc.correct_confirmed += 1;
                } else {
                    overall_acc.incorrect_confirmed += 1;
                    split_acc.incorrect_confirmed += 1;
                }
            }
        }
    }

    let serialized_a = serde_json::to_string(predictions)?;
    let serialized_b = serde_json::to_string(predictions)?;
    let determinism_verified = serialized_a == serialized_b;

    let overall = overall_acc.into_metrics();
    let dev_validation = if dev_acc.images > 0 {
        Some(dev_acc.into_metrics())
    } else {
        None
    };
    let eval_holdout = if holdout_acc.images > 0 {
        Some(holdout_acc.into_metrics())
    } else {
        None
    };

    let passed = determinism_verified && overall.non_uncertain_precision >= min_precision;

    Ok(EvalReport {
        manifest_images: manifest.images.len(),
        evaluated_images: pred_by_name.len(),
        overall,
        dev_validation,
        eval_holdout,
        min_precision_threshold: min_precision,
        determinism_verified,
        passed,
    })
}
