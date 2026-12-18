use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

use crate::target_face::TargetFaceKind;

pub const SCHEMA_VERSION: &str = "1.0.0";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScoringMode {
    Single,
    Batch,
    MultiAngle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ScoreLabel {
    #[serde(rename = "X")]
    X,
    #[serde(rename = "10")]
    Ten,
    #[serde(rename = "9")]
    Nine,
    #[serde(rename = "8")]
    Eight,
    #[serde(rename = "7")]
    Seven,
    #[serde(rename = "6")]
    Six,
    #[serde(rename = "5")]
    Five,
    #[serde(rename = "4")]
    Four,
    #[serde(rename = "3")]
    Three,
    #[serde(rename = "2")]
    Two,
    #[serde(rename = "1")]
    One,
    #[serde(rename = "M")]
    Miss,
    #[serde(rename = "?")]
    Uncertain,
}

impl ScoreLabel {
    pub fn points(self) -> Option<u8> {
        match self {
            Self::X | Self::Ten => Some(10),
            Self::Nine => Some(9),
            Self::Eight => Some(8),
            Self::Seven => Some(7),
            Self::Six => Some(6),
            Self::Five => Some(5),
            Self::Four => Some(4),
            Self::Three => Some(3),
            Self::Two => Some(2),
            Self::One => Some(1),
            Self::Miss => Some(0),
            Self::Uncertain => None,
        }
    }

    pub fn is_x(self) -> bool {
        matches!(self, Self::X)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::X => "X",
            Self::Ten => "10",
            Self::Nine => "9",
            Self::Eight => "8",
            Self::Seven => "7",
            Self::Six => "6",
            Self::Five => "5",
            Self::Four => "4",
            Self::Three => "3",
            Self::Two => "2",
            Self::One => "1",
            Self::Miss => "M",
            Self::Uncertain => "?",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim() {
            "X" | "x" => Some(Self::X),
            "10" => Some(Self::Ten),
            "9" => Some(Self::Nine),
            "8" => Some(Self::Eight),
            "7" => Some(Self::Seven),
            "6" => Some(Self::Six),
            "5" => Some(Self::Five),
            "4" => Some(Self::Four),
            "3" => Some(Self::Three),
            "2" => Some(Self::Two),
            "1" => Some(Self::One),
            "M" | "m" => Some(Self::Miss),
            "?" => Some(Self::Uncertain),
            _ => None,
        }
    }

    /// Canonical descending score order rank (`X` first, `?` last).
    pub(crate) fn sort_rank(self) -> u8 {
        match self {
            Self::X => 0,
            Self::Ten => 1,
            Self::Nine => 2,
            Self::Eight => 3,
            Self::Seven => 4,
            Self::Six => 5,
            Self::Five => 6,
            Self::Four => 7,
            Self::Three => 8,
            Self::Two => 9,
            Self::One => 10,
            Self::Miss => 11,
            Self::Uncertain => 12,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    AmbiguousLineCutter,
    OccludedEntryPoint,
    LowDetectionConfidence,
    SevereTargetDistortion,
    MultiAngleConflict,
    MissingExpectedArrow,
}

impl AbstainReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AmbiguousLineCutter => "ambiguous_line_cutter",
            Self::OccludedEntryPoint => "occluded_entry_point",
            Self::LowDetectionConfidence => "low_detection_confidence",
            Self::SevereTargetDistortion => "severe_target_distortion",
            Self::MultiAngleConflict => "multi_angle_conflict",
            Self::MissingExpectedArrow => "missing_expected_arrow",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrowResult {
    pub id: usize,
    pub score: ScoreLabel,
    pub points: Option<u8>,
    pub is_x: bool,
    pub confidence: f64,
    pub target_plane_xy: Option<[f64; 2]>,
    pub abstain_reason: Option<AbstainReason>,
    pub candidate_scores: Option<Vec<ScoreLabel>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreSummary {
    pub detected_count: usize,
    pub confirmed_count: usize,
    pub uncertain_count: usize,
    pub confirmed_total: u32,
    pub min_possible_total: u32,
    pub max_possible_total: u32,
    pub x_count: usize,
    pub ten_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoringResult {
    pub schema_version: String,
    pub mode: ScoringMode,
    pub target_face: TargetFaceKind,
    pub source_images: Vec<String>,
    pub expected_arrows: Option<usize>,
    pub arrows: Vec<ArrowResult>,
    pub summary: ScoreSummary,
    pub warnings: Vec<String>,
}

/// Sorts `arrows` canonically for deterministic output across runs and assigns 1-based IDs.
pub fn canonicalize_arrows(arrows: &mut [ArrowResult]) {
    arrows.sort_by(compare_arrow_canonical);
    for (idx, arrow) in arrows.iter_mut().enumerate() {
        arrow.id = idx + 1;
    }
}

fn compare_arrow_canonical(a: &ArrowResult, b: &ArrowResult) -> Ordering {
    let a_missing = matches!(a.abstain_reason, Some(AbstainReason::MissingExpectedArrow));
    let b_missing = matches!(b.abstain_reason, Some(AbstainReason::MissingExpectedArrow));

    a_missing
        .cmp(&b_missing)
        .then_with(|| a.score.sort_rank().cmp(&b.score.sort_rank()))
        .then_with(|| {
            let ra = radial_sq(a.target_plane_xy);
            let rb = radial_sq(b.target_plane_xy);
            ra.total_cmp(&rb)
        })
        .then_with(|| {
            let xa = a.target_plane_xy.map_or(f64::INFINITY, |p| p[0]);
            let xb = b.target_plane_xy.map_or(f64::INFINITY, |p| p[0]);
            xa.total_cmp(&xb)
        })
        .then_with(|| {
            let ya = a.target_plane_xy.map_or(f64::INFINITY, |p| p[1]);
            let yb = b.target_plane_xy.map_or(f64::INFINITY, |p| p[1]);
            ya.total_cmp(&yb)
        })
        .then_with(|| a.abstain_reason.cmp(&b.abstain_reason))
        .then_with(|| b.confidence.total_cmp(&a.confidence))
}

fn radial_sq(xy: Option<[f64; 2]>) -> f64 {
    xy.map_or(f64::INFINITY, |[x, y]| x * x + y * y)
}
