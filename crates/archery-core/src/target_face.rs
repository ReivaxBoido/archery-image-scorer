use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::schema::ScoreLabel;

/// Supported target face standards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TargetFaceKind {
    #[serde(rename = "wa_10_ring_full")]
    Wa10RingFull,
}

/// Official World Archery target color bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RingColor {
    Gold,
    Red,
    Blue,
    Black,
    White,
    Miss,
}

/// A single concentric scoring zone on a target face.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RingZone {
    pub label: ScoreLabel,
    pub points: u8,
    pub is_x: bool,
    pub outer_radius_norm: f64,
    pub color: RingColor,
}

/// Data-driven target face geometry specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetFaceSpec {
    pub kind: TargetFaceKind,
    pub name: String,
    pub diameter_cm: f64,
    pub line_half_width_norm: f64,
    pub zones: Vec<RingZone>,
}

impl TargetFaceSpec {
    /// Constructs a World Archery 10-ring full target face specification for the given diameter in cm
    /// (e.g., `122.0`, `80.0`, `60.0`, or `40.0`).
    pub fn wa_10_ring_full(diameter_cm: f64) -> Result<Self, ScorerError> {
        if !diameter_cm.is_finite() || diameter_cm <= 0.0 {
            return Err(ScorerError::InvalidTargetDiameter(diameter_cm));
        }

        let zones = vec![
            RingZone {
                label: ScoreLabel::X,
                points: 10,
                is_x: true,
                outer_radius_norm: 0.05,
                color: RingColor::Gold,
            },
            RingZone {
                label: ScoreLabel::Ten,
                points: 10,
                is_x: false,
                outer_radius_norm: 0.10,
                color: RingColor::Gold,
            },
            RingZone {
                label: ScoreLabel::Nine,
                points: 9,
                is_x: false,
                outer_radius_norm: 0.20,
                color: RingColor::Gold,
            },
            RingZone {
                label: ScoreLabel::Eight,
                points: 8,
                is_x: false,
                outer_radius_norm: 0.30,
                color: RingColor::Red,
            },
            RingZone {
                label: ScoreLabel::Seven,
                points: 7,
                is_x: false,
                outer_radius_norm: 0.40,
                color: RingColor::Red,
            },
            RingZone {
                label: ScoreLabel::Six,
                points: 6,
                is_x: false,
                outer_radius_norm: 0.50,
                color: RingColor::Blue,
            },
            RingZone {
                label: ScoreLabel::Five,
                points: 5,
                is_x: false,
                outer_radius_norm: 0.60,
                color: RingColor::Blue,
            },
            RingZone {
                label: ScoreLabel::Four,
                points: 4,
                is_x: false,
                outer_radius_norm: 0.70,
                color: RingColor::Black,
            },
            RingZone {
                label: ScoreLabel::Three,
                points: 3,
                is_x: false,
                outer_radius_norm: 0.80,
                color: RingColor::Black,
            },
            RingZone {
                label: ScoreLabel::Two,
                points: 2,
                is_x: false,
                outer_radius_norm: 0.90,
                color: RingColor::White,
            },
            RingZone {
                label: ScoreLabel::One,
                points: 1,
                is_x: false,
                outer_radius_norm: 1.00,
                color: RingColor::White,
            },
        ];

        Ok(Self {
            kind: TargetFaceKind::Wa10RingFull,
            name: format!("World Archery {diameter_cm} cm 10-Ring Full Face"),
            diameter_cm,
            line_half_width_norm: 0.0,
            zones,
        })
    }

    pub fn diameter_mm(&self) -> f64 {
        self.diameter_cm * 10.0
    }

    pub fn radius_mm(&self) -> f64 {
        self.diameter_cm * 5.0
    }

    /// Returns the ring label containing `r_norm`, awarding the inner zone on exact boundary contact.
    pub fn ring_for_radius(&self, r_norm: f64) -> ScoreLabel {
        let clamped = if r_norm < 0.0 { 0.0 } else { r_norm };
        for zone in &self.zones {
            if clamped <= zone.outer_radius_norm + self.line_half_width_norm {
                return zone.label;
            }
        }
        ScoreLabel::Miss
    }

    /// Returns all ring labels spanned between `inner` and `outer` (inclusive) in descending score order.
    pub fn rings_between(&self, inner: ScoreLabel, outer: ScoreLabel) -> Vec<ScoreLabel> {
        let mut ordered: Vec<ScoreLabel> = self.zones.iter().map(|z| z.label).collect();
        ordered.push(ScoreLabel::Miss);

        let pos_a = ordered.iter().position(|&l| l == inner);
        let pos_b = ordered.iter().position(|&l| l == outer);

        match (pos_a, pos_b) {
            (Some(a), Some(b)) => {
                let lo = a.min(b);
                let hi = a.max(b);
                ordered[lo..=hi].to_vec()
            }
            _ => vec![],
        }
    }
}
