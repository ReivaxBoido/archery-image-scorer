#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{RingColor, ScoreLabel, ScorerError, TargetFaceKind, TargetFaceSpec};

#[test]
fn wa_10_ring_full_has_exact_radii_and_colors() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).expect("valid 122 cm target");
    assert_eq!(face.kind, TargetFaceKind::Wa10RingFull);
    assert_eq!(face.diameter_cm, 122.0);
    assert_eq!(face.zones.len(), 11);

    let expected = [
        (ScoreLabel::X, 10, true, 0.05, RingColor::Gold),
        (ScoreLabel::Ten, 10, false, 0.10, RingColor::Gold),
        (ScoreLabel::Nine, 9, false, 0.20, RingColor::Gold),
        (ScoreLabel::Eight, 8, false, 0.30, RingColor::Red),
        (ScoreLabel::Seven, 7, false, 0.40, RingColor::Red),
        (ScoreLabel::Six, 6, false, 0.50, RingColor::Blue),
        (ScoreLabel::Five, 5, false, 0.60, RingColor::Blue),
        (ScoreLabel::Four, 4, false, 0.70, RingColor::Black),
        (ScoreLabel::Three, 3, false, 0.80, RingColor::Black),
        (ScoreLabel::Two, 2, false, 0.90, RingColor::White),
        (ScoreLabel::One, 1, false, 1.00, RingColor::White),
    ];

    for (zone, (label, pts, is_x, r, color)) in face.zones.iter().zip(expected.iter()) {
        assert_eq!(zone.label, *label);
        assert_eq!(zone.points, *pts);
        assert_eq!(zone.is_x, *is_x);
        assert!((zone.outer_radius_norm - *r).abs() < 1e-9);
        assert_eq!(zone.color, *color);
    }

    assert_eq!(face.ring_for_radius(0.0), ScoreLabel::X);
    assert_eq!(face.ring_for_radius(0.049), ScoreLabel::X);
    assert_eq!(face.ring_for_radius(0.08), ScoreLabel::Ten);
    assert_eq!(face.ring_for_radius(0.95), ScoreLabel::One);
    assert_eq!(face.ring_for_radius(1.05), ScoreLabel::Miss);
}

#[test]
fn wa_10_ring_full_rejects_invalid_diameters() {
    for bad in [0.0, -40.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = TargetFaceSpec::wa_10_ring_full(bad).unwrap_err();
        assert!(matches!(err, ScorerError::InvalidTargetDiameter(_)));
    }
}

#[test]
fn rings_between_lists_descending_spanned_rings() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    assert_eq!(
        face.rings_between(ScoreLabel::X, ScoreLabel::Ten),
        vec![ScoreLabel::X, ScoreLabel::Ten]
    );
    assert_eq!(
        face.rings_between(ScoreLabel::One, ScoreLabel::Miss),
        vec![ScoreLabel::One, ScoreLabel::Miss]
    );
}
