#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    score_observations, AbstainReason, EntryPointObservation, ScoreLabel, ScorerError,
    ScoringConfig, ScoringMode, TargetFaceSpec, DEFAULT_SHAFT_DIAMETER_MM,
    MAX_WA_SHAFT_DIAMETER_MM,
};
use proptest::prelude::*;

fn obs(x: f64, y: f64, uncertainty: f64, confidence: f64) -> EntryPointObservation {
    EntryPointObservation {
        target_plane_xy: [x, y],
        radial_uncertainty_norm: uncertainty,
        confidence,
        upstream_abstain: None,
    }
}

#[test]
fn scores_confirmed_rings_and_orders_deterministically() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = ScoringConfig::default();
    assert_eq!(cfg.shaft_diameter_mm, DEFAULT_SHAFT_DIAMETER_MM);

    // Deliberately unordered observations well inside each ring
    let observations = vec![
        obs(1.08, 0.0, 0.0, 0.99),  // M
        obs(0.0, 0.075, 0.0, 0.99), // 10
        obs(0.55, 0.0, 0.0, 0.99),  // 5
        obs(0.02, 0.0, 0.0, 0.99),  // X
        obs(0.15, 0.0, 0.0, 0.99),  // 9
    ];

    let result = score_observations(
        &face,
        &cfg,
        ScoringMode::Single,
        vec!["test.jpg".to_string()],
        &observations,
    )
    .unwrap();

    let labels: Vec<ScoreLabel> = result.arrows.iter().map(|a| a.score).collect();
    assert_eq!(
        labels,
        vec![
            ScoreLabel::X,
            ScoreLabel::Ten,
            ScoreLabel::Nine,
            ScoreLabel::Five,
            ScoreLabel::Miss,
        ]
    );

    assert_eq!(result.summary.detected_count, 5);
    assert_eq!(result.summary.confirmed_count, 5);
    assert_eq!(result.summary.uncertain_count, 0);
    assert_eq!(result.summary.confirmed_total, 34);
    assert_eq!(result.summary.min_possible_total, 34);
    assert_eq!(result.summary.max_possible_total, 34);
    assert_eq!(result.summary.x_count, 1);
    assert_eq!(result.summary.ten_count, 2);
}

#[test]
fn line_cutter_promotes_to_inner_circle_when_shaft_touches_line() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    // 5.5mm shaft on 1220mm target => r_shaft_norm = 2.75 / 610.0 ~= 0.004508
    // Place arrow center at 0.103 (in ring 9, since ring 10 outer = 0.10),
    // inner edge = 0.103 - 0.004508 = 0.09849 <= 0.10 -> promotes to 10!
    // Place arrow center at 0.053 (in ring 10, since X outer = 0.05),
    // inner edge = 0.053 - 0.004508 = 0.04849 <= 0.05 -> promotes to X!
    let cfg = ScoringConfig::default();
    let observations = vec![obs(0.103, 0.0, 0.0005, 0.99), obs(0.053, 0.0, 0.0005, 0.99)];

    let result = score_observations(
        &face,
        &cfg,
        ScoringMode::Single,
        vec!["line_cutter.jpg".to_string()],
        &observations,
    )
    .unwrap();

    assert_eq!(result.arrows[0].score, ScoreLabel::X);
    assert!(result.arrows[0].is_x);
    assert_eq!(result.arrows[1].score, ScoreLabel::Ten);
    assert_eq!(result.summary.confirmed_total, 20);
}

#[test]
fn rejects_invalid_shaft_diameters() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    for bad in [0.0, -2.0, MAX_WA_SHAFT_DIAMETER_MM + 0.01, f64::NAN] {
        let cfg = ScoringConfig {
            shaft_diameter_mm: bad,
            ..ScoringConfig::default()
        };
        let err = score_observations(&face, &cfg, ScoringMode::Single, vec![], &[]).unwrap_err();
        assert!(matches!(err, ScorerError::InvalidShaftDiameter(_)));
    }
}

#[test]
fn uncertainty_straddling_boundary_emits_question_mark_and_candidates() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = ScoringConfig::default();

    // Inner edge ~ 0.1005 with +/- 0.004 uncertainty straddles 0.10 (10/9)
    // Inner edge ~ 0.0505 with +/- 0.004 uncertainty straddles 0.05 (X/10)
    let observations = vec![obs(0.105, 0.0, 0.004, 0.99), obs(0.055, 0.0, 0.004, 0.99)];

    let result = score_observations(
        &face,
        &cfg,
        ScoringMode::Single,
        vec!["ambiguous.jpg".to_string()],
        &observations,
    )
    .unwrap();

    assert_eq!(result.summary.confirmed_count, 0);
    assert_eq!(result.summary.uncertain_count, 2);
    assert_eq!(result.summary.confirmed_total, 0);
    assert_eq!(result.summary.min_possible_total, 19); // 9 + 10
    assert_eq!(result.summary.max_possible_total, 20); // 10 + 10

    for arrow in &result.arrows {
        assert_eq!(arrow.score, ScoreLabel::Uncertain);
        assert_eq!(arrow.points, None);
        assert!(!arrow.is_x);
        assert_eq!(
            arrow.abstain_reason,
            Some(AbstainReason::AmbiguousLineCutter)
        );
    }

    let candidates: Vec<Vec<ScoreLabel>> = result
        .arrows
        .iter()
        .filter_map(|a| a.candidate_scores.clone())
        .collect();
    assert!(candidates.contains(&vec![ScoreLabel::X, ScoreLabel::Ten]));
    assert!(candidates.contains(&vec![ScoreLabel::Ten, ScoreLabel::Nine]));
}

#[test]
fn upstream_abstentions_and_low_confidence_trigger_question_mark() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = ScoringConfig::default();

    let observations = vec![
        obs(0.25, 0.0, 0.0, 0.40), // LowDetectionConfidence
        EntryPointObservation {
            target_plane_xy: [0.35, 0.0],
            radial_uncertainty_norm: 0.0,
            confidence: 0.99,
            upstream_abstain: Some(AbstainReason::OccludedEntryPoint),
        },
    ];

    let result = score_observations(
        &face,
        &cfg,
        ScoringMode::Single,
        vec!["uncertain.jpg".to_string()],
        &observations,
    )
    .unwrap();

    assert_eq!(result.summary.uncertain_count, 2);
    assert_eq!(result.summary.min_possible_total, 0);
    assert_eq!(result.summary.max_possible_total, 20);
    let reasons: Vec<Option<AbstainReason>> =
        result.arrows.iter().map(|a| a.abstain_reason).collect();
    assert!(reasons.contains(&Some(AbstainReason::LowDetectionConfidence)));
    assert!(reasons.contains(&Some(AbstainReason::OccludedEntryPoint)));
}

#[test]
fn expected_arrows_pads_missing_and_warns_on_excess() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();

    // Fewer detected than expected (3 < 6)
    let cfg_less = ScoringConfig {
        expected_arrows: Some(6),
        ..ScoringConfig::default()
    };
    let obs_3 = vec![
        obs(0.15, 0.0, 0.0, 0.99), // 9
        obs(0.25, 0.0, 0.0, 0.99), // 8
        obs(0.35, 0.0, 0.0, 0.99), // 7
    ];
    let res_less = score_observations(
        &face,
        &cfg_less,
        ScoringMode::Single,
        vec!["fewer.jpg".to_string()],
        &obs_3,
    )
    .unwrap();

    assert_eq!(res_less.arrows.len(), 6);
    assert_eq!(res_less.summary.detected_count, 3);
    assert_eq!(res_less.summary.confirmed_count, 3);
    assert_eq!(res_less.summary.uncertain_count, 3);
    assert_eq!(res_less.summary.confirmed_total, 24);
    assert_eq!(res_less.summary.min_possible_total, 24);
    assert_eq!(res_less.summary.max_possible_total, 54);
    assert!(!res_less.warnings.is_empty());

    let missing_count = res_less
        .arrows
        .iter()
        .filter(|a| {
            a.abstain_reason == Some(AbstainReason::MissingExpectedArrow)
                && a.target_plane_xy.is_none()
        })
        .count();
    assert_eq!(missing_count, 3);

    // More detected than expected (3 > 2)
    let cfg_more = ScoringConfig {
        expected_arrows: Some(2),
        ..ScoringConfig::default()
    };
    let res_more = score_observations(
        &face,
        &cfg_more,
        ScoringMode::Single,
        vec!["excess.jpg".to_string()],
        &obs_3,
    )
    .unwrap();
    assert_eq!(res_more.arrows.len(), 3);
    assert_eq!(res_more.summary.detected_count, 3);
    assert!(!res_more.warnings.is_empty());
}

proptest! {
    #[test]
    fn score_is_monotone_in_radius_and_permutation_invariant(
        r1 in 0.0_f64..1.2,
        r2 in 0.0_f64..1.2,
        angle1 in 0.0_f64..std::f64::consts::TAU,
        angle2 in 0.0_f64..std::f64::consts::TAU,
    ) {
        let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
        let cfg = ScoringConfig::default();

        let o1 = obs(r1 * angle1.cos(), r1 * angle1.sin(), 0.0, 0.99);
        let o2 = obs(r2 * angle2.cos(), r2 * angle2.sin(), 0.0, 0.99);

        let a = score_observations(&face, &cfg, ScoringMode::Single, vec!["p.jpg".into()], &[o1.clone(), o2.clone()]).unwrap();
        let b = score_observations(&face, &cfg, ScoringMode::Single, vec!["p.jpg".into()], &[o2.clone(), o1.clone()]).unwrap();

        let json_a = serde_json::to_string(&a).unwrap();
        let json_b = serde_json::to_string(&b).unwrap();
        prop_assert_eq!(json_a, json_b);

        if r1 <= r2 {
            let p1 = score_observations(&face, &cfg, ScoringMode::Single, vec![], &[o1]).unwrap().arrows[0].points.unwrap();
            let p2 = score_observations(&face, &cfg, ScoringMode::Single, vec![], &[o2]).unwrap().arrows[0].points.unwrap();
            prop_assert!(p1 >= p2);
        }
    }
}
