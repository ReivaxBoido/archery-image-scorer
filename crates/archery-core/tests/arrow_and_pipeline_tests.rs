#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    render_scored_debug_overlay, score_image, AbstainReason, ArrowDetectConfig,
    ClassicalArrowDetector, Homography, ScoreLabel, ScoringConfig, ScoringMode, TargetDetectConfig,
    TargetFaceSpec, CANONICAL_RECTIFIED_SIZE,
};
use image::{Rgb, RgbImage};

#[derive(Clone, Copy)]
struct SynthArrow {
    entry_xy: [f64; 2],
    tail_xy: [f64; 2],
    has_nock_and_vanes: bool,
    has_shadow: bool,
}

fn color_for_radius(r: f64) -> [u8; 3] {
    if r <= 0.20 {
        [240, 210, 25]
    } else if r <= 0.40 {
        [205, 35, 35]
    } else if r <= 0.60 {
        [30, 145, 215]
    } else if r <= 0.80 {
        [28, 28, 32]
    } else if r <= 1.00 {
        [235, 235, 238]
    } else {
        [215, 218, 222]
    }
}

fn dist_to_segment(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
    let dx = bx - ax;
    let dy = by - ay;
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-9 {
        return ((px - ax).hypot(py - ay), 0.0);
    }
    let t = (((px - ax) * dx + (py - ay) * dy) / len2).clamp(0.0, 1.0);
    let qx = ax + t * dx;
    let qy = ay + t * dy;
    ((px - qx).hypot(py - qy), t)
}

fn render_synthetic_target_with_arrows(arrows: &[SynthArrow]) -> RgbImage {
    let w = 720u32;
    let h = 960u32;
    let target_pts = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let image_pts: Vec<[f64; 2]> = target_pts
        .iter()
        .map(|&[x, y]| {
            let denom = 1.0 + 0.06 * x - 0.04 * y;
            [
                360.0 + (260.0 * x + 12.0 * y) / denom,
                480.0 + (270.0 * y) / denom,
            ]
        })
        .collect();
    let gt = Homography::from_correspondences(&target_pts, &image_pts).unwrap();

    let mut img = RgbImage::from_pixel(w, h, Rgb([110, 125, 110]));
    for v in 0..h {
        for u in 0..w {
            let Some([x, y]) = gt.image_to_target([u as f64, v as f64]) else {
                continue;
            };
            if x.abs() > 1.15 || y.abs() > 1.15 {
                continue;
            }
            let r = x.hypot(y);
            let mut rgb = color_for_radius(r);

            // Printed dividing hairlines
            for ring_r in [
                0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
            ] {
                if (r - ring_r).abs() < 0.004 {
                    rgb = [45, 45, 48];
                }
            }

            // Punctures on gold
            if r < 0.18 && ((u * 13 + v * 7) % 101 == 0) {
                rgb = [38, 34, 24];
            }

            // Draw cast shadows first (translucent darkening sharing entry vertex)
            for a in arrows {
                if a.has_shadow {
                    let sx = a.entry_xy[0] + 0.24;
                    let sy = a.entry_xy[1] + 0.34;
                    let (sd, _) = dist_to_segment(x, y, a.entry_xy[0], a.entry_xy[1], sx, sy);
                    if sd < 0.009 {
                        rgb = [
                            (rgb[0] as f64 * 0.58) as u8,
                            (rgb[1] as f64 * 0.58) as u8,
                            (rgb[2] as f64 * 0.58) as u8,
                        ];
                    }
                }
            }

            // Draw opaque carbon shafts, white vanes, and orange nocks
            for a in arrows {
                let (d, t) = dist_to_segment(
                    x,
                    y,
                    a.entry_xy[0],
                    a.entry_xy[1],
                    a.tail_xy[0],
                    a.tail_xy[1],
                );
                if d < 0.0095 {
                    rgb = [22, 22, 25];
                }
                if a.has_nock_and_vanes {
                    // White fletching vanes near t in [0.76, 0.93]
                    if (0.76..=0.93).contains(&t) && (0.0095..0.028).contains(&d) {
                        rgb = [242, 242, 245];
                    }
                    // Bright orange nock tip at tail
                    let dn = (x - a.tail_xy[0]).hypot(y - a.tail_xy[1]);
                    if dn < 0.020 {
                        rgb = [250, 95, 20];
                    }
                }
            }

            img.put_pixel(u, v, Rgb(rgb));
        }
    }

    img
}

#[test]
fn scores_entry_points_not_nocks_and_rejects_cast_shadows() {
    // 4 well-separated angled arrows:
    // - Entry X (0.02, 0.01) -> nock over ring 7 (-0.34, -0.10)
    // - Entry 9 (0.14, -0.05) -> nock over ring 5 (-0.28, -0.45)
    // - Entry 7 (0.05, 0.34) -> nock over ring 4 (0.45, 0.55)
    // - Entry 5 (-0.48, 0.24) -> nock over ring 3 (-0.75, 0.08)
    let arrows = [
        SynthArrow {
            entry_xy: [0.02, 0.01],
            tail_xy: [-0.34, -0.10],
            has_nock_and_vanes: true,
            has_shadow: true,
        },
        SynthArrow {
            entry_xy: [0.14, -0.05],
            tail_xy: [-0.28, -0.45],
            has_nock_and_vanes: true,
            has_shadow: true,
        },
        SynthArrow {
            entry_xy: [0.05, 0.34],
            tail_xy: [0.45, 0.55],
            has_nock_and_vanes: true,
            has_shadow: true,
        },
        SynthArrow {
            entry_xy: [-0.48, 0.24],
            tail_xy: [-0.75, 0.08],
            has_nock_and_vanes: true,
            has_shadow: true,
        },
    ];

    let img = render_synthetic_target_with_arrows(&arrows);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["synth.png".into()],
    )
    .unwrap();

    let scores: Vec<ScoreLabel> = artifacts.result.arrows.iter().map(|a| a.score).collect();
    assert_eq!(
        scores,
        vec![
            ScoreLabel::X,
            ScoreLabel::Nine,
            ScoreLabel::Seven,
            ScoreLabel::Five,
        ]
    );
    assert_eq!(artifacts.result.summary.confirmed_total, 31);
    assert_eq!(artifacts.result.summary.x_count, 1);

    let debug = render_scored_debug_overlay(&artifacts, &face);
    assert_eq!(
        debug.dimensions(),
        (CANONICAL_RECTIFIED_SIZE, CANONICAL_RECTIFIED_SIZE)
    );

    // Byte-identical determinism
    let artifacts2 = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["synth.png".into()],
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&artifacts.result).unwrap(),
        serde_json::to_string(&artifacts2.result).unwrap()
    );
}

#[test]
fn abstains_with_question_mark_on_crossing_occlusion_and_ambiguous_polarity() {
    // Arrow 1 has clear nock & entry at (0.14, 0.00) -> 9
    // Arrow 2 crosses right over Arrow 1's entry tip -> OccludedEntryPoint
    // Arrow 3 is standalone at (-0.30, 0.10)..(-0.55, 0.30) with NO nock/vanes -> LowDetectionConfidence
    let arrows = [
        SynthArrow {
            entry_xy: [0.14, 0.00],
            tail_xy: [0.46, -0.18],
            has_nock_and_vanes: true,
            has_shadow: false,
        },
        SynthArrow {
            entry_xy: [0.22, 0.25],
            tail_xy: [0.06, -0.25],
            has_nock_and_vanes: true,
            has_shadow: false,
        },
        SynthArrow {
            entry_xy: [-0.30, 0.10],
            tail_xy: [-0.55, 0.30],
            has_nock_and_vanes: false,
            has_shadow: false,
        },
    ];

    let img = render_synthetic_target_with_arrows(&arrows);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["occluded.png".into()],
    )
    .unwrap();

    let reasons: Vec<Option<AbstainReason>> = artifacts
        .result
        .arrows
        .iter()
        .map(|a| a.abstain_reason)
        .collect();
    assert!(
        reasons.contains(&Some(AbstainReason::OccludedEntryPoint)),
        "expected OccludedEntryPoint in {reasons:?}"
    );
    assert!(
        reasons.contains(&Some(AbstainReason::LowDetectionConfidence)),
        "expected LowDetectionConfidence in {reasons:?}"
    );
}

#[test]
fn expected_arrows_pads_missing_detections_in_end_to_end_pipeline() {
    let arrows = [SynthArrow {
        entry_xy: [0.15, 0.02],
        tail_xy: [0.48, -0.22],
        has_nock_and_vanes: true,
        has_shadow: false,
    }];
    let img = render_synthetic_target_with_arrows(&arrows);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig {
        expected_arrows: Some(3),
        ..ScoringConfig::default()
    };
    let artifacts = score_image(
        &img,
        &face,
        &scoring_cfg,
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["one.png".into()],
    )
    .unwrap();

    assert_eq!(artifacts.result.arrows.len(), 3);
    assert_eq!(artifacts.result.summary.confirmed_count, 1);
    assert_eq!(artifacts.result.summary.uncertain_count, 2);
}

#[test]
fn abstains_rather_than_misscoring_outer_white_on_black_ring_entry() {
    // Arrow enters Black ring 3 at [-0.72, 0.18] from tail in outer White at [-0.95, 0.25].
    // Must either trace into Black (score Three) or abstain (Uncertain), never call One or Two.
    let arrows = [SynthArrow {
        entry_xy: [-0.72, 0.18],
        tail_xy: [-0.95, 0.25],
        has_nock_and_vanes: true,
        has_shadow: false,
    }];
    let img = render_synthetic_target_with_arrows(&arrows);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["black_entry.png".into()],
    )
    .unwrap();

    for arrow in &artifacts.result.arrows {
        assert!(
            matches!(arrow.score, ScoreLabel::Three | ScoreLabel::Uncertain),
            "unexpected score {:?} with reason {:?} on Black-ring entry",
            arrow.score,
            arrow.abstain_reason
        );
    }
}

#[derive(Clone, Copy)]
struct CustomSynthArrow {
    entry_xy: [f64; 2],
    tail_xy: [f64; 2],
    shaft_rgb: [u8; 3],
    vane_rgb: Option<[u8; 3]>,
    nock_rgb: Option<[u8; 3]>,
    glare_t_range: Option<(f64, f64, [u8; 3])>,
}

fn render_custom_target(arrows: &[CustomSynthArrow], hole_centers: &[[f64; 2]]) -> RgbImage {
    let w = 720u32;
    let h = 960u32;
    let target_pts = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let image_pts: Vec<[f64; 2]> = target_pts
        .iter()
        .map(|&[x, y]| {
            let denom = 1.0 + 0.06 * x - 0.04 * y;
            [
                360.0 + (260.0 * x + 12.0 * y) / denom,
                480.0 + (270.0 * y) / denom,
            ]
        })
        .collect();
    let gt = Homography::from_correspondences(&target_pts, &image_pts).unwrap();

    let mut img = RgbImage::from_pixel(w, h, Rgb([110, 125, 110]));
    for v in 0..h {
        for u in 0..w {
            let Some([x, y]) = gt.image_to_target([u as f64, v as f64]) else {
                continue;
            };
            if x.abs() > 1.15 || y.abs() > 1.15 {
                continue;
            }
            let r = x.hypot(y);
            let mut rgb = color_for_radius(r);

            for ring_r in [
                0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
            ] {
                if (r - ring_r).abs() < 0.004 {
                    rgb = [45, 45, 48];
                }
            }

            for &[hx, hy] in hole_centers {
                if (x - hx).hypot(y - hy) < 0.011 {
                    rgb = [25, 22, 18];
                }
            }

            for a in arrows {
                let (d, t) = dist_to_segment(
                    x,
                    y,
                    a.entry_xy[0],
                    a.entry_xy[1],
                    a.tail_xy[0],
                    a.tail_xy[1],
                );
                if d < 0.0095 {
                    rgb = a.shaft_rgb;
                    if let Some((t0, t1, glare_rgb)) = a.glare_t_range {
                        if (t0..=t1).contains(&t) {
                            rgb = glare_rgb;
                        }
                    }
                }
                if let Some(vane) = a.vane_rgb {
                    if (0.76..=0.93).contains(&t) && (0.0095..0.028).contains(&d) {
                        rgb = vane;
                    }
                }
                if let Some(nock) = a.nock_rgb {
                    let dn = (x - a.tail_xy[0]).hypot(y - a.tail_xy[1]);
                    if dn < 0.020 {
                        rgb = nock;
                    }
                }
            }

            img.put_pixel(u, v, Rgb(rgb));
        }
    }

    img
}

#[test]
fn abstains_or_traces_past_specular_glare_on_shaft_crossing_ring_boundary() {
    // Reproduces ext_06 #1:6 failure mode: shaft enters red 7 at [-0.25, -0.25] (r ~= 0.354),
    // exits outer white [-0.85, -0.50], and has a bright reddish glare band right across r ~= 0.38..0.46.
    // Must NEVER emit a wrong confirmed ScoreLabel::Six.
    let arrows = [CustomSynthArrow {
        entry_xy: [-0.25, -0.25],
        tail_xy: [-0.96, -0.58],
        shaft_rgb: [22, 22, 25],
        vane_rgb: None,
        nock_rgb: None,
        glare_t_range: Some((0.00, 0.18, [175, 90, 90])),
    }];
    let img = render_custom_target(&arrows, &[]);
    let face = TargetFaceSpec::wa_10_ring_full(60.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["glare_7_6.png".into()],
    )
    .unwrap();

    for arrow in &artifacts.result.arrows {
        assert!(
            matches!(arrow.score, ScoreLabel::Seven | ScoreLabel::Uncertain),
            "expected Seven or Uncertain past glare band, got {:?} (reason {:?}, xy {:?})",
            arrow.score,
            arrow.abstain_reason,
            arrow.target_plane_xy
        );
    }
}

#[test]
fn scores_arrows_with_non_orange_neon_green_and_pink_fletchings() {
    let arrows = [
        CustomSynthArrow {
            entry_xy: [0.02, 0.01],
            tail_xy: [-0.36, -0.14],
            shaft_rgb: [24, 24, 28],
            vane_rgb: Some([245, 50, 175]),
            nock_rgb: Some([50, 245, 50]),
            glare_t_range: None,
        },
        CustomSynthArrow {
            entry_xy: [0.18, 0.30],
            tail_xy: [0.50, 0.56],
            shaft_rgb: [24, 24, 28],
            vane_rgb: Some([240, 240, 45]),
            nock_rgb: Some([50, 245, 50]),
            glare_t_range: None,
        },
    ];
    let img = render_custom_target(&arrows, &[]);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["neon_fletching.png".into()],
    )
    .unwrap();

    let scores: Vec<ScoreLabel> = artifacts.result.arrows.iter().map(|a| a.score).collect();
    assert_eq!(
        scores,
        vec![ScoreLabel::X, ScoreLabel::Seven],
        "arrows={:?}",
        artifacts.result.arrows
    );
}

#[test]
fn detects_chromatic_brown_gold_shafts_with_colored_vanes() {
    let arrows = [
        CustomSynthArrow {
            entry_xy: [-0.14, 0.04],
            tail_xy: [-0.52, 0.34],
            shaft_rgb: [145, 110, 48],
            vane_rgb: Some([60, 220, 75]),
            nock_rgb: Some([235, 235, 55]),
            glare_t_range: None,
        },
        CustomSynthArrow {
            entry_xy: [0.18, -0.18],
            tail_xy: [0.56, -0.42],
            shaft_rgb: [145, 110, 48],
            vane_rgb: Some([60, 220, 75]),
            nock_rgb: Some([235, 235, 55]),
            glare_t_range: None,
        },
    ];
    let img = render_custom_target(&arrows, &[]);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["brown_shafts.png".into()],
    )
    .unwrap();

    assert!(
        !artifacts.result.arrows.is_empty(),
        "expected chromatic brown/gold shafts to be detected"
    );
    for arrow in &artifacts.result.arrows {
        assert!(
            matches!(
                arrow.score,
                ScoreLabel::Nine | ScoreLabel::Eight | ScoreLabel::Uncertain
            ),
            "unexpected confirmed score {:?} on brown/gold shafts (xy {:?})",
            arrow.score,
            arrow.target_plane_xy
        );
    }
    assert!(
        artifacts.result.summary.confirmed_count >= 1,
        "expected at least one confirmed score on clear chromatic shafts, got {:?}",
        artifacts.result.arrows
    );
}

#[test]
fn rejects_worn_hole_clusters_without_arrows() {
    // 14 small worn puncture clusters across gold, red, blue, and white with zero arrows
    let holes = [
        [-0.08, -0.05],
        [-0.05, -0.04],
        [-0.02, -0.03],
        [0.04, 0.06],
        [0.07, 0.08],
        [0.24, 0.12],
        [0.27, 0.13],
        [0.30, 0.14],
        [-0.36, 0.25],
        [-0.33, 0.27],
        [-0.48, -0.22],
        [-0.45, -0.20],
        [0.44, -0.44],
        [0.86, 0.18],
    ];
    let img = render_custom_target(&[], &holes);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["holes_only.png".into()],
    )
    .unwrap();

    assert_eq!(artifacts.result.summary.confirmed_count, 0);
    assert!(
        artifacts.result.arrows.is_empty(),
        "expected zero arrow detections on worn-hole-only target, got {:?}",
        artifacts.result.arrows
    );
}

#[test]
fn never_confirms_backwards_outward_exiting_tail_as_outer_ring_score() {
    // Arrow enters Gold 10 at [0.02, -0.07] with tail exiting past ring 1 into outer White [-0.95, 0.24].
    // White vanes/nock on white background + punctures around gold must never flip polarity to confirm 1 or 2.
    let arrows = [CustomSynthArrow {
        entry_xy: [0.02, -0.07],
        tail_xy: [-0.95, 0.24],
        shaft_rgb: [24, 24, 28],
        vane_rgb: Some([238, 238, 240]),
        nock_rgb: Some([238, 238, 240]),
        glare_t_range: None,
    }];
    let punctures = [[0.05, -0.04], [-0.03, -0.08], [0.08, 0.03], [-0.06, 0.04]];
    let img = render_custom_target(&arrows, &punctures);
    let face = TargetFaceSpec::wa_10_ring_full(60.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["outward_exit_guard.png".into()],
    )
    .unwrap();

    for arrow in &artifacts.result.arrows {
        assert!(
            matches!(
                arrow.score,
                ScoreLabel::Ten | ScoreLabel::X | ScoreLabel::Uncertain
            ),
            "unexpected backwards-flipped or wrong score {:?} (reason {:?}, xy {:?})",
            arrow.score,
            arrow.abstain_reason,
            arrow.target_plane_xy
        );
    }
}

#[test]
fn traces_or_abstains_on_warm_brown_shaft_entering_gold_x() {
    // Warm dark-brown shaft entering X ([0.01, 0.01]) from tail in red/blue ([-0.45, 0.35]).
    // Must either trace into X/10 or abstain as Uncertain — never confirm a truncated Nine.
    let arrows = [CustomSynthArrow {
        entry_xy: [0.01, 0.01],
        tail_xy: [-0.45, 0.35],
        shaft_rgb: [105, 82, 32],
        vane_rgb: Some([230, 230, 55]),
        nock_rgb: Some([60, 235, 70]),
        glare_t_range: None,
    }];
    let img = render_custom_target(&arrows, &[]);
    let face = TargetFaceSpec::wa_10_ring_full(60.0).unwrap();
    let artifacts = score_image(
        &img,
        &face,
        &ScoringConfig::default(),
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &ClassicalArrowDetector,
        ScoringMode::Single,
        vec!["warm_brown_x.png".into()],
    )
    .unwrap();

    for arrow in &artifacts.result.arrows {
        assert!(
            matches!(
                arrow.score,
                ScoreLabel::X | ScoreLabel::Ten | ScoreLabel::Uncertain
            ),
            "expected X, Ten, or Uncertain on warm brown shaft, got {:?} (reason {:?}, xy {:?})",
            arrow.score,
            arrow.abstain_reason,
            arrow.target_plane_xy
        );
    }
}
