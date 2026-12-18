#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    fuse_multi_angle_observations, render_multi_angle_debug_overlay, score_multi_angle,
    AbstainReason, ArrowDetectConfig, ClassicalArrowDetector, MultiAngleConfig, ScoreLabel,
    ScoringConfig, ScoringMode, TargetDetectConfig, TargetFaceSpec, ViewArrowObservation,
    ViewObservationSet, CANONICAL_RECTIFIED_SIZE,
};
use image::{Rgb, RgbImage};

#[derive(Clone, Copy)]
struct Arrow3D {
    entry_xy: [f64; 2],
    tail_xyz: [f64; 3],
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

fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / n, v[1] / n, v[2] / n]
}

fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn dist_to_seg_2d(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> (f64, f64) {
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

fn render_3d_pinhole_view(cam_pos: [f64; 3], arrows: &[Arrow3D]) -> RgbImage {
    let w = 720u32;
    let h = 960u32;
    let focal = 840.0;
    let cx = 360.0;
    let cy = 480.0;

    let forward = normalize3([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let right = normalize3(cross3(forward, [0.0, 1.0, 0.0]));
    let down = cross3(right, forward);

    let project = |p: [f64; 3]| -> [f64; 2] {
        let rel = [p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2]];
        let xc = dot3(rel, right);
        let yc = dot3(rel, down);
        let zc = dot3(rel, forward);
        [cx + focal * (xc / zc), cy + focal * (yc / zc)]
    };

    let unproject_plane_z0 = |u: f64, v: f64| -> Option<[f64; 2]> {
        let dx = (u - cx) / focal;
        let dy = (v - cy) / focal;
        let ray = [
            right[0] * dx + down[0] * dy + forward[0],
            right[1] * dx + down[1] * dy + forward[1],
            right[2] * dx + down[2] * dy + forward[2],
        ];
        if ray[2].abs() < 1e-9 {
            return None;
        }
        let s = -cam_pos[2] / ray[2];
        if s <= 0.0 {
            return None;
        }
        Some([cam_pos[0] + s * ray[0], cam_pos[1] + s * ray[1]])
    };

    let proj_arrows: Vec<([f64; 2], [f64; 2], [f64; 2])> = arrows
        .iter()
        .map(|a| {
            let e_uv = project([a.entry_xy[0], a.entry_xy[1], 0.0]);
            let t_uv = project(a.tail_xyz);
            let s_uv = project([a.entry_xy[0] + 0.22, a.entry_xy[1] + 0.28, 0.0]);
            (e_uv, t_uv, s_uv)
        })
        .collect();

    let mut img = RgbImage::from_pixel(w, h, Rgb([110, 125, 110]));
    for v in 0..h {
        for u in 0..w {
            let uf = u as f64;
            let vf = v as f64;
            let mut rgb = if let Some([x, y]) = unproject_plane_z0(uf, vf) {
                if x.abs() <= 1.15 && y.abs() <= 1.15 {
                    let r = x.hypot(y);
                    let mut c = color_for_radius(r);
                    for ring_r in [
                        0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
                    ] {
                        if (r - ring_r).abs() < 0.004 {
                            c = [45, 45, 48];
                        }
                    }
                    c
                } else {
                    [110, 125, 110]
                }
            } else {
                [110, 125, 110]
            };

            // Cast shadows on target face
            for &(e_uv, _, s_uv) in &proj_arrows {
                let (sd, _) = dist_to_seg_2d(uf, vf, e_uv[0], e_uv[1], s_uv[0], s_uv[1]);
                if sd <= 2.6 {
                    rgb = [
                        (rgb[0] as f64 * 0.58) as u8,
                        (rgb[1] as f64 * 0.58) as u8,
                        (rgb[2] as f64 * 0.58) as u8,
                    ];
                }
            }

            // Projected 3D shafts, white vanes, and orange nocks
            for &(e_uv, t_uv, _) in &proj_arrows {
                let (d, t) = dist_to_seg_2d(uf, vf, e_uv[0], e_uv[1], t_uv[0], t_uv[1]);
                if d <= 2.8 {
                    rgb = [22, 22, 25];
                } else if (0.72..=0.93).contains(&t) && d <= 8.2 {
                    rgb = [242, 242, 245];
                }
                if (uf - t_uv[0]).hypot(vf - t_uv[1]) <= 6.2 {
                    rgb = [250, 95, 20];
                }
            }

            img.put_pixel(u, v, Rgb(rgb));
        }
    }

    img
}

#[test]
fn fuses_agreeing_views_and_reduces_line_cutter_uncertainty() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig::default();
    let multi_cfg = MultiAngleConfig::default();

    // Ring 10 boundary = 0.10, shaft radius = 2.75 / 610 = 0.004508
    // At x = 0.095: r_outer_edge = 0.095 - 0.004508 = 0.090492 (margin to 0.10 is 0.0095).
    // Individual view uncertainty 0.013 straddles 0.10 (`AmbiguousLineCutter`), while
    // agreeing two-view inverse-variance fusion shrinks uncertainty below 0.0095 -> confirmed Ten!
    let views = vec![
        ViewObservationSet {
            source_image: "left.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.0950, 0.000],
                tail_xy_norm: Some([0.22, -0.10]),
                radial_uncertainty_norm: 0.0125,
                confidence: 0.96,
                upstream_abstain: None,
            }],
        },
        ViewObservationSet {
            source_image: "right.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.0954, 0.001],
                tail_xy_norm: Some([-0.04, -0.11]),
                radial_uncertainty_norm: 0.0125,
                confidence: 0.97,
                upstream_abstain: None,
            }],
        },
    ];

    let out = fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &views).unwrap();
    assert_eq!(out.result.mode, ScoringMode::MultiAngle);
    assert_eq!(out.result.arrows.len(), 1);
    assert_eq!(out.result.arrows[0].score, ScoreLabel::Ten);
    assert_eq!(out.result.arrows[0].abstain_reason, None);
    assert!(out.fused_arrows[0].radial_uncertainty_norm < 0.0095);
}

#[test]
fn resolves_single_view_occlusion_using_unobstructed_second_view() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig::default();
    let multi_cfg = MultiAngleConfig::default();

    // View 0 occluded, View 1 clear -> resolved to Nine
    let mixed = vec![
        ViewObservationSet {
            source_image: "occ.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.165, -0.02],
                tail_xy_norm: Some([0.32, -0.18]),
                radial_uncertainty_norm: 0.016,
                confidence: 0.55,
                upstream_abstain: Some(AbstainReason::OccludedEntryPoint),
            }],
        },
        ViewObservationSet {
            source_image: "clear.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.150, 0.00],
                tail_xy_norm: Some([0.02, -0.16]),
                radial_uncertainty_norm: 0.007,
                confidence: 0.98,
                upstream_abstain: None,
            }],
        },
    ];
    let resolved = fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &mixed).unwrap();
    assert_eq!(resolved.result.arrows[0].score, ScoreLabel::Nine);
    assert_eq!(resolved.result.arrows[0].abstain_reason, None);

    // Both occluded -> stays '?' (OccludedEntryPoint)
    let both_occ = vec![
        mixed[0].clone(),
        ViewObservationSet {
            source_image: "occ2.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.152, -0.01],
                tail_xy_norm: Some([0.02, -0.16]),
                radial_uncertainty_norm: 0.016,
                confidence: 0.55,
                upstream_abstain: Some(AbstainReason::OccludedEntryPoint),
            }],
        },
    ];
    let unresolved =
        fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &both_occ).unwrap();
    assert_eq!(unresolved.result.arrows[0].score, ScoreLabel::Uncertain);
    assert_eq!(
        unresolved.result.arrows[0].abstain_reason,
        Some(AbstainReason::OccludedEntryPoint)
    );
}

#[test]
fn emits_multi_angle_conflict_with_candidates_when_views_disagree() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig::default();
    let multi_cfg = MultiAngleConfig::default();

    // Confident Nine (r = 0.18) vs confident Eight (r = 0.22) within association radius (0.045)
    let conflict = vec![
        ViewObservationSet {
            source_image: "v0.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.180, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.004,
                confidence: 0.97,
                upstream_abstain: None,
            }],
        },
        ViewObservationSet {
            source_image: "v1.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.220, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.004,
                confidence: 0.97,
                upstream_abstain: None,
            }],
        },
    ];

    let out = fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &conflict).unwrap();
    assert_eq!(out.result.arrows.len(), 1);
    let arrow = &out.result.arrows[0];
    assert_eq!(arrow.score, ScoreLabel::Uncertain);
    assert_eq!(
        arrow.abstain_reason,
        Some(AbstainReason::MultiAngleConflict)
    );
    assert_eq!(
        arrow.candidate_scores,
        Some(vec![ScoreLabel::Nine, ScoreLabel::Eight])
    );
    assert_eq!(out.result.summary.min_possible_total, 8);
    assert_eq!(out.result.summary.max_possible_total, 9);
}

#[test]
fn abstains_on_unmatched_single_view_detection_by_default() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig::default();
    let multi_cfg = MultiAngleConfig::default();

    let views = vec![
        ViewObservationSet {
            source_image: "v0.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.15, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.006,
                confidence: 0.95,
                upstream_abstain: None,
            }],
        },
        ViewObservationSet {
            source_image: "v1.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![],
        },
    ];

    let out = fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &views).unwrap();
    assert_eq!(out.result.arrows.len(), 1);
    assert_eq!(out.result.arrows[0].score, ScoreLabel::Uncertain);
    assert_eq!(
        out.result.arrows[0].abstain_reason,
        Some(AbstainReason::LowDetectionConfidence)
    );
}

#[test]
fn propagates_severe_target_distortion_and_handles_mixed_view_distortion() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig::default();
    let multi_cfg = MultiAngleConfig {
        require_cross_view_support: false,
        ..MultiAngleConfig::default()
    };

    // Both distorted -> SevereTargetDistortion
    let both_bad = vec![
        ViewObservationSet {
            source_image: "bad0.jpg".into(),
            severe_target_distortion: true,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.14, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.01,
                confidence: 0.95,
                upstream_abstain: None,
            }],
        },
        ViewObservationSet {
            source_image: "bad1.jpg".into(),
            severe_target_distortion: true,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.14, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.01,
                confidence: 0.95,
                upstream_abstain: None,
            }],
        },
    ];
    let bad_out =
        fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &both_bad).unwrap();
    assert_eq!(bad_out.result.arrows[0].score, ScoreLabel::Uncertain);
    assert_eq!(
        bad_out.result.arrows[0].abstain_reason,
        Some(AbstainReason::SevereTargetDistortion)
    );

    // Mixed: bad view is ignored so its shifted [0.25, 0.0] does not poison clean [0.15, 0.0]
    let mixed = vec![
        ViewObservationSet {
            source_image: "clean.jpg".into(),
            severe_target_distortion: false,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 0,
                entry_xy_norm: [0.15, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.005,
                confidence: 0.97,
                upstream_abstain: None,
            }],
        },
        ViewObservationSet {
            source_image: "bad.jpg".into(),
            severe_target_distortion: true,
            warnings: vec![],
            observations: vec![ViewArrowObservation {
                view_index: 1,
                entry_xy_norm: [0.25, 0.0],
                tail_xy_norm: None,
                radial_uncertainty_norm: 0.02,
                confidence: 0.95,
                upstream_abstain: None,
            }],
        },
    ];
    let mixed_out = fuse_multi_angle_observations(&face, &scoring_cfg, &multi_cfg, &mixed).unwrap();
    assert_eq!(mixed_out.result.arrows[0].score, ScoreLabel::Nine);
    assert!(
        mixed_out
            .result
            .warnings
            .iter()
            .any(|w| w.contains("distorted")),
        "expected warning excluding distorted view, got {:?}",
        mixed_out.result.warnings
    );
}

#[test]
fn end_to_end_3d_multi_angle_pipeline_scores_real_parallax_views_and_renders_overlay() {
    let arrows = [
        Arrow3D {
            entry_xy: [0.16, 0.02],
            tail_xyz: [0.22, -0.18, 0.38],
        },
        Arrow3D {
            entry_xy: [-0.28, 0.35],
            tail_xyz: [-0.28, 0.16, 0.38],
        },
    ];
    let img_left = render_3d_pinhole_view([-0.75, -0.25, 2.8], &arrows);
    let img_right = render_3d_pinhole_view([0.75, -0.25, 2.8], &arrows);

    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let scoring_cfg = ScoringConfig {
        expected_arrows: Some(3),
        ..ScoringConfig::default()
    };

    let lr = score_multi_angle(
        &[
            (&img_left, "left.png".into()),
            (&img_right, "right.png".into()),
        ],
        &face,
        &scoring_cfg,
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &MultiAngleConfig::default(),
        &ClassicalArrowDetector,
    )
    .unwrap();

    assert_eq!(lr.result.mode, ScoringMode::MultiAngle);
    assert_eq!(lr.result.arrows.len(), 3);
    assert_eq!(lr.result.arrows[0].score, ScoreLabel::Nine);
    assert_eq!(lr.result.arrows[1].score, ScoreLabel::Six);
    assert_eq!(lr.result.arrows[2].score, ScoreLabel::Uncertain);
    assert_eq!(
        lr.result.arrows[2].abstain_reason,
        Some(AbstainReason::MissingExpectedArrow)
    );
    assert_eq!(lr.result.summary.confirmed_total, 15);
    assert!(lr
        .fused_arrows
        .iter()
        .all(|f| f.ray_intersection_xy_norm.is_some()));

    let overlay = render_multi_angle_debug_overlay(&lr, &face);
    assert_eq!(
        overlay.dimensions(),
        (CANONICAL_RECTIFIED_SIZE, CANONICAL_RECTIFIED_SIZE)
    );

    // View-order permutation invariance
    let rl = score_multi_angle(
        &[
            (&img_right, "right.png".into()),
            (&img_left, "left.png".into()),
        ],
        &face,
        &scoring_cfg,
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &MultiAngleConfig::default(),
        &ClassicalArrowDetector,
    )
    .unwrap();
    assert_eq!(lr.result.arrows, rl.result.arrows);
    assert_eq!(lr.result.summary, rl.result.summary);

    // Byte-identical JSON determinism
    let lr2 = score_multi_angle(
        &[
            (&img_left, "left.png".into()),
            (&img_right, "right.png".into()),
        ],
        &face,
        &scoring_cfg,
        &TargetDetectConfig::default(),
        &ArrowDetectConfig::default(),
        &MultiAngleConfig::default(),
        &ClassicalArrowDetector,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_string(&lr.result).unwrap(),
        serde_json::to_string(&lr2.result).unwrap()
    );
}
