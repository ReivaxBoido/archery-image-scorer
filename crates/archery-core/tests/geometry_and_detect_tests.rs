#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use archery_core::{
    detect_target_geometry, rectify_image, render_rectified_target, render_target_debug_overlay,
    Homography, ScorerError, TargetDetectConfig, TargetFaceSpec, CANONICAL_RECTIFIED_SIZE,
    CANONICAL_RING1_RADIUS_PX,
};
use image::{Rgb, RgbImage};
use nalgebra::Matrix3;
use proptest::prelude::*;

#[derive(Default)]
struct SyntheticTargetOptions {
    punctures: bool,
    arrow_shafts_and_shadows: bool,
    blue_distractor: bool,
    severe_wave_distortion: bool,
}

fn color_for_radius(r: f64) -> [u8; 3] {
    if r <= 0.20 {
        [240, 210, 25] // Gold
    } else if r <= 0.40 {
        [205, 35, 35] // Red
    } else if r <= 0.60 {
        [30, 145, 215] // Blue
    } else if r <= 0.80 {
        [28, 28, 32] // Black
    } else if r <= 1.00 {
        [235, 235, 238] // White
    } else {
        [215, 218, 222] // Outer target paper
    }
}

fn render_synthetic_wa_target(
    width: u32,
    height: u32,
    gt_target_to_image: &Homography,
    opts: &SyntheticTargetOptions,
) -> RgbImage {
    let mut img = RgbImage::from_pixel(width, height, Rgb([110, 125, 110]));
    let inv = Matrix3::from_row_slice(
        &gt_target_to_image
            .image_to_target
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
    );

    for v in 0..height {
        for u in 0..width {
            let p = inv * nalgebra::Vector3::new(u as f64, v as f64, 1.0);
            if p.z.abs() < 1e-6 {
                continue;
            }
            let mut x = p.x / p.z;
            let mut y = p.y / p.z;

            if opts.severe_wave_distortion {
                x += 0.10 * (y * 6.0).sin();
                y += 0.10 * (x * 6.0).cos();
            }

            if x.abs() <= 1.15 && y.abs() <= 1.15 {
                let r = x.hypot(y);
                let mut rgb = color_for_radius(r);

                // Printed dividing hairlines at WA intervals
                for ring_r in [
                    0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
                ] {
                    if (r - ring_r).abs() < 0.004 {
                        rgb = [45, 45, 48];
                    }
                }

                // Simulated sunlight vs tree shadow band across lower-right half
                if opts.arrow_shafts_and_shadows
                    && (u as f64 * 0.4 + v as f64 * 0.8) > (width as f64 * 0.55)
                {
                    rgb = [
                        (rgb[0] as f64 * 0.68) as u8,
                        (rgb[1] as f64 * 0.68) as u8,
                        (rgb[2] as f64 * 0.68) as u8,
                    ];
                }

                // Simulated dark gold punctures
                if opts.punctures && r < 0.18 && ((u * 13 + v * 7) % 97 == 0) {
                    rgb = [35, 30, 20];
                }

                // Simulated crossing dark arrow shafts + orange nocks
                if opts.arrow_shafts_and_shadows {
                    let d1 = ((y - (0.4 * x - 0.15)).abs())
                        * (if x > -0.5 && x < 0.7 { 1.0 } else { 99.0 });
                    let d2 = ((y - (-0.6 * x + 0.22)).abs())
                        * (if x > -0.6 && x < 0.5 { 1.0 } else { 99.0 });
                    if d1 < 0.012 || d2 < 0.012 {
                        rgb = [22, 22, 25];
                    }
                }

                img.put_pixel(u, v, Rgb(rgb));
            }
        }
    }

    // Blue barrel distractor at bottom-center outside the target face
    if opts.blue_distractor {
        for v in (height * 82 / 100)..height {
            for u in (width * 25 / 100)..(width * 75 / 100) {
                img.put_pixel(u, v, Rgb([28, 130, 210]));
            }
        }
    }

    img
}

fn perspective_homography(
    cx: f64,
    cy: f64,
    scale_x: f64,
    scale_y: f64,
    skew: f64,
    persp_x: f64,
    persp_y: f64,
) -> Homography {
    let target_pts = [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    let image_pts: Vec<[f64; 2]> = target_pts
        .iter()
        .map(|&[x, y]| {
            let denom = 1.0 + persp_x * x + persp_y * y;
            let u = cx + (scale_x * x + skew * y) / denom;
            let v = cy + (scale_y * y) / denom;
            [u, v]
        })
        .collect();
    Homography::from_correspondences(&target_pts, &image_pts).unwrap()
}

#[test]
fn homography_dlt_and_rectification_round_trip_cleanly() {
    let gt = perspective_homography(360.0, 420.0, 240.0, 260.0, 18.0, 0.08, -0.06);
    for &[x, y] in &[
        [0.0, 0.0],
        [0.20, 0.0],
        [0.0, -0.40],
        [-0.55, 0.35],
        [0.80, -0.20],
    ] {
        let uv = gt.target_to_image([x, y]).unwrap();
        let back = gt.image_to_target(uv).unwrap();
        assert!((back[0] - x).abs() < 1e-6);
        assert!((back[1] - y).abs() < 1e-6);
    }

    let img = render_synthetic_wa_target(720, 960, &gt, &SyntheticTargetOptions::default());
    let rect = rectify_image(
        &img,
        &gt,
        CANONICAL_RECTIFIED_SIZE,
        CANONICAL_RING1_RADIUS_PX,
    );
    assert_eq!(rect.width(), CANONICAL_RECTIFIED_SIZE);
    assert_eq!(rect.height(), CANONICAL_RECTIFIED_SIZE);

    // Center pixel (512, 512) should be bright Gold
    let center = rect.get_pixel(512, 512);
    assert!(center[0] > 180 && center[1] > 160 && center[2] < 80);
}

#[test]
fn detects_skewed_target_within_radial_tolerance_and_renders_overlays() {
    let gt = perspective_homography(360.0, 480.0, 250.0, 275.0, 22.0, 0.10, -0.07);
    let img = render_synthetic_wa_target(720, 960, &gt, &SyntheticTargetOptions::default());
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = TargetDetectConfig::default();

    let report = detect_target_geometry(&img, &face, &cfg).unwrap();
    assert!(!report.severe_target_distortion);
    assert!(
        report.inlier_rmse_norm <= 0.015,
        "inlier_rmse_norm too high: {}",
        report.inlier_rmse_norm
    );

    // Verify recovered homography maps true target test points within < 0.008 radial error
    for angle in [0.0_f64, 0.9, 2.1, 3.7, 5.1] {
        for r in [0.20_f64, 0.40, 0.60, 0.80] {
            let x = r * angle.cos();
            let y = r * angle.sin();
            let uv = gt.target_to_image([x, y]).unwrap();
            let est_xy = report.homography.image_to_target(uv).unwrap();
            let est_r = est_xy[0].hypot(est_xy[1]);
            assert!(
                (est_r - r).abs() < 0.008,
                "radial error too large at r={r}: est={est_r}"
            );
        }
    }

    let debug_img = render_target_debug_overlay(&img, &report.homography, &face);
    assert_eq!(debug_img.dimensions(), img.dimensions());
    let rect_img = render_rectified_target(&img, &report.homography, &face, true);
    assert_eq!(
        rect_img.dimensions(),
        (CANONICAL_RECTIFIED_SIZE, CANONICAL_RECTIFIED_SIZE)
    );
}

#[test]
fn detects_target_with_cropped_outer_rings_punctures_shadows_and_blue_distractor() {
    // Shift & zoom so outer white rings (1 & 2) clip on left and right edges (like test_data)
    let gt = perspective_homography(345.0, 440.0, 390.0, 405.0, 14.0, 0.06, -0.04);
    let opts = SyntheticTargetOptions {
        punctures: true,
        arrow_shafts_and_shadows: true,
        blue_distractor: true,
        severe_wave_distortion: false,
    };
    let img = render_synthetic_wa_target(720, 960, &gt, &opts);
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = TargetDetectConfig::default();

    let report = detect_target_geometry(&img, &face, &cfg).unwrap();
    assert!(
        report.warnings.iter().any(|w| w.contains("cropped")),
        "expected cropped outer ring warning, got: {:?}",
        report.warnings
    );

    let uv = gt.target_to_image([0.35, -0.25]).unwrap();
    let est_xy = report.homography.image_to_target(uv).unwrap();
    let err = (est_xy[0] - 0.35).hypot(est_xy[1] + 0.25);
    assert!(err < 0.015, "point localization error too large: {err}");
}

#[test]
fn rejects_blank_image_and_flags_severe_distortion() {
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = TargetDetectConfig::default();

    let blank = RgbImage::from_pixel(640, 480, Rgb([128, 128, 128]));
    let err = detect_target_geometry(&blank, &face, &cfg).unwrap_err();
    assert!(matches!(err, ScorerError::TargetDetectionFailed(_)));

    let gt = perspective_homography(360.0, 480.0, 250.0, 260.0, 0.0, 0.0, 0.0);
    let opts = SyntheticTargetOptions {
        severe_wave_distortion: true,
        ..SyntheticTargetOptions::default()
    };
    let warped = render_synthetic_wa_target(720, 960, &gt, &opts);
    match detect_target_geometry(&warped, &face, &cfg) {
        Ok(report) => assert!(report.severe_target_distortion),
        Err(ScorerError::TargetDetectionFailed(_)) => {}
        Err(other) => panic!("unexpected error: {other}"),
    }
}

#[test]
fn target_detection_is_byte_identical_across_runs() {
    let gt = perspective_homography(360.0, 480.0, 240.0, 260.0, 12.0, 0.07, -0.05);
    let img = render_synthetic_wa_target(720, 960, &gt, &SyntheticTargetOptions::default());
    let face = TargetFaceSpec::wa_10_ring_full(122.0).unwrap();
    let cfg = TargetDetectConfig::default();

    let r1 = detect_target_geometry(&img, &face, &cfg).unwrap();
    let r2 = detect_target_geometry(&img, &face, &cfg).unwrap();
    assert_eq!(
        serde_json::to_string(&r1).unwrap(),
        serde_json::to_string(&r2).unwrap()
    );
}

proptest! {
    #[test]
    fn homography_round_trips_arbitrary_interior_points(
        x in -0.9_f64..0.9,
        y in -0.9_f64..0.9,
    ) {
        let h = perspective_homography(400.0, 400.0, 220.0, 230.0, 15.0, 0.08, -0.05);
        let uv = h.target_to_image([x, y]).unwrap();
        let back = h.image_to_target(uv).unwrap();
        prop_assert!((back[0] - x).abs() < 1e-6);
        prop_assert!((back[1] - y).abs() < 1e-6);
    }
}
