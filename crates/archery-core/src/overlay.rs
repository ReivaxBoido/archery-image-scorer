use image::{Rgb, RgbImage};

use crate::geometry::{rectify_image, Homography};
use crate::target_detect::{CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX};
use crate::target_face::TargetFaceSpec;

/// Renders detected concentric WA target rings and center crosshair onto a copy of `source`.
pub fn render_target_debug_overlay(
    source: &RgbImage,
    homography: &Homography,
    face: &TargetFaceSpec,
) -> RgbImage {
    let mut canvas = source.clone();

    for zone in &face.zones {
        let color = if zone.is_x {
            Rgb([0, 255, 255]) // Cyan for X-ring
        } else if (zone.outer_radius_norm - 0.20).abs() < 1e-6
            || (zone.outer_radius_norm - 0.40).abs() < 1e-6
            || (zone.outer_radius_norm - 0.60).abs() < 1e-6
            || (zone.outer_radius_norm - 0.80).abs() < 1e-6
            || (zone.outer_radius_norm - 1.00).abs() < 1e-6
        {
            Rgb([0, 255, 110]) // Bright green for major color boundaries
        } else {
            Rgb([255, 0, 210]) // Magenta for inner subdivisions
        };

        draw_projected_ring(&mut canvas, homography, zone.outer_radius_norm, color);
    }

    if let Some([cx, cy]) = homography.target_to_image([0.0, 0.0]) {
        draw_crosshair(&mut canvas, cx, cy, 14, Rgb([0, 255, 255]));
    }

    canvas
}

/// Rectifies `source` to `1024x1024` canonical target space and optionally overlays reference rings.
pub fn render_rectified_target(
    source: &RgbImage,
    homography: &Homography,
    face: &TargetFaceSpec,
    draw_rings: bool,
) -> RgbImage {
    let mut canvas = rectify_image(
        source,
        homography,
        CANONICAL_RECTIFIED_SIZE,
        CANONICAL_RING1_RADIUS_PX,
    );

    if draw_rings {
        let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
        for zone in &face.zones {
            let radius_px = zone.outer_radius_norm * CANONICAL_RING1_RADIUS_PX;
            let color = if zone.is_x {
                Rgb([0, 255, 255])
            } else {
                Rgb([0, 240, 100])
            };
            draw_canonical_circle(&mut canvas, center, center, radius_px, color);
        }
        draw_crosshair(&mut canvas, center, center, 12, Rgb([0, 255, 255]));
    }

    canvas
}

fn draw_projected_ring(
    canvas: &mut RgbImage,
    homography: &Homography,
    radius_norm: f64,
    color: Rgb<u8>,
) {
    let segments = 240usize;
    let mut prev: Option<[f64; 2]> = None;

    for i in 0..=segments {
        let theta = (i as f64 / segments as f64) * std::f64::consts::TAU;
        let pt = homography.target_to_image([radius_norm * theta.cos(), radius_norm * theta.sin()]);
        if let (Some(a), Some(b)) = (prev, pt) {
            draw_line(canvas, a[0], a[1], b[0], b[1], color);
        }
        prev = pt;
    }
}

fn draw_canonical_circle(canvas: &mut RgbImage, cx: f64, cy: f64, radius_px: f64, color: Rgb<u8>) {
    let segments = 360usize;
    let mut prev = [cx + radius_px, cy];
    for i in 1..=segments {
        let theta = (i as f64 / segments as f64) * std::f64::consts::TAU;
        let next = [cx + radius_px * theta.cos(), cy + radius_px * theta.sin()];
        draw_line(canvas, prev[0], prev[1], next[0], next[1], color);
        prev = next;
    }
}

fn draw_crosshair(canvas: &mut RgbImage, cx: f64, cy: f64, arm: i32, color: Rgb<u8>) {
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;
    draw_line(
        canvas,
        f64::from(icx - arm),
        f64::from(icy),
        f64::from(icx + arm),
        f64::from(icy),
        color,
    );
    draw_line(
        canvas,
        f64::from(icx),
        f64::from(icy - arm),
        f64::from(icx),
        f64::from(icy + arm),
        color,
    );
}

fn draw_line(canvas: &mut RgbImage, x0: f64, y0: f64, x1: f64, y1: f64, color: Rgb<u8>) {
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;

    let mut ix0 = x0.round() as i32;
    let mut iy0 = y0.round() as i32;
    let ix1 = x1.round() as i32;
    let iy1 = y1.round() as i32;

    if (ix0 < -w && ix1 < -w)
        || (ix0 > 2 * w && ix1 > 2 * w)
        || (iy0 < -h && iy1 < -h)
        || (iy0 > 2 * h && iy1 > 2 * h)
    {
        return;
    }

    let dx = (ix1 - ix0).abs();
    let sx = if ix0 < ix1 { 1 } else { -1 };
    let dy = -(iy1 - iy0).abs();
    let sy = if iy0 < iy1 { 1 } else { -1 };
    let mut err = dx + dy;

    for _ in 0..((dx - dy) + 2) {
        if ix0 >= 0 && ix0 < w && iy0 >= 0 && iy0 < h {
            canvas.put_pixel(ix0 as u32, iy0 as u32, color);
        }
        if ix0 == ix1 && iy0 == iy1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            ix0 += sx;
        }
        if e2 <= dx {
            err += dx;
            iy0 += sy;
        }
    }
}
