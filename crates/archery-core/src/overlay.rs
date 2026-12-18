use image::{Rgb, RgbImage};

use crate::geometry::{rectify_image, Homography};
use crate::pipeline::{MultiAngleArtifacts, ScoredImageArtifacts};
use crate::schema::ScoreLabel;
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
            Rgb([0, 255, 255])
        } else if (zone.outer_radius_norm - 0.20).abs() < 1e-6
            || (zone.outer_radius_norm - 0.40).abs() < 1e-6
            || (zone.outer_radius_norm - 0.60).abs() < 1e-6
            || (zone.outer_radius_norm - 0.80).abs() < 1e-6
            || (zone.outer_radius_norm - 1.00).abs() < 1e-6
        {
            Rgb([0, 255, 110])
        } else {
            Rgb([255, 0, 210])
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
        draw_canonical_rings(&mut canvas, face);
    }

    canvas
}

/// Renders an annotated `1024x1024` scored debug overlay showing WA rings, detected shafts,
/// entry-point reticles, `#id:score` labels, and highlighted `?` uncertainty badges.
pub fn render_scored_debug_overlay(
    artifacts: &ScoredImageArtifacts,
    face: &TargetFaceSpec,
) -> RgbImage {
    let mut canvas = artifacts.rectified.clone();
    draw_canonical_rings(&mut canvas, face);

    for det in &artifacts.detected_arrows {
        draw_line(
            &mut canvas,
            det.entry_px_rectified[0],
            det.entry_px_rectified[1],
            det.tail_px_rectified[0],
            det.tail_px_rectified[1],
            Rgb([0, 220, 255]),
        );
        draw_crosshair(
            &mut canvas,
            det.tail_px_rectified[0],
            det.tail_px_rectified[1],
            4,
            Rgb([255, 70, 220]),
        );
    }

    draw_scored_arrows_and_header(&mut canvas, &artifacts.result, "TOT");

    canvas
}

/// Renders a multi-angle composited debug overlay combining valid view pixels, per-view shaft rays,
/// fused entry-point reticles, `#id:score` labels, and a `MA TOT` summary badge.
pub fn render_multi_angle_debug_overlay(
    artifacts: &MultiAngleArtifacts,
    face: &TargetFaceSpec,
) -> RgbImage {
    let size = CANONICAL_RECTIFIED_SIZE;
    let mut canvas = RgbImage::from_pixel(size, size, Rgb([32, 32, 32]));

    // Composite non-OOB (!= [32, 32, 32]) pixels across views
    if !artifacts.views.is_empty() {
        for y in 0..size {
            for x in 0..size {
                let mut r_sum = 0u32;
                let mut g_sum = 0u32;
                let mut b_sum = 0u32;
                let mut count = 0u32;
                for view in &artifacts.views {
                    let px = view.rectified.get_pixel(x, y).0;
                    if px != [32, 32, 32] {
                        r_sum += u32::from(px[0]);
                        g_sum += u32::from(px[1]);
                        b_sum += u32::from(px[2]);
                        count += 1;
                    }
                }
                if let (Some(r), Some(g), Some(b)) = (
                    r_sum.checked_div(count),
                    g_sum.checked_div(count),
                    b_sum.checked_div(count),
                ) {
                    canvas.put_pixel(x, y, Rgb([r as u8, g as u8, b as u8]));
                }
            }
        }
    }

    draw_canonical_rings(&mut canvas, face);

    let view_palette = [
        Rgb([0, 220, 255]),
        Rgb([255, 90, 220]),
        Rgb([90, 180, 255]),
        Rgb([255, 200, 70]),
    ];
    for (idx, view) in artifacts.views.iter().enumerate() {
        let color = view_palette[idx % view_palette.len()];
        for det in &view.detected_arrows {
            draw_line(
                &mut canvas,
                det.entry_px_rectified[0],
                det.entry_px_rectified[1],
                det.tail_px_rectified[0],
                det.tail_px_rectified[1],
                color,
            );
            draw_crosshair(
                &mut canvas,
                det.tail_px_rectified[0],
                det.tail_px_rectified[1],
                4,
                color,
            );
        }
    }

    draw_scored_arrows_and_header(&mut canvas, &artifacts.result, "MA TOT");

    canvas
}

fn draw_scored_arrows_and_header(
    canvas: &mut RgbImage,
    result: &crate::schema::ScoringResult,
    prefix: &str,
) {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    for arrow in &result.arrows {
        let Some([nx, ny]) = arrow.target_plane_xy else {
            continue;
        };
        let px = center + nx * CANONICAL_RING1_RADIUS_PX;
        let py = center + ny * CANONICAL_RING1_RADIUS_PX;
        let is_uncertain = arrow.score == ScoreLabel::Uncertain;

        let badge_color = if is_uncertain {
            Rgb([255, 175, 0])
        } else {
            Rgb([60, 255, 90])
        };

        draw_canonical_circle(canvas, px, py, 6.0, badge_color);
        if is_uncertain {
            draw_canonical_circle(canvas, px, py, 9.0, Rgb([255, 45, 45]));
        }
        draw_crosshair(canvas, px, py, 5, badge_color);

        let label = format!("#{}:{}", arrow.id, arrow.score.as_str());
        let lx = (px as i32 + 10).clamp(4, CANONICAL_RECTIFIED_SIZE as i32 - 80);
        let ly = (py as i32 - 14).clamp(4, CANONICAL_RECTIFIED_SIZE as i32 - 20);
        draw_text_badge(canvas, lx, ly, &label, badge_color);
    }

    let summary_text = if result.summary.uncertain_count > 0 {
        format!(
            "{prefix} {} ({}-{}) ?:{}",
            result.summary.confirmed_total,
            result.summary.min_possible_total,
            result.summary.max_possible_total,
            result.summary.uncertain_count
        )
    } else {
        format!(
            "{prefix} {} X:{} 10:{}",
            result.summary.confirmed_total, result.summary.x_count, result.summary.ten_count
        )
    };
    draw_text_badge(canvas, 12, 12, &summary_text, Rgb([255, 255, 255]));
}

fn draw_canonical_rings(canvas: &mut RgbImage, face: &TargetFaceSpec) {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    for zone in &face.zones {
        let radius_px = zone.outer_radius_norm * CANONICAL_RING1_RADIUS_PX;
        let color = if zone.is_x {
            Rgb([0, 255, 255])
        } else {
            Rgb([0, 240, 100])
        };
        draw_canonical_circle(canvas, center, center, radius_px, color);
    }
    draw_crosshair(canvas, center, center, 12, Rgb([0, 255, 255]));
}

fn draw_text_badge(canvas: &mut RgbImage, x: i32, y: i32, text: &str, fg: Rgb<u8>) {
    let scale = 2i32;
    let char_w = 5 * scale + scale;
    let bg_w = (text.len() as i32) * char_w + 6;
    let bg_h = 7 * scale + 6;
    let w = canvas.width() as i32;
    let h = canvas.height() as i32;

    for dy in 0..bg_h {
        let py = y + dy;
        if py < 0 || py >= h {
            continue;
        }
        for dx in 0..bg_w {
            let px = x + dx;
            if px >= 0 && px < w {
                canvas.put_pixel(px as u32, py as u32, Rgb([18, 18, 22]));
            }
        }
    }

    for (i, ch) in text.chars().enumerate() {
        let gx = x + 3 + (i as i32) * char_w;
        let gy = y + 3;
        let bitmap = glyph_5x7(ch);
        for (row, bits) in bitmap.iter().enumerate() {
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 == 1 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            let px = gx + col * scale + sx;
                            let py = gy + (row as i32) * scale + sy;
                            if px >= 0 && px < w && py >= 0 && py < h {
                                canvas.put_pixel(px as u32, py as u32, fg);
                            }
                        }
                    }
                }
            }
        }
    }
}

fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        'A' | 'a' => [0x04, 0x0A, 0x11, 0x11, 0x1F, 0x11, 0x11],
        'X' | 'x' => [0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11],
        'M' | 'm' => [0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11],
        'T' | 't' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
        'O' | 'o' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
        '?' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x00, 0x04],
        '#' => [0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A],
        ':' => [0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00],
        '-' => [0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00],
        '(' => [0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02],
        ')' => [0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08],
        _ => [0x00; 7],
    }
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
    let segments = 180usize;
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
