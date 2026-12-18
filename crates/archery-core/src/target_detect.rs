use std::cmp::Ordering;
use std::collections::VecDeque;

use image::imageops::{resize, FilterType};
use image::RgbImage;
use nalgebra::{Matrix3, SMatrix, SVector};
use rand::seq::SliceRandom;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::geometry::Homography;
use crate::schema::SCHEMA_VERSION;
use crate::target_face::{TargetFaceKind, TargetFaceSpec};

pub const DEFAULT_RANSAC_SEED: u64 = 0xA8C4_E810_0002;
pub const CANONICAL_RECTIFIED_SIZE: u32 = 1024;
pub const CANONICAL_RING1_RADIUS_PX: f64 = 460.0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetDetectConfig {
    pub ransac_seed: u64,
    pub max_work_dim: u32,
    pub border_margin_px: u32,
    pub distortion_p95_threshold: f64,
}

impl Default for TargetDetectConfig {
    fn default() -> Self {
        Self {
            ransac_seed: DEFAULT_RANSAC_SEED,
            max_work_dim: 960,
            border_margin_px: 8,
            distortion_p95_threshold: 0.025,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryStats {
    pub boundary: String,
    pub radius_norm: f64,
    pub inlier_count: usize,
    pub rmse_norm: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetGeometryReport {
    pub schema_version: String,
    pub target_face: TargetFaceKind,
    pub image_width: u32,
    pub image_height: u32,
    pub homography: Homography,
    pub center_px: [f64; 2],
    pub inlier_count: usize,
    pub inlier_rmse_norm: f64,
    pub inlier_p95_norm: f64,
    pub homography_uncertainty_norm: f64,
    pub angular_coverage: f64,
    pub severe_target_distortion: bool,
    pub detected_boundaries: Vec<BoundaryStats>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZoneColor {
    Gold,
    Red,
    Blue,
    Black,
    White,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct BoundarySample {
    u: f64,
    v: f64,
    target_r: f64,
    boundary_idx: usize,
    angle: f64,
}

const BOUNDARY_SPECS: [(&str, f64, ZoneColor, ZoneColor); 4] = [
    ("gold_red", 0.20, ZoneColor::Gold, ZoneColor::Red),
    ("red_blue", 0.40, ZoneColor::Red, ZoneColor::Blue),
    ("blue_black", 0.60, ZoneColor::Blue, ZoneColor::Black),
    ("black_white", 0.80, ZoneColor::Black, ZoneColor::White),
];

/// Localizes a World Archery 10-ring full target face in `image` and solves its projective homography.
pub fn detect_target_geometry(
    image: &RgbImage,
    face: &TargetFaceSpec,
    config: &TargetDetectConfig,
) -> Result<TargetGeometryReport, ScorerError> {
    if face.kind != TargetFaceKind::Wa10RingFull {
        return Err(ScorerError::TargetDetectionFailed(
            "only wa_10_ring_full is currently supported".to_string(),
        ));
    }

    let orig_w = image.width();
    let orig_h = image.height();
    if orig_w < 64 || orig_h < 64 {
        return Err(ScorerError::TargetDetectionFailed(
            "input image is too small for target detection".to_string(),
        ));
    }

    let max_dim = orig_w.max(orig_h);
    let (work_img, scale_x, scale_y) = if max_dim > config.max_work_dim {
        let ratio = f64::from(config.max_work_dim) / f64::from(max_dim);
        let work_w = ((f64::from(orig_w) * ratio).round() as u32).max(64);
        let work_h = ((f64::from(orig_h) * ratio).round() as u32).max(64);
        let resized = resize(image, work_w, work_h, FilterType::Triangle);
        (
            resized,
            f64::from(orig_w) / f64::from(work_w),
            f64::from(orig_h) / f64::from(work_h),
        )
    } else {
        (image.clone(), 1.0, 1.0)
    };

    let ww = work_img.width();
    let wh = work_img.height();
    let labels = classify_image(&work_img);

    let (coarse_cu, coarse_cv, coarse_red_r) = find_core_center(&labels, ww, wh)?;
    let coarse_r1 = (coarse_red_r / 0.40).max(40.0);

    let mut samples = extract_boundary_samples(
        &labels,
        ww,
        wh,
        coarse_cu,
        coarse_cv,
        coarse_red_r,
        config.border_margin_px,
    );

    if samples.len() < 30 {
        return Err(ScorerError::TargetDetectionFailed(format!(
            "insufficient boundary samples ({}) extracted around target core",
            samples.len()
        )));
    }

    let mut params = fit_homography_params(
        &samples,
        coarse_cu,
        coarse_cv,
        coarse_r1,
        config.ransac_seed,
    )?;

    // If solved center or scale shifted significantly from coarse estimate, re-extract rays once
    let mut solved_h_work = build_work_homography(coarse_cu, coarse_cv, coarse_r1, &params)?;
    if let Some([new_cu, new_cv]) = solved_h_work.target_to_image([0.0, 0.0]) {
        let refined_red_r =
            estimate_red_radius_px(&solved_h_work, [new_cu, new_cv]).unwrap_or(coarse_red_r);
        let shift = (new_cu - coarse_cu).hypot(new_cv - coarse_cv);
        let scale_diff = (refined_red_r - coarse_red_r).abs() / coarse_red_r.max(1.0);
        if shift > 6.0 || scale_diff > 0.12 {
            let refined_r1 = (refined_red_r / 0.40).max(40.0);
            let refined_samples = extract_boundary_samples(
                &labels,
                ww,
                wh,
                new_cu,
                new_cv,
                refined_red_r,
                config.border_margin_px,
            );
            if refined_samples.len() >= 40 {
                samples = refined_samples;
                params = fit_homography_params(
                    &samples,
                    new_cu,
                    new_cv,
                    refined_r1,
                    config.ransac_seed,
                )?;
                solved_h_work = build_work_homography(new_cu, new_cv, refined_r1, &params)?;
            }
        }
    }

    let full_h = solved_h_work.scaled(scale_x, scale_y)?;
    let center_px = full_h.target_to_image([0.0, 0.0]).ok_or_else(|| {
        ScorerError::TargetDetectionFailed("target center projected at infinity".to_string())
    })?;

    evaluate_fit_and_build_report(
        orig_w,
        orig_h,
        face.kind,
        config,
        &solved_h_work,
        full_h,
        center_px,
        &samples,
    )
}

fn classify_image(img: &RgbImage) -> Vec<ZoneColor> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let mut out = Vec::with_capacity(w * h);

    for px in img.pixels() {
        out.push(classify_rgb(px.0));
    }
    out
}

fn classify_rgb(rgb: [u8; 3]) -> ZoneColor {
    let r = f64::from(rgb[0]);
    let g = f64::from(rgb[1]);
    let b = f64::from(rgb[2]);

    let max_c = r.max(g).max(b);
    let min_c = r.min(g).min(b);
    let delta = max_c - min_c;

    if max_c <= 74.0 && delta <= 34.0 {
        return ZoneColor::Black;
    }

    if min_c >= 112.0 && delta <= 48.0 {
        return ZoneColor::White;
    }

    if delta < 22.0 {
        return ZoneColor::Other;
    }

    let sat = delta / max_c;
    if sat < 0.22 {
        return ZoneColor::Other;
    }

    // Standard HSV hue in degrees [0, 360)
    let mut hue = if (max_c - r).abs() < 1e-6 {
        60.0 * (((g - b) / delta).rem_euclid(6.0))
    } else if (max_c - g).abs() < 1e-6 {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };
    if hue < 0.0 {
        hue += 360.0;
    }

    if (36.0..=78.0).contains(&hue) && r > b + 28.0 && g > b + 24.0 && max_c >= 90.0 {
        ZoneColor::Gold
    } else if (!(22.0..=332.0).contains(&hue)) && r > g + 26.0 && r > b + 20.0 && r >= 80.0 {
        ZoneColor::Red
    } else if (182.0..=236.0).contains(&hue) && b > r + 24.0 && b >= g - 12.0 && max_c >= 65.0 {
        ZoneColor::Blue
    } else {
        ZoneColor::Other
    }
}

fn find_core_center(labels: &[ZoneColor], w: u32, h: u32) -> Result<(f64, f64, f64), ScorerError> {
    // Downsample label grid 2x with local Gold/Red priority to bridge small punctures
    let gw = (w / 2).max(1) as usize;
    let gh = (h / 2).max(1) as usize;
    let mut core_mask = vec![0u8; gw * gh]; // 1 = Gold, 2 = Red

    for gy in 0..gh {
        for gx in 0..gw {
            let mut gold = 0usize;
            let mut red = 0usize;
            for dy in 0..2 {
                for dx in 0..2 {
                    let x = (gx * 2 + dx).min(w as usize - 1);
                    let y = (gy * 2 + dy).min(h as usize - 1);
                    match labels[y * (w as usize) + x] {
                        ZoneColor::Gold => gold += 1,
                        ZoneColor::Red => red += 1,
                        _ => {}
                    }
                }
            }
            if gold > 0 && gold >= red {
                core_mask[gy * gw + gx] = 1;
            } else if red > 0 {
                core_mask[gy * gw + gx] = 2;
            }
        }
    }

    // Morphological closing (dilate r=3, erode r=3 on 2x grid) bridges arrow shafts,
    // punctures, and dividing hairlines so Gold+Red forms one unified core component.
    let dilated = dilate_core_mask(&core_mask, gw, gh, 3);
    let closed = erode_core_mask(&dilated, gw, gh, 3);

    let mut visited = vec![false; gw * gh];
    let mut best_score = 0.0_f64;
    let mut best_core: Option<(f64, f64, f64)> = None;

    for sy in 0..gh {
        for sx in 0..gw {
            let idx = sy * gw + sx;
            if closed[idx] == 0 || visited[idx] {
                continue;
            }

            let mut queue = VecDeque::new();
            queue.push_back((sx, sy));
            visited[idx] = true;

            let mut sum_x = 0usize;
            let mut sum_y = 0usize;
            let mut gold_cnt = 0usize;
            let mut red_cnt = 0usize;
            let mut gold_sum_x = 0usize;
            let mut gold_sum_y = 0usize;
            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;

            while let Some((cx, cy)) = queue.pop_front() {
                let cidx = cy * gw + cx;
                if closed[cidx] == 1 {
                    gold_cnt += 1;
                    gold_sum_x += cx;
                    gold_sum_y += cy;
                } else {
                    red_cnt += 1;
                }
                sum_x += cx;
                sum_y += cy;
                min_x = min_x.min(cx);
                max_x = max_x.max(cx);
                min_y = min_y.min(cy);
                max_y = max_y.max(cy);

                for (dx, dy) in [(-1_isize, 0), (1, 0), (0, -1), (0, 1)] {
                    let nx = cx as isize + dx;
                    let ny = cy as isize + dy;
                    if nx >= 0 && ny >= 0 && (nx as usize) < gw && (ny as usize) < gh {
                        let nux = nx as usize;
                        let nuy = ny as usize;
                        let nidx = nuy * gw + nux;
                        if closed[nidx] != 0 && !visited[nidx] {
                            visited[nidx] = true;
                            queue.push_back((nux, nuy));
                        }
                    }
                }
            }

            let total = gold_cnt + red_cnt;
            if total < 120 || gold_cnt < 20 || red_cnt < 20 {
                continue;
            }

            let gold_ratio = gold_cnt as f64 / total as f64;
            if !(0.06..=0.70).contains(&gold_ratio) {
                continue;
            }

            let bbox_w = (max_x - min_x + 1) as f64;
            let bbox_h = (max_y - min_y + 1) as f64;
            let fill = total as f64 / (bbox_w * bbox_h);
            let aspect = bbox_w.min(bbox_h) / bbox_w.max(bbox_h);
            if fill < 0.30 || aspect < 0.40 {
                continue;
            }

            // Use Gold centroid if dense, otherwise full core centroid, mapped back to work pixels
            let (cgx, cgy) = if gold_cnt >= 30 {
                (
                    gold_sum_x as f64 / gold_cnt as f64,
                    gold_sum_y as f64 / gold_cnt as f64,
                )
            } else {
                (sum_x as f64 / total as f64, sum_y as f64 / total as f64)
            };
            let cu = cgx * 2.0 + 0.5;
            let cv = cgy * 2.0 + 0.5;
            let red_r_px = (total as f64 / std::f64::consts::PI).sqrt() * 2.0;

            // Verify Blue ring presence around Red core so random red signs are ignored
            let blue_support = sample_blue_annulus_ratio(labels, w, h, cu, cv, red_r_px);
            if blue_support < 0.15 {
                continue;
            }

            let score = (total as f64) * fill * aspect * (0.5 + blue_support);
            if score > best_score {
                best_score = score;
                best_core = Some((cu, cv, red_r_px));
            }
        }
    }

    best_core.ok_or_else(|| {
        ScorerError::TargetDetectionFailed(
            "no valid World Archery Gold/Red/Blue concentric core found".to_string(),
        )
    })
}

fn sample_blue_annulus_ratio(
    labels: &[ZoneColor],
    w: u32,
    h: u32,
    cu: f64,
    cv: f64,
    red_r_px: f64,
) -> f64 {
    let mut hits = 0usize;
    let mut valid = 0usize;
    for deg in (0..360).step_by(10) {
        let th = f64::from(deg).to_radians();
        for frac in [1.18, 1.32] {
            let u = (cu + red_r_px * frac * th.cos()).round() as isize;
            let v = (cv + red_r_px * frac * th.sin()).round() as isize;
            if u >= 0 && v >= 0 && (u as u32) < w && (v as u32) < h {
                valid += 1;
                if labels[(v as usize) * (w as usize) + (u as usize)] == ZoneColor::Blue {
                    hits += 1;
                }
            }
        }
    }
    if valid == 0 {
        0.0
    } else {
        hits as f64 / valid as f64
    }
}

fn extract_boundary_samples(
    labels: &[ZoneColor],
    w: u32,
    h: u32,
    cu: f64,
    cv: f64,
    red_r_px: f64,
    border_margin: u32,
) -> Vec<BoundarySample> {
    let mut samples = Vec::new();
    let max_r = (red_r_px * 3.0).min(f64::from(w.max(h)));
    let margin = f64::from(border_margin);
    let max_u = f64::from(w) - margin;
    let max_v = f64::from(h) - margin;

    for deg in 0..360 {
        let angle = f64::from(deg).to_radians();
        let dx = angle.cos();
        let dy = angle.sin();

        let steps = (max_r.ceil() as usize).max(16);
        let mut ray_labels = Vec::with_capacity(steps);
        let mut ray_coords = Vec::with_capacity(steps);

        for s in 0..steps {
            let r = s as f64;
            let u = cu + r * dx;
            let v = cv + r * dy;
            if u < margin || v < margin || u >= max_u || v >= max_v {
                break;
            }
            let iu = u.round() as usize;
            let iv = v.round() as usize;
            if iu >= w as usize || iv >= h as usize {
                break;
            }
            ray_labels.push(labels[iv * (w as usize) + iu]);
            ray_coords.push((u, v, r));
        }

        if ray_labels.len() < 12 {
            continue;
        }

        let smoothed = smooth_ray_labels(&ray_labels);

        for (b_idx, &(_name, target_r, inner_c, outer_c)) in BOUNDARY_SPECS.iter().enumerate() {
            // Expected radial search window around nominal ratio
            let expected_px = red_r_px * (target_r / 0.40);
            let min_px = (expected_px * 0.45).max(3.0);
            let max_px = expected_px * 1.65;

            if let Some((u, v)) =
                find_transition(&smoothed, &ray_coords, inner_c, outer_c, min_px, max_px)
            {
                samples.push(BoundarySample {
                    u,
                    v,
                    target_r,
                    boundary_idx: b_idx,
                    angle,
                });
            }
        }
    }

    samples.sort_by(|a, b| {
        a.boundary_idx
            .cmp(&b.boundary_idx)
            .then_with(|| a.angle.total_cmp(&b.angle))
            .then_with(|| a.u.total_cmp(&b.u))
            .then_with(|| a.v.total_cmp(&b.v))
    });
    samples
}

fn smooth_ray_labels(raw: &[ZoneColor]) -> Vec<ZoneColor> {
    let n = raw.len();
    let mut out = vec![ZoneColor::Other; n];
    for i in 0..n {
        let lo = i.saturating_sub(2);
        let hi = (i + 2).min(n - 1);
        let mut counts = [0usize; 6];
        for &c in &raw[lo..=hi] {
            let idx = match c {
                ZoneColor::Gold => 0,
                ZoneColor::Red => 1,
                ZoneColor::Blue => 2,
                ZoneColor::Black => 3,
                ZoneColor::White => 4,
                ZoneColor::Other => 5,
            };
            counts[idx] += 1;
        }
        // Pick dominant non-Other color if >= 2 votes, else raw[i]
        let mut best_idx = 5usize;
        let mut best_cnt = 1usize;
        for (idx, &cnt) in counts[..5].iter().enumerate() {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_idx = idx;
            }
        }
        out[i] = match best_idx {
            0 => ZoneColor::Gold,
            1 => ZoneColor::Red,
            2 => ZoneColor::Blue,
            3 => ZoneColor::Black,
            4 => ZoneColor::White,
            _ => raw[i],
        };
    }
    out
}

fn find_transition(
    ray: &[ZoneColor],
    coords: &[(f64, f64, f64)],
    inner_c: ZoneColor,
    outer_c: ZoneColor,
    min_px: f64,
    max_px: f64,
) -> Option<(f64, f64)> {
    let n = ray.len();
    for i in 3..n.saturating_sub(4) {
        let r = coords[i].2;
        if r < min_px || r > max_px {
            continue;
        }
        if ray[i] != inner_c {
            continue;
        }
        let inner_ok = ray[i - 3..=i].iter().filter(|&&c| c == inner_c).count() >= 2;
        if !inner_ok {
            continue;
        }

        // Allow up to a 6px hairline/anti-alias gap (e.g. printed black dividing lines)
        let max_j = (i + 7).min(n.saturating_sub(3));
        for j in (i + 1)..max_j {
            if ray[j] == inner_c {
                // Still inside inner_c; let later i handle the actual edge
                break;
            }
            if ray[j] == outer_c {
                let outer_ok = ray[j..j + 3].iter().filter(|&&c| c == outer_c).count() >= 2;
                if outer_ok {
                    let (u0, v0, _) = coords[i];
                    let (u1, v1, _) = coords[j];
                    return Some(((u0 + u1) * 0.5, (v0 + v1) * 0.5));
                }
            }
        }
    }
    None
}

// 7-DOF gauge-fixed inverse homography parameters: [tx, ty, a00, a01, a11, px, py] (a10 = 0)
type Params7 = [f64; 7];

fn build_work_homography(
    cu: f64,
    cv: f64,
    s_px: f64,
    p: &Params7,
) -> Result<Homography, ScorerError> {
    let m_inv = Matrix3::new(p[2], p[3], p[0], 0.0, p[4], p[1], p[5], p[6], 1.0);
    let inv_s = 1.0 / s_px;
    let t_norm = Matrix3::new(
        inv_s,
        0.0,
        -cu * inv_s,
        0.0,
        inv_s,
        -cv * inv_s,
        0.0,
        0.0,
        1.0,
    );
    Homography::from_inverse_matrix(m_inv * t_norm)
}

fn eval_residual(u_norm: f64, v_norm: f64, target_r: f64, p: &Params7) -> Option<f64> {
    let w = p[5] * u_norm + p[6] * v_norm + 1.0;
    if !w.is_finite() || w <= 0.15 {
        return None;
    }
    let x = (p[2] * u_norm + p[3] * v_norm + p[0]) / w;
    let y = (p[4] * v_norm + p[1]) / w;
    let r = x.hypot(y);
    if r.is_finite() {
        Some(r - target_r)
    } else {
        None
    }
}

fn fit_homography_params(
    samples: &[BoundarySample],
    cu: f64,
    cv: f64,
    s_px: f64,
    seed: u64,
) -> Result<Params7, ScorerError> {
    let norm_pts: Vec<(f64, f64, f64)> = samples
        .iter()
        .map(|s| ((s.u - cu) / s_px, (s.v - cv) / s_px, s.target_r))
        .collect();

    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut indices: Vec<usize> = (0..norm_pts.len()).collect();

    // Stage 1: Deterministic RANSAC fitting 5-DOF affine model on minimal 10-point subsets
    let mut best_inliers = 0usize;
    let mut best_affine: Params7 = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];

    let iterations = 160;
    let sample_k = 10.min(norm_pts.len());

    for _ in 0..iterations {
        indices.shuffle(&mut rng);
        let subset: Vec<(f64, f64, f64)> =
            indices[..sample_k].iter().map(|&i| norm_pts[i]).collect();

        if let Some(cand) = solve_lm(&subset, [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 5, 0.025, 10) {
            let inliers = norm_pts
                .iter()
                .filter(|&&(un, vn, tr)| {
                    eval_residual(un, vn, tr, &cand).is_some_and(|e| e.abs() <= 0.035)
                })
                .count();
            if inliers > best_inliers {
                best_inliers = inliers;
                best_affine = cand;
            }
        }
    }

    if best_inliers < 20 {
        // Fallback to direct robust initialization from all samples
        best_affine = [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];
    }

    // Stage 2: Full 7-DOF projective Levenberg-Marquardt with Huber IRLS
    let mut p = solve_lm(&norm_pts, best_affine, 7, 0.020, 15).unwrap_or(best_affine);

    // Filter extreme outliers before tight Huber pass
    let trimmed: Vec<(f64, f64, f64)> = norm_pts
        .iter()
        .copied()
        .filter(|&(un, vn, tr)| eval_residual(un, vn, tr, &p).is_some_and(|e| e.abs() <= 0.06))
        .collect();

    if trimmed.len() >= 25 {
        if let Some(refined) = solve_lm(&trimmed, p, 7, 0.008, 20) {
            p = refined;
        }
    }

    Ok(p)
}

fn solve_lm(
    pts: &[(f64, f64, f64)],
    init: Params7,
    dof: usize,
    huber_delta: f64,
    max_iters: usize,
) -> Option<Params7> {
    let mut p = init;
    let mut lambda = 1e-2_f64;
    let eps = 1e-5_f64;

    let cost_fn = |cand: &Params7| -> Option<f64> {
        let mut total = 0.0;
        for &(un, vn, tr) in pts {
            let e = eval_residual(un, vn, tr, cand)?;
            let ae = e.abs();
            total += if ae <= huber_delta {
                0.5 * e * e
            } else {
                huber_delta * (ae - 0.5 * huber_delta)
            };
        }
        // Light regularization on projective tilt & scale sanity
        total += 1e-4 * (cand[5] * cand[5] + cand[6] * cand[6]);
        Some(total)
    };

    let mut cur_cost = cost_fn(&p)?;

    for _ in 0..max_iters {
        let mut jtj = SMatrix::<f64, 7, 7>::zeros();
        let mut jtr = SVector::<f64, 7>::zeros();

        for &(un, vn, tr) in pts {
            let e = eval_residual(un, vn, tr, &p)?;
            let w_huber = if e.abs() <= huber_delta {
                1.0
            } else {
                huber_delta / e.abs()
            };

            let mut j = SVector::<f64, 7>::zeros();
            for k in 0..dof {
                let mut p_eps = p;
                p_eps[k] += eps;
                let e_eps = eval_residual(un, vn, tr, &p_eps).unwrap_or(e);
                j[k] = (e_eps - e) / eps;
            }

            jtj += w_huber * (j * j.transpose());
            jtr += w_huber * e * j;
        }

        // Light damping & projective prior
        if dof == 7 {
            jtj[(5, 5)] += 1e-4;
            jtj[(6, 6)] += 1e-4;
            jtr[5] += 1e-4 * p[5];
            jtr[6] += 1e-4 * p[6];
        }

        for k in 0..7 {
            jtj[(k, k)] += lambda;
            if k >= dof {
                jtj[(k, k)] = 1.0;
                jtr[k] = 0.0;
            }
        }

        let Some(delta) = jtj.lu().solve(&(-jtr)) else {
            lambda *= 10.0;
            continue;
        };

        let mut cand = p;
        for k in 0..dof {
            cand[k] += delta[k];
        }

        if cand[2] < 0.15 || cand[2] > 6.0 || cand[4] < 0.15 || cand[4] > 6.0 {
            lambda *= 10.0;
            continue;
        }

        if let Some(new_cost) = cost_fn(&cand) {
            if new_cost < cur_cost {
                let rel_impr = (cur_cost - new_cost) / (cur_cost + 1e-9);
                p = cand;
                cur_cost = new_cost;
                lambda = (lambda * 0.3).max(1e-6);
                if rel_impr < 1e-6 {
                    break;
                }
            } else {
                lambda *= 5.0;
            }
        } else {
            lambda *= 10.0;
        }
    }

    Some(p)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_fit_and_build_report(
    orig_w: u32,
    orig_h: u32,
    target_face: TargetFaceKind,
    config: &TargetDetectConfig,
    h_work: &Homography,
    full_h: Homography,
    center_px: [f64; 2],
    samples: &[BoundarySample],
) -> Result<TargetGeometryReport, ScorerError> {
    let mut inlier_errors = Vec::new();
    let mut sector_hits = [false; 36];
    let mut per_boundary_sq: [Vec<f64>; 4] = Default::default();

    for s in samples {
        if let Some([tx, ty]) = h_work.image_to_target([s.u, s.v]) {
            let err = (tx.hypot(ty) - s.target_r).abs();
            if err <= 0.045 {
                inlier_errors.push(err);
                per_boundary_sq[s.boundary_idx].push(err * err);
                let sector = ((tx.atan2(ty).rem_euclid(std::f64::consts::TAU)
                    / std::f64::consts::TAU)
                    * 36.0)
                    .floor() as usize;
                sector_hits[sector.min(35)] = true;
            }
        }
    }

    let inlier_count = inlier_errors.len();
    let distinct_boundaries = per_boundary_sq.iter().filter(|v| v.len() >= 8).count();
    let angular_coverage = sector_hits.iter().filter(|&&h| h).count() as f64 / 36.0;

    if inlier_count < 40 || distinct_boundaries < 2 || angular_coverage < 0.35 {
        return Err(ScorerError::TargetDetectionFailed(format!(
            "insufficient consistent ring inliers (inliers={inlier_count}, boundaries={distinct_boundaries}, angular_coverage={angular_coverage:.2})"
        )));
    }

    inlier_errors.sort_by(|a, b| a.total_cmp(b));
    let mse: f64 = inlier_errors.iter().map(|e| e * e).sum::<f64>() / (inlier_count as f64);
    let inlier_rmse_norm = mse.sqrt();
    let p95_idx = (((inlier_count as f64) * 0.95).floor() as usize).min(inlier_count - 1);
    let inlier_p95_norm = inlier_errors[p95_idx];

    let severe_target_distortion =
        inlier_p95_norm > config.distortion_p95_threshold || angular_coverage < 0.50;
    let homography_uncertainty_norm = (inlier_p95_norm * 1.25).max(0.003);

    let mut detected_boundaries = Vec::new();
    for (idx, (name, radius_norm, _, _)) in BOUNDARY_SPECS.iter().enumerate() {
        let sqs = &per_boundary_sq[idx];
        if !sqs.is_empty() {
            let b_rmse = (sqs.iter().sum::<f64>() / (sqs.len() as f64)).sqrt();
            detected_boundaries.push(BoundaryStats {
                boundary: (*name).to_string(),
                radius_norm: *radius_norm,
                inlier_count: sqs.len(),
                rmse_norm: b_rmse,
            });
        }
    }

    let mut warnings = Vec::new();
    if has_cropped_outer_rings(&full_h, orig_w, orig_h) {
        warnings.push(
            "cropped_outer_rings: outer ring 1 extends beyond frame borders; geometry anchored on visible inner rings"
                .to_string(),
        );
    }
    if severe_target_distortion {
        warnings.push(format!(
            "severe_target_distortion: boundary p95 error ({inlier_p95_norm:.4}) or angular coverage ({angular_coverage:.2}) exceeds calibrated limit"
        ));
    }
    warnings.sort_by(|a, b| match a.cmp(b) {
        Ordering::Equal => Ordering::Equal,
        other => other,
    });

    Ok(TargetGeometryReport {
        schema_version: SCHEMA_VERSION.to_string(),
        target_face,
        image_width: orig_w,
        image_height: orig_h,
        homography: full_h,
        center_px,
        inlier_count,
        inlier_rmse_norm,
        inlier_p95_norm,
        homography_uncertainty_norm,
        angular_coverage,
        severe_target_distortion,
        detected_boundaries,
        warnings,
    })
}

fn estimate_red_radius_px(h: &Homography, center: [f64; 2]) -> Option<f64> {
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for pt in [[0.4, 0.0], [-0.4, 0.0], [0.0, 0.4], [0.0, -0.4]] {
        if let Some([u, v]) = h.target_to_image(pt) {
            sum += (u - center[0]).hypot(v - center[1]);
            cnt += 1;
        }
    }
    if cnt >= 2 {
        Some(sum / cnt as f64)
    } else {
        None
    }
}

fn dilate_core_mask(src: &[u8], gw: usize, gh: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let mut val = src[y * gw + x];
            if val == 0 {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(gw - 1);
                for nx in lo..=hi {
                    if src[y * gw + nx] != 0 {
                        val = src[y * gw + nx];
                        break;
                    }
                }
            }
            tmp[y * gw + x] = val;
        }
    }
    let mut out = vec![0u8; gw * gh];
    for y in 0..gh {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(gh - 1);
        for x in 0..gw {
            let mut val = tmp[y * gw + x];
            if val == 0 {
                for ny in lo..=hi {
                    if tmp[ny * gw + x] != 0 {
                        val = tmp[ny * gw + x];
                        break;
                    }
                }
            }
            out[y * gw + x] = val;
        }
    }
    out
}

fn erode_core_mask(src: &[u8], gw: usize, gh: usize, r: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; gw * gh];
    for y in 0..gh {
        for x in 0..gw {
            let mut val = src[y * gw + x];
            if val != 0 {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(gw - 1);
                for nx in lo..=hi {
                    if src[y * gw + nx] == 0 {
                        val = 0;
                        break;
                    }
                }
            }
            tmp[y * gw + x] = val;
        }
    }
    let mut out = vec![0u8; gw * gh];
    for y in 0..gh {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(gh - 1);
        for x in 0..gw {
            let mut val = tmp[y * gw + x];
            if val != 0 {
                for ny in lo..=hi {
                    if tmp[ny * gw + x] == 0 {
                        val = 0;
                        break;
                    }
                }
            }
            out[y * gw + x] = val;
        }
    }
    out
}

fn has_cropped_outer_rings(full_h: &Homography, w: u32, h: u32) -> bool {
    let wf = f64::from(w);
    let hf = f64::from(h);
    for deg in (0..360).step_by(15) {
        let th = f64::from(deg).to_radians();
        if let Some([u, v]) = full_h.target_to_image([th.cos(), th.sin()]) {
            if u < 2.0 || v < 2.0 || u > wf - 2.0 || v > hf - 2.0 {
                return true;
            }
        }
    }
    false
}
