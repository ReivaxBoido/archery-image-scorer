use std::cmp::Ordering;

use image::RgbImage;
use serde::{Deserialize, Serialize};

use crate::error::ScorerError;
use crate::schema::AbstainReason;
use crate::target_detect::{
    TargetGeometryReport, CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArrowDetectConfig {
    pub min_confidence: f64,
    pub base_tip_uncertainty_norm: f64,
    pub occlusion_clearance_px: f64,
}

impl Default for ArrowDetectConfig {
    fn default() -> Self {
        Self {
            min_confidence: 0.85,
            base_tip_uncertainty_norm: 0.008,
            occlusion_clearance_px: 12.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedArrow {
    pub entry_px_rectified: [f64; 2],
    pub tail_px_rectified: [f64; 2],
    pub entry_xy_norm: [f64; 2],
    pub tip_uncertainty_norm: f64,
    pub confidence: f64,
    pub abstain_reason: Option<AbstainReason>,
}

pub trait ArrowDetector {
    fn detect_arrows(
        &self,
        rectified: &RgbImage,
        geometry: &TargetGeometryReport,
        config: &ArrowDetectConfig,
    ) -> Result<Vec<DetectedArrow>, ScorerError>;
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ClassicalArrowDetector;

impl ArrowDetector for ClassicalArrowDetector {
    fn detect_arrows(
        &self,
        rectified: &RgbImage,
        _geometry: &TargetGeometryReport,
        config: &ArrowDetectConfig,
    ) -> Result<Vec<DetectedArrow>, ScorerError> {
        detect_arrows_classical(rectified, config)
    }
}

const MAX_ROI_RADIUS_PX: f64 = 505.0;
const RADIAL_BIN_PX: usize = 2;
const NUM_RADIAL_BINS: usize = 256;
const NUM_SECTORS: usize = 24;

struct RingSectorBackground {
    bins: Vec<[f64; 3]>,        // NUM_RADIAL_BINS * NUM_SECTORS
    radial_only: Vec<[f64; 3]>, // NUM_RADIAL_BINS
}

impl RingSectorBackground {
    fn build(img: &RgbImage) -> Self {
        let w = img.width();
        let h = img.height();
        let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;

        let mut buckets_r: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS * NUM_SECTORS];
        let mut buckets_g: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS * NUM_SECTORS];
        let mut buckets_b: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS * NUM_SECTORS];

        let mut ring_r: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS];
        let mut ring_g: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS];
        let mut ring_b: Vec<Vec<u8>> = vec![Vec::new(); NUM_RADIAL_BINS];

        for y in 0..h {
            let dy = f64::from(y) - center;
            for x in 0..w {
                let dx = f64::from(x) - center;
                let r = dx.hypot(dy);
                if r > MAX_ROI_RADIUS_PX {
                    continue;
                }
                let px = img.get_pixel(x, y).0;
                if is_oob_fill(px) {
                    continue;
                }

                let r_bin = ((r / RADIAL_BIN_PX as f64).floor() as usize).min(NUM_RADIAL_BINS - 1);
                let angle = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
                let sector = ((angle / std::f64::consts::TAU) * NUM_SECTORS as f64)
                    .floor()
                    .clamp(0.0, (NUM_SECTORS - 1) as f64) as usize;

                let idx = r_bin * NUM_SECTORS + sector;
                buckets_r[idx].push(px[0]);
                buckets_g[idx].push(px[1]);
                buckets_b[idx].push(px[2]);

                ring_r[r_bin].push(px[0]);
                ring_g[r_bin].push(px[1]);
                ring_b[r_bin].push(px[2]);
            }
        }

        let mut radial_only = vec![[128.0; 3]; NUM_RADIAL_BINS];
        for rb in 0..NUM_RADIAL_BINS {
            if !ring_r[rb].is_empty() {
                radial_only[rb] = [
                    median_u8(&mut ring_r[rb]),
                    median_u8(&mut ring_g[rb]),
                    median_u8(&mut ring_b[rb]),
                ];
            }
        }

        let mut bins = vec![[128.0; 3]; NUM_RADIAL_BINS * NUM_SECTORS];
        for (rb, &radial_rgb) in radial_only.iter().enumerate() {
            for sec in 0..NUM_SECTORS {
                let idx = rb * NUM_SECTORS + sec;
                if buckets_r[idx].len() >= 12 {
                    bins[idx] = [
                        median_u8(&mut buckets_r[idx]),
                        median_u8(&mut buckets_g[idx]),
                        median_u8(&mut buckets_b[idx]),
                    ];
                } else {
                    bins[idx] = radial_rgb;
                }
            }
        }

        Self { bins, radial_only }
    }

    fn sample(&self, x: f64, y: f64) -> [f64; 3] {
        let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
        let dx = x - center;
        let dy = y - center;
        let r = dx.hypot(dy);
        let r_bin = ((r / RADIAL_BIN_PX as f64).floor() as usize).min(NUM_RADIAL_BINS - 1);

        if r < 20.0 {
            // Very small central rings (r < 12 px) have small circumference and can be
            // dominated by a single arrow shaft passing near center; sample r = 12..20 px
            // (still strictly inside the X-ring) for an unpolluted background estimate.
            let mut best = self.radial_only[6];
            let mut best_l = luma(best);
            for &rgb in &self.radial_only[7..=9] {
                let l = luma(rgb);
                if l > best_l {
                    best_l = l;
                    best = rgb;
                }
            }
            return best;
        }
        if r < 24.0 {
            return self.radial_only[r_bin];
        }

        let angle = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
        let sec_f = (angle / std::f64::consts::TAU) * NUM_SECTORS as f64;
        let s0 = (sec_f.floor() as usize) % NUM_SECTORS;
        let s1 = (s0 + 1) % NUM_SECTORS;
        let frac = sec_f - sec_f.floor();

        let c0 = self.bins[r_bin * NUM_SECTORS + s0];
        let c1 = self.bins[r_bin * NUM_SECTORS + s1];
        [
            c0[0] * (1.0 - frac) + c1[0] * frac,
            c0[1] * (1.0 - frac) + c1[1] * frac,
            c0[2] * (1.0 - frac) + c1[2] * frac,
        ]
    }

    fn sample_min_luma_in_radial_band(&self, r: f64, radius_bins: usize) -> f64 {
        let r_bin = ((r / RADIAL_BIN_PX as f64).floor() as usize).min(NUM_RADIAL_BINS - 1);
        let lo = r_bin.saturating_sub(radius_bins);
        let hi = (r_bin + radius_bins).min(NUM_RADIAL_BINS - 1);
        let mut min_l = f64::INFINITY;
        for &rgb in &self.radial_only[lo..=hi] {
            min_l = min_l.min(luma(rgb));
        }
        min_l
    }
}

fn median_u8(vals: &mut [u8]) -> f64 {
    vals.sort_unstable();
    let n = vals.len();
    if n == 0 {
        return 128.0;
    }
    if n % 2 == 1 {
        f64::from(vals[n / 2])
    } else {
        (f64::from(vals[n / 2 - 1]) + f64::from(vals[n / 2])) * 0.5
    }
}

fn is_oob_fill(px: [u8; 3]) -> bool {
    px == [32, 32, 32]
}

fn luma(rgb: [f64; 3]) -> f64 {
    0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
}

#[derive(Debug, Clone, Copy)]
struct ShaftSegment {
    a: [f64; 2],
    b: [f64; 2],
    dir: [f64; 2],
    support_count: usize,
    median_px_max: f64,
    median_dark_drop: f64,
}

impl ShaftSegment {
    fn length(&self) -> f64 {
        (self.b[0] - self.a[0]).hypot(self.b[1] - self.a[1])
    }
}

fn detect_arrows_classical(
    rectified: &RgbImage,
    config: &ArrowDetectConfig,
) -> Result<Vec<DetectedArrow>, ScorerError> {
    let w = rectified.width();
    let h = rectified.height();
    if w != CANONICAL_RECTIFIED_SIZE || h != CANONICAL_RECTIFIED_SIZE {
        return Err(ScorerError::InvalidObservation(format!(
            "rectified image must be {CANONICAL_RECTIFIED_SIZE}x{CANONICAL_RECTIFIED_SIZE}, got {w}x{h}"
        )));
    }

    let bg = RingSectorBackground::build(rectified);
    let size = CANONICAL_RECTIFIED_SIZE as usize;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;

    let mut dark_mask = vec![false; size * size];
    let mut dark_pts: Vec<[f64; 2]> = Vec::new();
    let mut dark_drops = vec![0.0_f32; size * size];

    for y in 0..size {
        let fy = y as f64;
        for x in 0..size {
            let fx = x as f64;
            let r = (fx - center).hypot(fy - center);
            if r > MAX_ROI_RADIUS_PX {
                continue;
            }
            let px_u8 = rectified.get_pixel(x as u32, y as u32).0;
            if is_oob_fill(px_u8) {
                continue;
            }

            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            let bg_rgb = bg.sample(fx, fy);
            let bg_l = luma(bg_rgb);
            let px_l = luma(px);
            let px_max = px[0].max(px[1]).max(px[2]);
            let px_min = px[0].min(px[1]).min(px[2]);
            let px_chroma = px_max - px_min;
            let bg_max = bg_rgb[0].max(bg_rgb[1]).max(bg_rgb[2]);
            let bg_min = bg_rgb[0].min(bg_rgb[1]).min(bg_rgb[2]);
            let bg_chroma = bg_max - bg_min;

            let drop = (bg_l - px_l).max(0.70 * (bg_max - px_max));
            dark_drops[y * size + x] = drop.max(0.0) as f32;

            // Avoid seeding on Black ring (dark-on-dark), while collinear lines bridge across it
            let r_norm = r / CANONICAL_RING1_RADIUS_PX;
            if (0.59..=0.81).contains(&r_norm) {
                continue;
            }

            // Exclude target-frame outer borders & pixels adjacent to out-of-bounds crop fill
            if x < 16 || y < 16 || x + 16 >= size || y + 16 >= size || r_norm > 0.96 {
                continue;
            }
            if has_nearby_oob_fill(rectified, x as i32, y as i32, 12) {
                continue;
            }

            let near_printed_ring = [
                0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
            ]
            .iter()
            .any(|&rk| (r_norm - rk).abs() <= 0.006);
            let effective_bg_l = if near_printed_ring {
                bg_l.min(bg.sample_min_luma_in_radial_band(r, 1))
            } else {
                bg_l
            };
            let effective_drop = if near_printed_ring {
                drop.min((effective_bg_l - px_l).max(0.70 * (bg_max - px_max)))
            } else {
                drop
            };

            // Opaque dark shaft test + illumination-invariant shadow rejection:
            // Translucent cast shadows darken RGB proportionally (preserving high saturation ratio).
            let sat_ratio = px_chroma / px_max.max(1.0);
            let is_achromatic_opaque = px_chroma <= 34.0 || sat_ratio <= 0.40;
            let shadow_chroma_ok = if bg_chroma >= 55.0 {
                px_chroma <= 0.50 * bg_chroma + 6.0 && is_achromatic_opaque
            } else {
                is_achromatic_opaque
            };

            if px_max <= 108.0 && effective_drop >= 32.0 && shadow_chroma_ok {
                dark_mask[y * size + x] = true;
                dark_pts.push([fx, fy]);
            }
        }
    }

    if dark_pts.len() < 24 {
        return Ok(Vec::new());
    }

    let raw_segments = extract_shaft_segments(&dark_pts, &dark_drops, rectified, &bg);
    let segments = merge_collinear_segments(raw_segments);

    // Score tail cues (orange nock + white vanes + boundary exit) at both endpoints of every segment
    let mut evaluated: Vec<EvaluatedSegment> = segments
        .iter()
        .enumerate()
        .map(|(idx, seg)| {
            let cue_a = score_tail_cue(rectified, &bg, seg.a, [-seg.dir[0], -seg.dir[1]]);
            let cue_b = score_tail_cue(rectified, &bg, seg.b, seg.dir);
            let border_a = endpoint_border_bonus(rectified, seg.a, seg.b);
            let border_b = endpoint_border_bonus(rectified, seg.b, seg.a);
            EvaluatedSegment {
                idx,
                seg: *seg,
                score_a: cue_a + if border_b < 0.5 { border_a } else { 0.0 },
                score_b: cue_b + if border_a < 0.5 { border_b } else { 0.0 },
                raw_cue_a: cue_a,
                raw_cue_b: cue_b,
            }
        })
        .collect();

    // Identify segments with confirmed strong fletching/nock polarity first (for V-shadow pruning)
    let mut confirmed_indices = Vec::new();
    for ev in &evaluated {
        let (win, lose) = if ev.score_a >= ev.score_b {
            (ev.score_a, ev.score_b)
        } else {
            (ev.score_b, ev.score_a)
        };
        if win >= 7.0 && win >= 2.5 * lose + 3.0 {
            confirmed_indices.push(ev.idx);
        }
    }

    let confirmed_tips: Vec<[f64; 2]> = confirmed_indices
        .iter()
        .map(|&cidx| {
            let c = &evaluated[cidx];
            if c.score_a >= c.score_b {
                c.seg.b
            } else {
                c.seg.a
            }
        })
        .collect();

    // Prune cast shadows that share a V-vertex with a confirmed shaft and lack nock/vane cues
    evaluated.retain(|ev| {
        if confirmed_indices.contains(&ev.idx) {
            return true;
        }
        let max_raw_cue = ev.raw_cue_a.max(ev.raw_cue_b);
        if max_raw_cue < 3.0 {
            let near_confirmed_tip = confirmed_tips.iter().any(|&entry_c| {
                let da = (ev.seg.a[0] - entry_c[0]).hypot(ev.seg.a[1] - entry_c[1]);
                let db = (ev.seg.b[0] - entry_c[0]).hypot(ev.seg.b[1] - entry_c[1]);
                da.min(db) <= 20.0
            });
            if near_confirmed_tip && ev.seg.median_px_max > 42.0 {
                return false;
            }
        }
        true
    });

    let mut detections = Vec::with_capacity(evaluated.len());
    for ev in &evaluated {
        let (win, lose, a_is_tail) = if ev.score_a >= ev.score_b {
            (ev.score_a, ev.score_b, true)
        } else {
            (ev.score_b, ev.score_a, false)
        };

        let clear_polarity = win >= 7.0 && win >= 2.5 * lose + 3.0;
        let (raw_tail, raw_entry, out_dir) = if a_is_tail {
            (ev.seg.a, ev.seg.b, ev.seg.dir)
        } else {
            (ev.seg.b, ev.seg.a, [-ev.seg.dir[0], -ev.seg.dir[1]])
        };

        let traced_entry = if clear_polarity {
            trace_entry_tip(
                rectified,
                &dark_mask,
                &dark_drops,
                raw_entry,
                out_dir,
                ev.seg.median_dark_drop,
            )
        } else {
            raw_entry
        };

        let entry_xy_norm = [
            (traced_entry[0] - center) / CANONICAL_RING1_RADIUS_PX,
            (traced_entry[1] - center) / CANONICAL_RING1_RADIUS_PX,
        ];
        let r_norm = entry_xy_norm[0].hypot(entry_xy_norm[1]);

        // Check crossing/occlusion against every other retained shaft segment
        let occluded = evaluated.iter().any(|other| {
            if other.idx == ev.idx {
                return false;
            }
            dist_point_to_segment(traced_entry, other.seg.a, other.seg.b)
                <= config.occlusion_clearance_px
        });

        let black_ring_entry_ambiguous =
            clear_polarity && enters_black_ring_ahead(&bg, traced_entry, out_dir, r_norm);
        let continuation_ambiguous = clear_polarity
            && !black_ring_entry_ambiguous
            && has_forward_dark_continuation(rectified, traced_entry, out_dir);

        let (confidence, abstain_reason, tip_unc) = if !clear_polarity {
            (
                0.45,
                Some(AbstainReason::LowDetectionConfidence),
                config.base_tip_uncertainty_norm * 2.0,
            )
        } else if occluded {
            (
                0.55,
                Some(AbstainReason::OccludedEntryPoint),
                config.base_tip_uncertainty_norm * 2.0,
            )
        } else if black_ring_entry_ambiguous || continuation_ambiguous {
            (
                0.58,
                Some(AbstainReason::LowDetectionConfidence),
                config.base_tip_uncertainty_norm * 2.5,
            )
        } else {
            let short_penalty = if ev.seg.length() < 45.0 { 0.004 } else { 0.0 };
            let black_ring_unc = if (0.595..=0.805).contains(&r_norm) {
                0.028
            } else {
                0.0
            };
            let unc = (config.base_tip_uncertainty_norm + short_penalty).max(black_ring_unc);
            let conf = (0.90 + (win.min(40.0) / 40.0) * 0.09).min(0.99);
            let reason = if conf < config.min_confidence {
                Some(AbstainReason::LowDetectionConfidence)
            } else {
                None
            };
            (conf, reason, unc)
        };

        detections.push(DetectedArrow {
            entry_px_rectified: traced_entry,
            tail_px_rectified: raw_tail,
            entry_xy_norm,
            tip_uncertainty_norm: tip_unc,
            confidence,
            abstain_reason,
        });
    }

    detections.sort_by(|a, b| {
        a.entry_xy_norm[0]
            .total_cmp(&b.entry_xy_norm[0])
            .then_with(|| a.entry_xy_norm[1].total_cmp(&b.entry_xy_norm[1]))
            .then_with(|| match (a.abstain_reason, b.abstain_reason) {
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (x, y) => x.cmp(&y),
            })
    });

    Ok(detections)
}

#[derive(Debug, Clone)]
struct EvaluatedSegment {
    idx: usize,
    seg: ShaftSegment,
    score_a: f64,
    score_b: f64,
    raw_cue_a: f64,
    raw_cue_b: f64,
}

fn extract_shaft_segments(
    dark_pts: &[[f64; 2]],
    dark_drops: &[f32],
    img: &RgbImage,
    _bg: &RingSectorBackground,
) -> Vec<ShaftSegment> {
    let n_theta = 180usize;
    let rho_max = 760.0_f64;
    let rho_step = 2.0_f64;
    let n_rho = ((2.0 * rho_max / rho_step).ceil() as usize) + 1;

    let mut cos_tab = Vec::with_capacity(n_theta);
    let mut sin_tab = Vec::with_capacity(n_theta);
    for t in 0..n_theta {
        let th = (t as f64).to_radians();
        cos_tab.push(th.cos());
        sin_tab.push(th.sin());
    }

    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let mut active = vec![true; dark_pts.len()];
    let mut segments = Vec::new();
    let mut acc = vec![0u32; n_theta * n_rho];

    for _ in 0..24 {
        acc.fill(0);
        let mut active_count = 0usize;
        for (p_idx, &[x, y]) in dark_pts.iter().enumerate() {
            if !active[p_idx] {
                continue;
            }
            active_count += 1;
            let cx = x - center;
            let cy = y - center;
            for t in 0..n_theta {
                let rho = cx * cos_tab[t] + cy * sin_tab[t];
                let r_idx = (((rho + rho_max) / rho_step).round() as isize)
                    .clamp(0, (n_rho - 1) as isize) as usize;
                acc[t * n_rho + r_idx] += 1;
            }
        }
        if active_count < 22 {
            break;
        }

        let mut best_votes = 0u32;
        let mut best_t = 0usize;
        let mut best_r = 0usize;
        for (idx, &v) in acc.iter().enumerate() {
            if v > best_votes {
                best_votes = v;
                best_t = idx / n_rho;
                best_r = idx % n_rho;
            }
        }
        if best_votes < 20 {
            break;
        }

        let nx = cos_tab[best_t];
        let ny = sin_tab[best_t];
        let rho = (best_r as f64) * rho_step - rho_max;
        let ux = -ny;
        let uy = nx;

        // Collect all active pixels within +-4.5 px of the peak line
        let mut line_pts: Vec<(f64, f64, usize)> = Vec::new();
        for (p_idx, &[x, y]) in dark_pts.iter().enumerate() {
            if !active[p_idx] {
                continue;
            }
            let cx = x - center;
            let cy = y - center;
            let perp = (cx * nx + cy * ny - rho).abs();
            if perp <= 4.5 {
                let proj = cx * ux + cy * uy;
                line_pts.push((proj, perp, p_idx));
            }
        }

        if line_pts.len() < 22 {
            // Erase peak neighborhood so we don't spin infinitely
            for &(.., p_idx) in &line_pts {
                active[p_idx] = false;
            }
            continue;
        }

        line_pts.sort_by(|a, b| a.0.total_cmp(&b.0));

        // Split into runs allowing gaps <= 16 px (or <= 105 px if gap midpoint lies in Black ring)
        let mut best_run: Vec<(f64, f64, usize)> = Vec::new();
        let mut cur_run: Vec<(f64, f64, usize)> = vec![line_pts[0]];

        for &item in &line_pts[1..] {
            let prev = cur_run[cur_run.len() - 1];
            let gap = item.0 - prev.0;
            let mid_t = (item.0 + prev.0) * 0.5;
            let mx = center + rho * nx + mid_t * ux;
            let my = center + rho * ny + mid_t * uy;
            let mid_r_norm = (mx - center).hypot(my - center) / CANONICAL_RING1_RADIUS_PX;
            let allow_gap = if (0.57..=0.83).contains(&mid_r_norm) {
                115.0
            } else {
                5.0
            };

            if gap <= allow_gap {
                cur_run.push(item);
            } else {
                if cur_run.len() > best_run.len() {
                    best_run = cur_run;
                }
                cur_run = vec![item];
            }
        }
        if cur_run.len() > best_run.len() {
            best_run = cur_run;
        }

        if best_run.len() < 22 {
            for &(_, _, p_idx) in &best_run {
                active[p_idx] = false;
            }
            continue;
        }

        let span = best_run[best_run.len() - 1].0 - best_run[0].0;
        if span < 26.0 {
            for &(_, _, p_idx) in &best_run {
                active[p_idx] = false;
            }
            continue;
        }

        // PCA refit on best_run
        let run_pts: Vec<[f64; 2]> = best_run.iter().map(|&(_, _, idx)| dark_pts[idx]).collect();
        let (mean, dir, mean_perp) = pca_line(&run_pts);

        // Erase active pixels along this segment span (+-9 px lateral to suppress parallel fringes)
        let mut t_min = f64::INFINITY;
        let mut t_max = f64::NEG_INFINITY;
        for &[x, y] in &run_pts {
            let t = (x - mean[0]) * dir[0] + (y - mean[1]) * dir[1];
            t_min = t_min.min(t);
            t_max = t_max.max(t);
        }

        for (p_idx, &[x, y]) in dark_pts.iter().enumerate() {
            if !active[p_idx] {
                continue;
            }
            let dx = x - mean[0];
            let dy = y - mean[1];
            let t = dx * dir[0] + dy * dir[1];
            let perp = (-dx * dir[1] + dy * dir[0]).abs();
            if perp <= 9.0 && t >= t_min - 5.0 && t <= t_max + 5.0 {
                active[p_idx] = false;
            }
        }

        // Reject overly thick blobs/straps, ring-tangent hairline arcs, or outer border edges
        if mean_perp > 5.0 || (t_max - t_min) < 26.0 {
            continue;
        }

        let seg_a = [mean[0] + t_min * dir[0], mean[1] + t_min * dir[1]];
        let seg_b = [mean[0] + t_max * dir[0], mean[1] + t_max * dir[1]];
        if is_ring_hairline_chord(seg_a, seg_b, dir) || is_outer_border_segment(seg_a, seg_b) {
            continue;
        }
        let (median_px_max, median_dark_drop) = sample_segment_stats(img, dark_drops, seg_a, seg_b);

        segments.push(ShaftSegment {
            a: seg_a,
            b: seg_b,
            dir,
            support_count: run_pts.len(),
            median_px_max,
            median_dark_drop,
        });
    }

    segments
}

fn pca_line(pts: &[[f64; 2]]) -> ([f64; 2], [f64; 2], f64) {
    let n = pts.len() as f64;
    let mut mx = 0.0;
    let mut my = 0.0;
    for &[x, y] in pts {
        mx += x;
        my += y;
    }
    mx /= n;
    my /= n;

    let mut cxx = 0.0;
    let mut cxy = 0.0;
    let mut cyy = 0.0;
    for &[x, y] in pts {
        let dx = x - mx;
        let dy = y - my;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }

    let theta = 0.5 * (2.0 * cxy).atan2(cxx - cyy);
    let dir = [theta.cos(), theta.sin()];
    let mut perp_sum = 0.0;
    for &[x, y] in pts {
        let dx = x - mx;
        let dy = y - my;
        perp_sum += (-dx * dir[1] + dy * dir[0]).abs();
    }
    ([mx, my], dir, perp_sum / n)
}

fn sample_segment_stats(
    img: &RgbImage,
    dark_drops: &[f32],
    a: [f64; 2],
    b: [f64; 2],
) -> (f64, f64) {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let steps = (a[0] - b[0]).hypot(a[1] - b[1]).ceil().max(4.0) as usize;
    let mut maxes = Vec::with_capacity(steps);
    let mut drops = Vec::with_capacity(steps);

    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let u = (a[0] + t * (b[0] - a[0])).round() as i32;
        let v = (a[1] + t * (b[1] - a[1])).round() as i32;
        if u >= 0 && u < size && v >= 0 && v < size {
            let px = img.get_pixel(u as u32, v as u32).0;
            if !is_oob_fill(px) {
                let m = px[0].max(px[1]).max(px[2]);
                maxes.push(f64::from(m));
                drops.push(f64::from(
                    dark_drops[(v as usize) * (size as usize) + (u as usize)],
                ));
            }
        }
    }

    if maxes.is_empty() {
        return (255.0, 0.0);
    }
    maxes.sort_by(|x, y| x.total_cmp(y));
    drops.sort_by(|x, y| x.total_cmp(y));
    (maxes[maxes.len() / 2], drops[drops.len() / 2])
}

fn merge_collinear_segments(mut segs: Vec<ShaftSegment>) -> Vec<ShaftSegment> {
    segs.sort_by(|a, b| b.length().total_cmp(&a.length()));
    let mut used = vec![false; segs.len()];
    let mut merged = Vec::new();

    for i in 0..segs.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let mut cur = segs[i];

        loop {
            let mut changed = false;
            for j in 0..segs.len() {
                if used[j] {
                    continue;
                }
                let cand = segs[j];
                let dot = (cur.dir[0] * cand.dir[0] + cur.dir[1] * cand.dir[1]).abs();
                if dot < 0.990 {
                    // > ~8.1 deg
                    continue;
                }
                let perp_a = (-((cand.a[0] - cur.a[0]) * cur.dir[1])
                    + (cand.a[1] - cur.a[1]) * cur.dir[0])
                    .abs();
                let perp_b = (-((cand.b[0] - cur.a[0]) * cur.dir[1])
                    + (cand.b[1] - cur.a[1]) * cur.dir[0])
                    .abs();
                if perp_a.max(perp_b) > 9.0 {
                    continue;
                }

                // Check axial gap along cur.dir
                let pts = [cur.a, cur.b, cand.a, cand.b];
                let ts: Vec<f64> = pts
                    .iter()
                    .map(|p| (p[0] - cur.a[0]) * cur.dir[0] + (p[1] - cur.a[1]) * cur.dir[1])
                    .collect();
                let cur_lo = ts[0].min(ts[1]);
                let cur_hi = ts[0].max(ts[1]);
                let cand_lo = ts[2].min(ts[3]);
                let cand_hi = ts[2].max(ts[3]);
                let gap = (cand_lo - cur_hi).max(cur_lo - cand_hi).max(0.0);
                let overlap = (cur_hi.min(cand_hi) - cur_lo.max(cand_lo)).max(0.0);
                let mid_u = (cur.a[0] + cand.a[0] + cur.b[0] + cand.b[0]) * 0.25;
                let mid_v = (cur.a[1] + cand.a[1] + cur.b[1] + cand.b[1]) * 0.25;
                let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
                let mid_r = (mid_u - center).hypot(mid_v - center) / CANONICAL_RING1_RADIUS_PX;
                let max_gap = if (0.57..=0.83).contains(&mid_r) {
                    115.0
                } else {
                    14.0
                };
                if gap <= max_gap || overlap > 8.0 {
                    let all_lo = cur_lo.min(cand_lo);
                    let all_hi = cur_hi.max(cand_hi);
                    cur.a = [
                        cur.a[0] + all_lo * cur.dir[0],
                        cur.a[1] + all_lo * cur.dir[1],
                    ];
                    cur.b = [
                        cur.a[0] + (all_hi - all_lo) * cur.dir[0],
                        cur.a[1] + (all_hi - all_lo) * cur.dir[1],
                    ];
                    cur.support_count += cand.support_count;
                    used[j] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        merged.push(cur);
    }

    merged
}

fn score_tail_cue(
    img: &RgbImage,
    bg: &RingSectorBackground,
    endpoint: [f64; 2],
    out_dir: [f64; 2],
) -> f64 {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let perp = [-out_dir[1], out_dir[0]];

    // If the segment stopped at the Black ring edge (where carbon shafts lose contrast),
    // extend the search along out_dir across the Black ring so nocks/vanes resting on Black are found.
    let r_end = (endpoint[0] - center).hypot(endpoint[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let max_t: i32 = if (0.55..=0.85).contains(&r_end) {
        125
    } else {
        36
    };

    let mut nock_score = 0.0_f64;
    let mut vane_score = 0.0_f64;

    for t in -8..=max_t {
        let tf = f64::from(t);
        if t > 36 {
            // Only continue extended search while traveling inside or near the Black ring
            let cx = endpoint[0] + tf * out_dir[0];
            let cy = endpoint[1] + tf * out_dir[1];
            let r_cur = (cx - center).hypot(cy - center) / CANONICAL_RING1_RADIUS_PX;
            if !(0.54..=0.86).contains(&r_cur) {
                break;
            }
        }
        for l in -16..=16 {
            let lf = f64::from(l);
            let u = (endpoint[0] + tf * out_dir[0] + lf * perp[0]).round() as i32;
            let v = (endpoint[1] + tf * out_dir[1] + lf * perp[1]).round() as i32;
            if u < 0 || v < 0 || u >= size || v >= size {
                continue;
            }
            let px_u8 = img.get_pixel(u as u32, v as u32).0;
            if is_oob_fill(px_u8) {
                continue;
            }

            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            let bg_rgb = bg.sample(f64::from(u), f64::from(v));

            // Bright orange nock anomaly: distinct from both Red (G ~= B) and Gold (G > 0.62 * R)
            let is_orange_nock = px[0] >= 155.0
                && px[0] > px[2] + 60.0
                && px[1] >= px[2] + 18.0
                && px[1] >= 42.0
                && px[1] <= 0.62 * px[0]
                && (px[0] - px[1]) >= 65.0
                && (px[0] - bg_rgb[0]).abs() + (px[1] - bg_rgb[1]).abs() >= 45.0;
            if is_orange_nock {
                nock_score += 0.50;
            }

            // Bright white fletching vane contrast flanking shaft (sunlight or shadow)
            let px_l = luma(px);
            let bg_l = luma(bg_rgb);
            let px_chroma = px[0].max(px[1]).max(px[2]) - px[0].min(px[1]).min(px[2]);
            if px_l >= 125.0 && (px_l - bg_l) >= 32.0 && px_chroma <= 36.0 {
                vane_score += 0.14;
            }
        }
    }

    nock_score.min(35.0) + vane_score.min(20.0)
}

fn endpoint_border_bonus(img: &RgbImage, endpoint: [f64; 2], other_end: [f64; 2]) -> f64 {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let r_end = (endpoint[0] - center).hypot(endpoint[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let r_other = (other_end[0] - center).hypot(other_end[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let len = (endpoint[0] - other_end[0]).hypot(endpoint[1] - other_end[1]);
    if r_other >= 0.90 || len < 40.0 || r_end <= r_other {
        return 0.0;
    }
    if r_end > 1.02 {
        return 7.0;
    }
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let eu = endpoint[0].round() as i32;
    let ev = endpoint[1].round() as i32;
    if eu < 18 || ev < 18 || eu + 18 >= size || ev + 18 >= size {
        return 7.0;
    }
    if has_nearby_oob_fill(img, eu, ev, 16) {
        return 7.0;
    }
    0.0
}

fn has_nearby_oob_fill(img: &RgbImage, cx: i32, cy: i32, radius: i32) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    for dv in (-radius..=radius).step_by(4) {
        let v = cy + dv;
        if v < 0 || v >= size {
            return true;
        }
        for du in (-radius..=radius).step_by(4) {
            let u = cx + du;
            if u < 0 || u >= size {
                return true;
            }
            if is_oob_fill(img.get_pixel(u as u32, v as u32).0) {
                return true;
            }
        }
    }
    false
}

fn is_outer_border_segment(a: [f64; 2], b: [f64; 2]) -> bool {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let ra = (a[0] - center).hypot(a[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let rb = (b[0] - center).hypot(b[1] - center) / CANONICAL_RING1_RADIUS_PX;
    ra >= 0.88 && rb >= 0.88
}

fn trace_entry_tip(
    img: &RgbImage,
    dark_mask: &[bool],
    dark_drops: &[f32],
    coarse_entry: [f64; 2],
    out_dir: [f64; 2],
    median_shaft_drop: f64,
) -> [f64; 2] {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let perp = [-out_dir[1], out_dir[0]];
    let drop_thresh = (median_shaft_drop * 0.34).max(20.0);

    let mut last_dark_t = 0.0_f64;
    let mut consecutive_bright = 0u32;
    for step in -8..=18 {
        let tf = f64::from(step);
        let mut max_drop = 0.0_f64;
        let mut has_opaque = false;
        for lat in -2..=2 {
            let lf = f64::from(lat);
            let u = (coarse_entry[0] + tf * out_dir[0] + lf * perp[0]).round() as i32;
            let v = (coarse_entry[1] + tf * out_dir[1] + lf * perp[1]).round() as i32;
            if u >= 0 && v >= 0 && u < size && v < size {
                let idx = (v as usize) * (size as usize) + (u as usize);
                if dark_mask[idx] {
                    has_opaque = true;
                    max_drop = max_drop.max(f64::from(dark_drops[idx]));
                } else {
                    let px = img.get_pixel(u as u32, v as u32).0;
                    if !is_oob_fill(px) {
                        let px_max = px[0].max(px[1]).max(px[2]);
                        if px_max <= 108 {
                            max_drop = max_drop.max(f64::from(dark_drops[idx]));
                        }
                    }
                }
            }
        }
        if has_opaque && max_drop >= drop_thresh {
            last_dark_t = tf;
            consecutive_bright = 0;
        } else if step > 0 {
            consecutive_bright += 1;
            if consecutive_bright >= 2 {
                break;
            }
        }
    }

    [
        coarse_entry[0] + last_dark_t * out_dir[0],
        coarse_entry[1] + last_dark_t * out_dir[1],
    ]
}

fn is_ring_hairline_chord(a: [f64; 2], b: [f64; 2], dir: [f64; 2]) -> bool {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let mx = (a[0] + b[0]) * 0.5 - center;
    let my = (a[1] + b[1]) * 0.5 - center;
    let r_mid = mx.hypot(my);
    if r_mid < 8.0 {
        return false;
    }
    let ra = (a[0] - center).hypot(a[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let rb = (b[0] - center).hypot(b[1] - center) / CANONICAL_RING1_RADIUS_PX;
    let rm = r_mid / CANONICAL_RING1_RADIUS_PX;
    let radial_dot = ((mx * dir[0] + my * dir[1]) / r_mid).abs();
    let near_ring = [
        0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
    ]
    .iter()
    .any(|&rk| (rm - rk).abs() < 0.022);
    near_ring && (ra - rb).abs() < 0.03 && radial_dot < 0.25
}

fn dist_point_to_segment(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len2 = dx * dx + dy * dy;
    if len2 < 1e-9 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len2).clamp(0.0, 1.0);
    let qx = a[0] + t * dx;
    let qy = a[1] + t * dy;
    (p[0] - qx).hypot(p[1] - qy)
}

/// Guards against segments truncated right before entering the low-contrast Black ring (rings 3-4).
fn enters_black_ring_ahead(
    bg: &RingSectorBackground,
    entry: [f64; 2],
    out_dir: [f64; 2],
    r_norm: f64,
) -> bool {
    if !(0.54..=0.92).contains(&r_norm) {
        return false;
    }
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let mut black_steps = 0u32;
    for step in 6..=26 {
        let tf = f64::from(step);
        let px = entry[0] + tf * out_dir[0];
        let py = entry[1] + tf * out_dir[1];
        let r_ahead = (px - center).hypot(py - center) / CANONICAL_RING1_RADIUS_PX;
        if (0.59..=0.81).contains(&r_ahead) {
            let bg_rgb = bg.sample(px, py);
            let bg_max = bg_rgb[0].max(bg_rgb[1]).max(bg_rgb[2]);
            if bg_max < 85.0 {
                black_steps += 1;
                if black_steps >= 2 {
                    return true;
                }
            }
        }
    }
    false
}

/// Guards against fragmented shaft tips where a linear dark feature continues just past `entry`.
fn has_forward_dark_continuation(img: &RgbImage, entry: [f64; 2], out_dir: [f64; 2]) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let perp = [-out_dir[1], out_dir[0]];
    let mut valid_steps = 0u32;
    let mut dark_steps = 0u32;

    for step in 4..=24 {
        let tf = f64::from(step);
        let cx = entry[0] + tf * out_dir[0];
        let cy = entry[1] + tf * out_dir[1];

        let mut min_center_max = 255.0_f64;
        let mut min_center_l = 255.0_f64;
        let mut center_valid = false;
        for lat in -1..=1 {
            let lf = f64::from(lat);
            let u = (cx + lf * perp[0]).round() as i32;
            let v = (cy + lf * perp[1]).round() as i32;
            if u < 0 || v < 0 || u >= size || v >= size {
                continue;
            }
            let px_u8 = img.get_pixel(u as u32, v as u32).0;
            if is_oob_fill(px_u8) {
                continue;
            }
            center_valid = true;
            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            min_center_max = min_center_max.min(px[0].max(px[1]).max(px[2]));
            min_center_l = min_center_l.min(luma(px));
        }
        if !center_valid {
            continue;
        }

        let mut flank_l_sum = 0.0_f64;
        let mut flank_max_sum = 0.0_f64;
        let mut flank_count = 0u32;
        for sign in [-6.0_f64, 6.0_f64] {
            let u = (cx + sign * perp[0]).round() as i32;
            let v = (cy + sign * perp[1]).round() as i32;
            if u < 0 || v < 0 || u >= size || v >= size {
                continue;
            }
            let px_u8 = img.get_pixel(u as u32, v as u32).0;
            if is_oob_fill(px_u8) {
                continue;
            }
            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            flank_l_sum += luma(px);
            flank_max_sum += px[0].max(px[1]).max(px[2]);
            flank_count += 1;
        }
        if flank_count == 0 {
            continue;
        }

        valid_steps += 1;
        let flank_l = flank_l_sum / f64::from(flank_count);
        let flank_max = flank_max_sum / f64::from(flank_count);
        let linear_drop = (flank_l - min_center_l).max(0.70 * (flank_max - min_center_max));
        if min_center_max <= 115.0 && linear_drop >= 18.0 {
            dark_steps += 1;
        }
    }

    valid_steps >= 10 && (dark_steps * 100) >= (valid_steps * 65)
}
