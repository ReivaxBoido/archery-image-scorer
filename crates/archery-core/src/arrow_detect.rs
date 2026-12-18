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

        if r < 24.0 {
            return self.radial_sample(x, y);
        }

        let angle = dy.atan2(dx).rem_euclid(std::f64::consts::TAU);
        let sec_f = (angle / std::f64::consts::TAU) * NUM_SECTORS as f64;
        let s0 = (sec_f.floor() as usize) % NUM_SECTORS;
        let s1 = (s0 + 1) % NUM_SECTORS;
        let frac = sec_f - sec_f.floor();

        let c0 = self.bins[r_bin * NUM_SECTORS + s0];
        let c1 = self.bins[r_bin * NUM_SECTORS + s1];
        let sec_rgb = [
            c0[0] * (1.0 - frac) + c1[0] * frac,
            c0[1] * (1.0 - frac) + c1[1] * frac,
            c0[2] * (1.0 - frac) + c1[2] * frac,
        ];
        if r < 95.0 {
            let rad_rgb = self.radial_only[r_bin];
            if luma(sec_rgb) < 0.65 * luma(rad_rgb) {
                return rad_rgb;
            }
        }
        sec_rgb
    }

    fn radial_sample(&self, x: f64, y: f64) -> [f64; 3] {
        let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
        let r = (x - center).hypot(y - center);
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
        self.radial_only[r_bin]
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

fn rgb_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dr = a[0] - b[0];
    let dg = a[1] - b[1];
    let db = a[2] - b[2];
    (dr * dr + dg * dg + db * db).sqrt()
}

fn chroma_dir_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    let na = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    let nb = (b[0] * b[0] + b[1] * b[1] + b[2] * b[2]).sqrt();
    if na < 1e-6 || nb < 1e-6 {
        return 0.0;
    }
    let da = [a[0] / na, a[1] / na, a[2] / na];
    let db = [b[0] / nb, b[1] / nb, b[2] / nb];
    rgb_dist(da, db)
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

            let r_norm = r / CANONICAL_RING1_RADIUS_PX;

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
            let near_color_boundary = [0.20, 0.40, 0.60, 0.80]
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

            let in_black_ring = (0.59..=0.81).contains(&r_norm);
            if in_black_ring {
                // Avoid seeding dark-on-dark in Black ring, and avoid bright white/colored vanes;
                // only seed moderate achromatic metallic shafts (e.g. aluminum/silver).
                let metallic_on_black = !near_printed_ring
                    && !near_color_boundary
                    && bg_l < 75.0
                    && px_chroma <= 30.0
                    && px_l <= 165.0
                    && (px_l - bg_l) >= 48.0
                    && rgb_dist(px, bg_rgb) >= 65.0;
                if metallic_on_black {
                    dark_mask[y * size + x] = true;
                    dark_pts.push([fx, fy]);
                }
                continue;
            }

            // Opaque dark shaft test + illumination-invariant shadow rejection:
            // Translucent cast shadows darken RGB proportionally (preserving high saturation ratio).
            let sat_ratio = px_chroma / px_max.max(1.0);
            let is_achromatic_opaque = px_chroma <= 34.0 || sat_ratio <= 0.40;
            let shadow_chroma_ok = if bg_chroma >= 55.0 {
                px_chroma <= 0.50 * bg_chroma + 6.0 && is_achromatic_opaque
            } else {
                is_achromatic_opaque
            };
            let opaque_dark_hit = px_max <= 112.0 && effective_drop >= 32.0 && shadow_chroma_ok;

            // Chromatic shaft test (e.g. brown, gold, wood shafts) rejecting blurry shadow edges and bright vanes/nocks.
            let chromatic_shaft_hit = !near_printed_ring
                && !near_color_boundary
                && px_max <= 165.0
                && px_l <= 145.0
                && rgb_dist(px, bg_rgb) >= 75.0
                && chroma_dir_dist(px, bg_rgb) >= 0.20
                && px_l <= bg_l + 40.0;

            if opaque_dark_hit || chromatic_shaft_hit {
                dark_mask[y * size + x] = true;
                dark_pts.push([fx, fy]);
            }
        }
    }

    if dark_pts.len() < 24 {
        return Ok(Vec::new());
    }

    let raw_segments = extract_shaft_segments(&dark_pts, &dark_drops, rectified, &bg);
    let segments = merge_collinear_segments(raw_segments, rectified, &bg);

    // Score tail cues (nock + vanes + boundary exit) at both endpoints of every segment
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

    // Identify segments with confirmed strong fletching/nock polarity first (for V-shadow pruning & consensus)
    let mut confirmed_indices = Vec::new();
    let mut consensus_vec = [0.0_f64; 2];
    let mut consensus_count = 0usize;
    for ev in &evaluated {
        let (win, lose, a_is_tail) = if ev.score_a >= ev.score_b {
            (ev.score_a, ev.score_b, true)
        } else {
            (ev.score_b, ev.score_a, false)
        };
        if win >= 7.0 && win >= 2.5 * lose + 3.0 {
            confirmed_indices.push(ev.idx);
            let dir_tail_to_entry = if a_is_tail {
                ev.seg.dir
            } else {
                [-ev.seg.dir[0], -ev.seg.dir[1]]
            };
            consensus_vec[0] += dir_tail_to_entry[0];
            consensus_vec[1] += dir_tail_to_entry[1];
            consensus_count += 1;
        }
    }
    let consensus_len = consensus_vec[0].hypot(consensus_vec[1]);
    let consensus_dir = if consensus_count >= 2 && consensus_len >= 0.5 * (consensus_count as f64) {
        Some([
            consensus_vec[0] / consensus_len,
            consensus_vec[1] / consensus_len,
        ])
    } else {
        None
    };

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
        let (win, lose, mut a_is_tail, win_raw_cue) = if ev.score_a >= ev.score_b {
            (ev.score_a, ev.score_b, true, ev.raw_cue_a)
        } else {
            (ev.score_b, ev.score_a, false, ev.raw_cue_b)
        };

        let clear_polarity = win >= 7.0 && win >= 2.5 * lose + 3.0;
        if !clear_polarity && (ev.score_a - ev.score_b).abs() < 2.0 {
            if let Some(cdir) = consensus_dir {
                let dot = ev.seg.dir[0] * cdir[0] + ev.seg.dir[1] * cdir[1];
                a_is_tail = dot >= 0.0;
            }
        }
        let (raw_tail, raw_entry, out_dir) = if a_is_tail {
            (ev.seg.a, ev.seg.b, ev.seg.dir)
        } else {
            (ev.seg.b, ev.seg.a, [-ev.seg.dir[0], -ev.seg.dir[1]])
        };

        let traced_entry = if clear_polarity {
            trace_entry_tip(
                rectified,
                &bg,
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
            && has_forward_shaft_continuation(rectified, &bg, traced_entry, out_dir);
        let outward_border_ambiguous = clear_polarity
            && exits_target_outward_to_border(rectified, traced_entry, raw_tail, out_dir);
        let unsharp_shaft_ambiguous =
            clear_polarity && !has_sharp_shaft_contrast(rectified, ev.seg.a, ev.seg.b, ev.seg.dir);
        let border_only_unverified = clear_polarity
            && win_raw_cue < 3.5
            && (ev.seg.length() < 55.0
                || !has_clean_tip_termination(rectified, &bg, traced_entry, out_dir));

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
        } else if black_ring_entry_ambiguous
            || continuation_ambiguous
            || outward_border_ambiguous
            || unsharp_shaft_ambiguous
            || border_only_unverified
        {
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

        // Split into runs allowing gaps <= 9 px (or <= 115 px if gap midpoint lies in Black ring)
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
                6.0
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

        // Trim isolated far-side specks (< 8 points) across a wide Black-ring gap (> 18 px)
        while best_run.len() >= 10 {
            let n = best_run.len();
            if best_run[n - 1].0 - best_run[n - 2].0 > 18.0 {
                best_run.pop();
            } else if n >= 10 && best_run[1].0 - best_run[0].0 > 18.0 {
                best_run.remove(0);
            } else {
                let mut split_trim = None;
                for k in 1..n {
                    if best_run[k].0 - best_run[k - 1].0 > 18.0 {
                        if k < 8 {
                            split_trim = Some((true, k));
                            break;
                        } else if n - k < 8 {
                            split_trim = Some((false, k));
                            break;
                        }
                    }
                }
                match split_trim {
                    Some((true, k)) => {
                        best_run.drain(0..k);
                    }
                    Some((false, k)) => {
                        best_run.truncate(k);
                    }
                    None => break,
                }
            }
        }

        if best_run.len() < 24 {
            for &(_, _, p_idx) in &best_run {
                active[p_idx] = false;
            }
            continue;
        }

        let span = best_run[best_run.len() - 1].0 - best_run[0].0;
        if span < 42.0 {
            for &(_, _, p_idx) in &best_run {
                active[p_idx] = false;
            }
            continue;
        }

        // PCA refit on best_run
        let run_pts: Vec<[f64; 2]> = best_run.iter().map(|&(_, _, idx)| dark_pts[idx]).collect();
        let (mean, dir, mean_perp) = pca_line(&run_pts);

        // Erase active pixels along this segment span (+-8.5 px lateral to suppress parallel fringes)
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
            if perp <= 8.5 && t >= t_min - 5.0 && t <= t_max + 5.0 {
                active[p_idx] = false;
            }
        }

        // Reject overly thick blobs/straps, hole clusters, ring-tangent hairline arcs, or outer border edges
        let seg_len = t_max - t_min;
        let aspect = seg_len / (2.0 * mean_perp.max(1.0));
        if mean_perp > 4.2 || seg_len < 42.0 || aspect < 5.5 {
            continue;
        }

        let seg_a = [mean[0] + t_min * dir[0], mean[1] + t_min * dir[1]];
        let seg_b = [mean[0] + t_max * dir[0], mean[1] + t_max * dir[1]];
        if is_ring_hairline_chord(seg_a, seg_b, dir)
            || is_outer_border_segment(seg_a, seg_b)
            || !has_continuous_centerline_support(img, _bg, seg_a, seg_b, dir, seg_len)
        {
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

fn has_continuous_centerline_support(
    img: &RgbImage,
    bg: &RingSectorBackground,
    a: [f64; 2],
    b: [f64; 2],
    dir: [f64; 2],
    seg_len: f64,
) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let perp = [-dir[1], dir[0]];
    let steps = seg_len.ceil().max(8.0) as usize;
    let mut valid = 0usize;
    let mut filled = 0usize;
    let mut cur_run = 0usize;
    let mut max_run = 0usize;

    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let cx = a[0] + t * (b[0] - a[0]);
        let cy = a[1] + t * (b[1] - a[1]);
        let r_norm = (cx - center).hypot(cy - center) / CANONICAL_RING1_RADIUS_PX;
        if (0.58..=0.82).contains(&r_norm) {
            continue;
        }

        let mut max_anomaly = 0.0_f64;
        let mut any_valid = false;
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
            any_valid = true;
            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            let bg_rgb = bg.sample(f64::from(u), f64::from(v));
            max_anomaly = max_anomaly.max(rgb_dist(px, bg_rgb));
        }
        if any_valid {
            valid += 1;
            if max_anomaly >= 35.0 {
                filled += 1;
                cur_run += 1;
                max_run = max_run.max(cur_run);
            } else {
                cur_run = 0;
            }
        }
    }

    if valid == 0 {
        return false;
    }
    let fill_frac = filled as f64 / valid as f64;
    let min_fill = if seg_len < 65.0 { 0.72 } else { 0.62 };
    let min_run = if seg_len < 65.0 { 20 } else { 18 };
    fill_frac >= min_fill && max_run >= min_run
}

fn merge_collinear_segments(
    mut segs: Vec<ShaftSegment>,
    img: &RgbImage,
    bg: &RingSectorBackground,
) -> Vec<ShaftSegment> {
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
                let in_black = (0.57..=0.83).contains(&mid_r);
                let gap_ok = if in_black {
                    gap <= 115.0
                } else if gap <= 14.0 {
                    true
                } else if gap <= 26.0 {
                    let gap_mid_t = if cand_lo > cur_hi {
                        0.5 * (cur_hi + cand_lo)
                    } else {
                        0.5 * (cand_hi + cur_lo)
                    };
                    let gx = cur.a[0] + gap_mid_t * cur.dir[0];
                    let gy = cur.a[1] + gap_mid_t * cur.dir[1];
                    gap_midpoint_anomaly(img, bg, [gx, gy]) >= 28.0
                } else {
                    false
                };
                if gap_ok || overlap > 8.0 {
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

fn gap_midpoint_anomaly(img: &RgbImage, bg: &RingSectorBackground, pt: [f64; 2]) -> f64 {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let mut best = 0.0_f64;
    for dv in -2..=2 {
        let v = pt[1].round() as i32 + dv;
        if v < 0 || v >= size {
            continue;
        }
        for du in -2..=2 {
            let u = pt[0].round() as i32 + du;
            if u < 0 || u >= size {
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
            best = best.max(rgb_dist(px, bg_rgb));
        }
    }
    best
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
    let mut pos_vane_hits = 0u32;
    let mut neg_vane_hits = 0u32;

    for t in -12..=max_t {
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
        for l in -16_i32..=16 {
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
            let is_orange_candidate = t >= -8
                && px[0] >= 155.0
                && px[0] >= bg_rgb[0] - 15.0
                && px[0] > px[2] + 60.0
                && px[1] >= px[2] + 18.0
                && px[1] >= 42.0
                && px[1] <= 0.62 * px[0]
                && (px[0] - px[1]) >= 65.0
                && (px[0] - bg_rgb[0]).abs() + (px[1] - bg_rgb[1]).abs() >= 45.0;
            let is_orange_nock = if is_orange_candidate {
                let r_px = (f64::from(u) - center).hypot(f64::from(v) - center);
                let r_norm = r_px / CANONICAL_RING1_RADIUS_PX;
                if (r_norm - 0.20).abs() <= 0.010 {
                    let r_in = ((r_px - 8.0).max(0.0) / RADIAL_BIN_PX as f64).floor() as usize;
                    let r_out = (((r_px + 8.0) / RADIAL_BIN_PX as f64).floor() as usize)
                        .min(NUM_RADIAL_BINS - 1);
                    let bg_in = bg.radial_only[r_in.min(NUM_RADIAL_BINS - 1)];
                    let bg_out = bg.radial_only[r_out];
                    let d_in = rgb_dist(px, bg_in);
                    let d_out = rgb_dist(px, bg_out);
                    let d_pair = rgb_dist(bg_in, bg_out);
                    d_in + d_out > d_pair + 12.0
                } else {
                    true
                }
            } else {
                false
            };
            if is_orange_nock {
                nock_score += 0.50;
            }

            // Bright white fletching vane contrast flanking shaft (sunlight or shadow)
            let px_l = luma(px);
            let bg_l = luma(bg_rgb);
            let px_max = px[0].max(px[1]).max(px[2]);
            let px_chroma = px_max - px[0].min(px[1]).min(px[2]);
            let is_white_vane =
                t >= -8 && px_l >= 125.0 && (px_l - bg_l) >= 32.0 && px_chroma <= 36.0;
            if is_white_vane {
                vane_score += 0.14;
            } else if !is_orange_nock && px_max >= 120.0 && (4..=15).contains(&l.abs()) {
                let dx_u = f64::from(u) - center;
                let dy_v = f64::from(v) - center;
                let r_px = dx_u.hypot(dy_v);
                let r_bin =
                    ((r_px / RADIAL_BIN_PX as f64).floor() as usize).min(NUM_RADIAL_BINS - 1);
                let radial_bg = bg.radial_only[r_bin];
                let radial_bg_l = luma(radial_bg);
                let matches_neighbor_ring_color = if r_px > 6.0 {
                    let r_in = ((r_px - 10.0).max(0.0) / RADIAL_BIN_PX as f64).floor() as usize;
                    let r_out = (((r_px + 10.0) / RADIAL_BIN_PX as f64).floor() as usize)
                        .min(NUM_RADIAL_BINS - 1);
                    let bg_in = bg.radial_only[r_in.min(NUM_RADIAL_BINS - 1)];
                    let bg_out = bg.radial_only[r_out];
                    let d_px_in = rgb_dist(px, bg_in);
                    let d_px_out = rgb_dist(px, bg_out);
                    let d_px_rad = rgb_dist(px, radial_bg);
                    let is_blend_in_out = d_px_in + d_px_out <= rgb_dist(bg_in, bg_out) + 20.0;
                    let is_blend_rad_in = d_px_rad + d_px_in <= rgb_dist(radial_bg, bg_in) + 20.0;
                    let is_blend_rad_out =
                        d_px_rad + d_px_out <= rgb_dist(radial_bg, bg_out) + 20.0;
                    d_px_in <= 45.0
                        || d_px_out <= 45.0
                        || is_blend_in_out
                        || is_blend_rad_in
                        || is_blend_rad_out
                } else {
                    false
                };
                if !matches_neighbor_ring_color
                    && rgb_dist(px, radial_bg) >= 62.0
                    && (px_l >= radial_bg_l + 22.0 || chroma_dir_dist(px, radial_bg) >= 0.22)
                {
                    if l > 0 {
                        pos_vane_hits += 1;
                    } else {
                        neg_vane_hits += 1;
                    }
                }
            }
        }
    }

    let total_colored_vanes = pos_vane_hits + neg_vane_hits;
    let colored_vane_bonus =
        if pos_vane_hits >= 8 && neg_vane_hits >= 8 && total_colored_vanes >= 24 {
            (f64::from(total_colored_vanes) * 0.16).min(20.0)
        } else {
            0.0
        };

    nock_score.min(35.0) + (vane_score + colored_vane_bonus).min(25.0)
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
    bg: &RingSectorBackground,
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
    for step in -8..=26 {
        let tf = f64::from(step);
        let cx = coarse_entry[0] + tf * out_dir[0];
        let cy = coarse_entry[1] + tf * out_dir[1];
        let mut max_drop = 0.0_f64;
        let mut has_opaque = false;
        let mut max_center_bg_dist = 0.0_f64;
        let mut min_center_l = 255.0_f64;
        let mut bg_l_at_min = 0.0_f64;
        for lat in -2_i32..=2 {
            let lf = f64::from(lat);
            let u = (cx + lf * perp[0]).round() as i32;
            let v = (cy + lf * perp[1]).round() as i32;
            if u >= 0 && v >= 0 && u < size && v < size {
                let idx = (v as usize) * (size as usize) + (u as usize);
                let px = img.get_pixel(u as u32, v as u32).0;
                if dark_mask[idx] {
                    has_opaque = true;
                    max_drop = max_drop.max(f64::from(dark_drops[idx]));
                } else if !is_oob_fill(px) {
                    let px_max = px[0].max(px[1]).max(px[2]);
                    if px_max <= 108 {
                        max_drop = max_drop.max(f64::from(dark_drops[idx]));
                    }
                }
                if !is_oob_fill(px) {
                    let px_f = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])];
                    let bg_rgb = bg.sample(f64::from(u), f64::from(v));
                    let px_l = luma(px_f);
                    if px_l < min_center_l {
                        min_center_l = px_l;
                        bg_l_at_min = luma(bg_rgb);
                    }
                    max_center_bg_dist = max_center_bg_dist.max(rgb_dist(px_f, bg_rgb));
                }
            }
        }

        let mut flank_dist_sum = 0.0_f64;
        let mut flank_count = 0u32;
        for sign in [-6.0_f64, 6.0_f64] {
            let u = (cx + sign * perp[0]).round() as i32;
            let v = (cy + sign * perp[1]).round() as i32;
            if u >= 0 && v >= 0 && u < size && v < size {
                let px = img.get_pixel(u as u32, v as u32).0;
                if !is_oob_fill(px) {
                    let px_f = [f64::from(px[0]), f64::from(px[1]), f64::from(px[2])];
                    let bg_rgb = bg.sample(f64::from(u), f64::from(v));
                    flank_dist_sum += rgb_dist(px_f, bg_rgb);
                    flank_count += 1;
                }
            }
        }
        let has_ridge = if flank_count > 0 {
            let flank_anomaly = flank_dist_sum / f64::from(flank_count);
            let warm_dark_contrast =
                min_center_l <= 0.60 * bg_l_at_min && (bg_l_at_min - min_center_l) >= 35.0;
            flank_anomaly <= 32.0
                && max_center_bg_dist >= 48.0
                && (max_center_bg_dist >= flank_anomaly + 22.0 || warm_dark_contrast)
        } else {
            false
        };

        if (has_opaque && max_drop >= drop_thresh) || has_ridge {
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

/// Guards against fragmented shaft tips where a dark or specular/chromatic ridge continues just past `entry`.
fn has_forward_shaft_continuation(
    img: &RgbImage,
    bg: &RingSectorBackground,
    entry: [f64; 2],
    out_dir: [f64; 2],
) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let perp = [-out_dir[1], out_dir[0]];
    let mut near_valid = 0u32;
    let mut near_cont = 0u32;
    let mut cur_consec_near = 0u32;
    let mut max_consec_near = 0u32;
    let mut wide_valid = 0u32;
    let mut wide_cont = 0u32;
    let mut early_flank_shadow = 0u32;

    for step in 2..=24 {
        let tf = f64::from(step);
        let cx = entry[0] + tf * out_dir[0];
        let cy = entry[1] + tf * out_dir[1];
        let center_r_norm = (cx - center).hypot(cy - center) / CANONICAL_RING1_RADIUS_PX;
        let step_on_hairline = [
            0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
        ]
        .iter()
        .any(|&rk| (center_r_norm - rk).abs() <= 0.006);
        if step_on_hairline {
            continue;
        }

        let mut near_min_center_max = 255.0_f64;
        let mut near_min_center_l = 255.0_f64;
        let mut near_max_center_ridge_dist = 0.0_f64;
        let mut near_ridge_center_px: Option<[f64; 3]> = None;
        let mut near_max_center_chroma_dir = 0.0_f64;
        let mut near_any_opaque_center = false;
        let mut near_center_valid = false;

        let mut wide_min_center_max = 255.0_f64;
        let mut wide_min_center_l = 255.0_f64;
        let mut wide_max_center_ridge_dist = 0.0_f64;
        let mut wide_ridge_center_px: Option<[f64; 3]> = None;
        let mut wide_max_center_chroma_dir = 0.0_f64;
        let mut wide_center_valid = false;

        for lat in -2_i32..=2 {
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
            wide_center_valid = true;
            let px = [
                f64::from(px_u8[0]),
                f64::from(px_u8[1]),
                f64::from(px_u8[2]),
            ];
            let bg_rgb = bg.sample(f64::from(u), f64::from(v));
            let px_l = luma(px);
            let bg_l = luma(bg_rgb);
            let px_max = px[0].max(px[1]).max(px[2]);
            let px_chroma = px_max - px[0].min(px[1]).min(px[2]);
            let bg_chroma =
                bg_rgb[0].max(bg_rgb[1]).max(bg_rgb[2]) - bg_rgb[0].min(bg_rgb[1]).min(bg_rgb[2]);
            let sat_ratio = px_chroma / px_max.max(1.0);
            let is_achromatic_opaque = px_chroma <= 34.0 || sat_ratio <= 0.40;
            let shadow_ok = if bg_chroma >= 55.0 {
                px_chroma <= 0.50 * bg_chroma + 6.0 && is_achromatic_opaque
            } else {
                is_achromatic_opaque
            };
            let cdir = chroma_dir_dist(px, bg_rgb);
            let r_u =
                (f64::from(u) - center).hypot(f64::from(v) - center) / CANONICAL_RING1_RADIUS_PX;
            let on_hairline = [
                0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00,
            ]
            .iter()
            .any(|&rk| (r_u - rk).abs() <= 0.007);
            let ridge_dist = if !on_hairline && (px_l > bg_l + 10.0 || cdir >= 0.12) {
                rgb_dist(px, bg_rgb)
            } else {
                0.0
            };

            wide_min_center_max = wide_min_center_max.min(px_max);
            wide_min_center_l = wide_min_center_l.min(px_l);
            wide_max_center_chroma_dir = wide_max_center_chroma_dir.max(cdir);
            if ridge_dist > wide_max_center_ridge_dist {
                wide_max_center_ridge_dist = ridge_dist;
                wide_ridge_center_px = Some(px);
            }

            if lat.abs() <= 1 {
                near_center_valid = true;
                if px_max <= 115.0 && shadow_ok {
                    near_any_opaque_center = true;
                }
                near_min_center_max = near_min_center_max.min(px_max);
                near_min_center_l = near_min_center_l.min(px_l);
                near_max_center_chroma_dir = near_max_center_chroma_dir.max(cdir);
                if ridge_dist > near_max_center_ridge_dist {
                    near_max_center_ridge_dist = ridge_dist;
                    near_ridge_center_px = Some(px);
                }
            }
        }
        if !wide_center_valid {
            continue;
        }

        struct FlankSample {
            l_sum: f64,
            max_sum: f64,
            rgbs: [Option<([f64; 3], [f64; 3])>; 2],
            count: usize,
        }

        let sample_flanks = |offset: f64| -> FlankSample {
            let mut l_sum = 0.0_f64;
            let mut max_sum = 0.0_f64;
            let mut rgbs: [Option<([f64; 3], [f64; 3])>; 2] = [None, None];
            let mut count = 0usize;
            for (idx_f, sign) in [-offset, offset].iter().enumerate() {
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
                let flank_bg = bg.radial_sample(f64::from(u), f64::from(v));
                l_sum += luma(px);
                max_sum += px[0].max(px[1]).max(px[2]);
                rgbs[idx_f] = Some((px, flank_bg));
                count += 1;
            }
            FlankSample {
                l_sum,
                max_sum,
                rgbs,
                count,
            }
        };

        let bilateral_dist =
            |center_px: Option<[f64; 3]>, rgbs: [Option<([f64; 3], [f64; 3])>; 2]| -> f64 {
                match (center_px, rgbs[0], rgbs[1]) {
                    (Some(c), Some((f0, _)), Some((f1, _))) => rgb_dist(c, f0).min(rgb_dist(c, f1)),
                    (Some(c), Some((f0, _)), None) => rgb_dist(c, f0),
                    (Some(c), None, Some((f1, _))) => rgb_dist(c, f1),
                    _ => 0.0,
                }
            };

        let same_ring_flank_shadow = |rgbs: [Option<([f64; 3], [f64; 3])>; 2]| -> bool {
            let (Some((f0, bg0)), Some((f1, bg1))) = (rgbs[0], rgbs[1]) else {
                return false;
            };
            if rgb_dist(bg0, bg1) > 45.0 || rgb_dist(f0, f1) < 85.0 {
                return false;
            }
            let (dark_px, dark_bg) = if luma(f0) <= luma(f1) {
                (f0, bg0)
            } else {
                (f1, bg1)
            };
            luma(dark_px) <= luma(dark_bg) - 35.0 && rgb_dist(dark_px, dark_bg) >= 55.0
        };

        let step_continues = |min_center_max: f64,
                              min_center_l: f64,
                              max_center_ridge_dist: f64,
                              ridge_center_px: Option<[f64; 3]>,
                              max_center_chroma_dir: f64,
                              require_opaque: bool,
                              any_opaque: bool,
                              flank: &FlankSample|
         -> bool {
            let flank_l = flank.l_sum / (flank.count as f64);
            let flank_max = flank.max_sum / (flank.count as f64);
            let bilateral_ridge_dist = bilateral_dist(ridge_center_px, flank.rgbs);
            let linear_drop = (flank_l - min_center_l).max(0.70 * (flank_max - min_center_max));
            let warm_wood_cont = flank_l >= 145.0
                && min_center_l <= 0.78 * flank_l
                && (flank_l - min_center_l) >= 42.0
                && max_center_chroma_dir >= 0.08;
            let dark_cont =
                ((!require_opaque || any_opaque) && min_center_max <= 115.0 && linear_drop >= 18.0)
                    || warm_wood_cont;
            let ridge_cont = max_center_ridge_dist >= 40.0 && bilateral_ridge_dist >= 38.0;
            dark_cont || ridge_cont
        };

        if step <= 14 && near_center_valid {
            let flank = sample_flanks(6.0);
            if flank.count > 0 {
                near_valid += 1;
                if step_continues(
                    near_min_center_max,
                    near_min_center_l,
                    near_max_center_ridge_dist,
                    near_ridge_center_px,
                    near_max_center_chroma_dir,
                    true,
                    near_any_opaque_center,
                    &flank,
                ) {
                    near_cont += 1;
                    cur_consec_near += 1;
                    max_consec_near = max_consec_near.max(cur_consec_near);
                } else {
                    cur_consec_near = 0;
                }
            }
        }
        let flank = sample_flanks(8.0);
        if flank.count > 0 {
            if step <= 7 && same_ring_flank_shadow(flank.rgbs) {
                early_flank_shadow += 1;
            }
            if step >= 4 {
                wide_valid += 1;
                if step_continues(
                    wide_min_center_max,
                    wide_min_center_l,
                    wide_max_center_ridge_dist,
                    wide_ridge_center_px,
                    wide_max_center_chroma_dir,
                    false,
                    true,
                    &flank,
                ) {
                    wide_cont += 1;
                }
            }
        }
    }

    max_consec_near >= 6
        || (near_valid >= 6 && (near_cont * 100) >= (near_valid * 50))
        || (wide_valid >= 10 && (wide_cont * 100) >= (wide_valid * 60))
        || (early_flank_shadow >= 4 && (max_consec_near >= 4 || near_cont >= 5 || wide_cont >= 7))
}

/// Guards against backwards polarity where the putative entry end heads outward off the target rim.
fn exits_target_outward_to_border(
    img: &RgbImage,
    entry: [f64; 2],
    tail: [f64; 2],
    out_dir: [f64; 2],
) -> bool {
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let dx = entry[0] - center;
    let dy = entry[1] - center;
    let r_px = dx.hypot(dy);
    let r_entry = r_px / CANONICAL_RING1_RADIUS_PX;
    let r_tail = (tail[0] - center).hypot(tail[1] - center) / CANONICAL_RING1_RADIUS_PX;
    if r_entry < 0.78 || r_entry <= r_tail || r_px < 1e-6 {
        return false;
    }
    let radial_proj = (dx * out_dir[0] + dy * out_dir[1]) / r_px;
    if radial_proj <= 0.25 {
        return false;
    }
    if endpoint_border_bonus(img, entry, tail) > 0.0 {
        return true;
    }
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    for step in 4..=36 {
        let tf = f64::from(step);
        let fx = entry[0] + tf * out_dir[0];
        let fy = entry[1] + tf * out_dir[1];
        let r_step = (fx - center).hypot(fy - center) / CANONICAL_RING1_RADIUS_PX;
        let u = fx.round() as i32;
        let v = fy.round() as i32;
        if u < 0 || v < 0 || u >= size || v >= size || r_step >= 0.96 {
            return true;
        }
        if is_oob_fill(img.get_pixel(u as u32, v as u32).0) {
            return true;
        }
    }
    false
}

/// Requires sharp bilateral centerline-to-flank contrast outside the Black ring before confirming.
fn has_sharp_shaft_contrast(img: &RgbImage, a: [f64; 2], b: [f64; 2], dir: [f64; 2]) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let perp = [-dir[1], dir[0]];
    let len = (b[0] - a[0]).hypot(b[1] - a[1]);
    let samples = (len / 4.0).floor().max(4.0) as usize;
    let mut contrasts = Vec::with_capacity(samples);

    for i in 1..samples {
        let t = i as f64 / samples as f64;
        let cx = a[0] + t * (b[0] - a[0]);
        let cy = a[1] + t * (b[1] - a[1]);
        let r_norm = (cx - center).hypot(cy - center) / CANONICAL_RING1_RADIUS_PX;
        if (0.58..=0.82).contains(&r_norm) {
            continue;
        }
        let mut flank_pos: Option<[f64; 3]> = None;
        let mut flank_neg: Option<[f64; 3]> = None;
        for (slot, sign) in [(&mut flank_pos, 6.0_f64), (&mut flank_neg, -6.0_f64)] {
            let u = (cx + sign * perp[0]).round() as i32;
            let v = (cy + sign * perp[1]).round() as i32;
            if u >= 0 && v >= 0 && u < size && v < size {
                let px_u8 = img.get_pixel(u as u32, v as u32).0;
                if !is_oob_fill(px_u8) {
                    *slot = Some([
                        f64::from(px_u8[0]),
                        f64::from(px_u8[1]),
                        f64::from(px_u8[2]),
                    ]);
                }
            }
        }
        let (Some(fp), Some(fn_)) = (flank_pos, flank_neg) else {
            continue;
        };
        let mut best_c = 0.0_f64;
        for lat in -1..=1 {
            let lf = f64::from(lat);
            let u = (cx + lf * perp[0]).round() as i32;
            let v = (cy + lf * perp[1]).round() as i32;
            if u >= 0 && v >= 0 && u < size && v < size {
                let px_u8 = img.get_pixel(u as u32, v as u32).0;
                if !is_oob_fill(px_u8) {
                    let c = [
                        f64::from(px_u8[0]),
                        f64::from(px_u8[1]),
                        f64::from(px_u8[2]),
                    ];
                    best_c = best_c.max(rgb_dist(c, fp).min(rgb_dist(c, fn_)));
                }
            }
        }
        contrasts.push(best_c);
    }

    if contrasts.len() < 4 {
        return false;
    }
    contrasts.sort_by(|x, y| x.total_cmp(y));
    contrasts[contrasts.len() / 2] >= 28.0
}

/// Verifies clean target background immediately past `entry` when polarity relied on border exit alone.
fn has_clean_tip_termination(
    img: &RgbImage,
    bg: &RingSectorBackground,
    entry: [f64; 2],
    out_dir: [f64; 2],
) -> bool {
    let size = CANONICAL_RECTIFIED_SIZE as i32;
    let mut dists = Vec::with_capacity(10);
    for step in 6..=15 {
        let tf = f64::from(step);
        let u = (entry[0] + tf * out_dir[0]).round() as i32;
        let v = (entry[1] + tf * out_dir[1]).round() as i32;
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
        dists.push(rgb_dist(px, bg_rgb));
    }
    if dists.len() < 5 {
        return false;
    }
    dists.sort_by(|a, b| a.total_cmp(b));
    dists[dists.len() / 2] <= 32.0
}
