use std::cmp::Ordering;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use image::imageops::{resize, FilterType};
use image::RgbImage;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::arrow_detect::{
    ArrowDetectConfig, ArrowDetector, ClassicalArrowDetector, DetectedArrow,
};
use crate::error::ScorerError;
use crate::schema::AbstainReason;
use crate::target_detect::{
    TargetGeometryReport, CANONICAL_RECTIFIED_SIZE, CANONICAL_RING1_RADIUS_PX,
};

pub const DEFAULT_ONNX_INPUT_SIZE: u32 = 512;
pub const ONNX_DETECTION_STRIDE: usize = 7;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxDetectorConfig {
    pub input_size: u32,
    pub score_floor: f64,
    pub nms_radius_norm: f64,
    pub min_tip_uncertainty_norm: f64,
    pub max_occlusion_prob: f64,
    pub expected_sha256: String,
    pub ort_dylib_path: Option<PathBuf>,
}

impl Default for OnnxDetectorConfig {
    fn default() -> Self {
        Self {
            input_size: DEFAULT_ONNX_INPUT_SIZE,
            score_floor: 0.25,
            nms_radius_norm: 0.025,
            min_tip_uncertainty_norm: 0.005,
            max_occlusion_prob: 0.35,
            expected_sha256: String::new(),
            ort_dylib_path: None,
        }
    }
}

impl OnnxDetectorConfig {
    pub fn validate(&self) -> Result<(), ScorerError> {
        if self.input_size == 0 || !self.input_size.is_multiple_of(32) {
            return Err(ScorerError::InvalidModelConfig(format!(
                "input_size ({}) must be > 0 and divisible by 32",
                self.input_size
            )));
        }
        if !self.score_floor.is_finite() || !(0.0..=1.0).contains(&self.score_floor) {
            return Err(ScorerError::InvalidModelConfig(format!(
                "score_floor ({}) must be within [0.0, 1.0]",
                self.score_floor
            )));
        }
        if !self.nms_radius_norm.is_finite() || self.nms_radius_norm <= 0.0 {
            return Err(ScorerError::InvalidModelConfig(format!(
                "nms_radius_norm ({}) must be > 0.0",
                self.nms_radius_norm
            )));
        }
        if !self.min_tip_uncertainty_norm.is_finite() || self.min_tip_uncertainty_norm < 0.0 {
            return Err(ScorerError::InvalidModelConfig(format!(
                "min_tip_uncertainty_norm ({}) must be >= 0.0",
                self.min_tip_uncertainty_norm
            )));
        }
        if !self.max_occlusion_prob.is_finite() || !(0.0..=1.0).contains(&self.max_occlusion_prob) {
            return Err(ScorerError::InvalidModelConfig(format!(
                "max_occlusion_prob ({}) must be within [0.0, 1.0]",
                self.max_occlusion_prob
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawOnnxDetection {
    pub entry_xy_norm: [f64; 2],
    pub tail_xy_norm: [f64; 2],
    pub tip_uncertainty_norm: f64,
    pub confidence: f64,
    pub occluded_prob: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HybridDetectorConfig {
    pub match_radius_norm: f64,
    pub max_disagreement_norm: f64,
}

impl Default for HybridDetectorConfig {
    fn default() -> Self {
        Self {
            match_radius_norm: 0.040,
            max_disagreement_norm: 0.025,
        }
    }
}

impl HybridDetectorConfig {
    pub fn validate(&self) -> Result<(), ScorerError> {
        if !self.match_radius_norm.is_finite() || self.match_radius_norm <= 0.0 {
            return Err(ScorerError::InvalidModelConfig(format!(
                "match_radius_norm ({}) must be > 0.0",
                self.match_radius_norm
            )));
        }
        if !self.max_disagreement_norm.is_finite() || self.max_disagreement_norm <= 0.0 {
            return Err(ScorerError::InvalidModelConfig(format!(
                "max_disagreement_norm ({}) must be > 0.0",
                self.max_disagreement_norm
            )));
        }
        Ok(())
    }
}

pub struct OnnxArrowDetector {
    config: OnnxDetectorConfig,
    session: Mutex<Session>,
}

impl OnnxArrowDetector {
    pub fn from_model_file(
        model_path: impl AsRef<Path>,
        config: OnnxDetectorConfig,
    ) -> Result<Self, ScorerError> {
        config.validate()?;
        let model_bytes = verify_model_sha256(model_path.as_ref(), &config.expected_sha256)?;

        let env_builder = if let Some(ref dylib_path) = config.ort_dylib_path {
            ort::init_from(dylib_path).map_err(|e| ScorerError::InferenceFailed(e.to_string()))?
        } else {
            ort::init()
        };
        let env = env_builder
            .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
            .build()
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?;

        let session = Session::builder(&env)
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?
            .with_execution_providers([ort::ep::CPU::default().build().error_on_failure()])
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?
            .with_intra_threads(1)
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?
            .with_inter_threads(1)
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?
            .commit_from_memory(&model_bytes)
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?;

        Ok(Self {
            config,
            session: Mutex::new(session),
        })
    }

    pub fn config(&self) -> &OnnxDetectorConfig {
        &self.config
    }
}

impl ArrowDetector for OnnxArrowDetector {
    fn detect_arrows(
        &self,
        rectified: &RgbImage,
        _geometry: &TargetGeometryReport,
        config: &ArrowDetectConfig,
    ) -> Result<Vec<DetectedArrow>, ScorerError> {
        let tensor_data = rectified_to_nchw_rgb(rectified, self.config.input_size)?;
        let s = self.config.input_size as usize;
        let input_tensor = Tensor::from_array(([1usize, 3, s, s], tensor_data))
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?;

        let mut session = self
            .session
            .lock()
            .map_err(|e| ScorerError::InferenceFailed(format!("session lock poisoned: {e}")))?;

        let outputs = session
            .run(ort::inputs![input_tensor])
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?;

        let (shape, raw_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|e| ScorerError::InferenceFailed(e.to_string()))?;

        let valid_shape = match shape.len() {
            2 => shape[1] == ONNX_DETECTION_STRIDE as i64 && shape[0] >= 0,
            3 => shape[0] == 1 && shape[2] == ONNX_DETECTION_STRIDE as i64 && shape[1] >= 0,
            _ => false,
        };
        if !valid_shape {
            return Err(ScorerError::InferenceFailed(format!(
                "unexpected ONNX output shape {shape:?}: expected [1, N, {ONNX_DETECTION_STRIDE}] or [N, {ONNX_DETECTION_STRIDE}]"
            )));
        }

        decode_onnx_detections(raw_slice, config, &self.config)
    }
}

pub struct HybridArrowDetector<M: ArrowDetector> {
    pub ml_detector: M,
    pub hybrid_config: HybridDetectorConfig,
}

impl<M: ArrowDetector> HybridArrowDetector<M> {
    pub fn new(ml_detector: M, hybrid_config: HybridDetectorConfig) -> Result<Self, ScorerError> {
        hybrid_config.validate()?;
        Ok(Self {
            ml_detector,
            hybrid_config,
        })
    }
}

impl<M: ArrowDetector> ArrowDetector for HybridArrowDetector<M> {
    fn detect_arrows(
        &self,
        rectified: &RgbImage,
        geometry: &TargetGeometryReport,
        config: &ArrowDetectConfig,
    ) -> Result<Vec<DetectedArrow>, ScorerError> {
        self.hybrid_config.validate()?;
        let classical = ClassicalArrowDetector.detect_arrows(rectified, geometry, config)?;
        let ml = self
            .ml_detector
            .detect_arrows(rectified, geometry, config)?;

        let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
        let to_norm = |px: [f64; 2]| {
            [
                (px[0] - center) / CANONICAL_RING1_RADIUS_PX,
                (px[1] - center) / CANONICAL_RING1_RADIUS_PX,
            ]
        };

        let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
        for (ci, c) in classical.iter().enumerate() {
            let c_tail_norm = to_norm(c.tail_px_rectified);
            for (mi, m) in ml.iter().enumerate() {
                let d_entry = dist2(c.entry_xy_norm, m.entry_xy_norm);
                let d = if c.abstain_reason == Some(AbstainReason::LowDetectionConfidence) {
                    d_entry.min(dist2(c_tail_norm, m.entry_xy_norm))
                } else {
                    d_entry
                };
                if d <= self.hybrid_config.match_radius_norm {
                    pairs.push((d, ci, mi));
                }
            }
        }

        pairs.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| compare_detected_coord(&classical[a.1], &classical[b.1]))
                .then_with(|| compare_detected_coord(&ml[a.2], &ml[b.2]))
        });

        let mut c_used = vec![false; classical.len()];
        let mut m_used = vec![false; ml.len()];
        let mut out = Vec::with_capacity(classical.len() + ml.len());

        for (d, ci, mi) in pairs {
            if c_used[ci] || m_used[mi] {
                continue;
            }
            c_used[ci] = true;
            m_used[mi] = true;

            let c = &classical[ci];
            let m = &ml[mi];
            let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;

            match (c.abstain_reason, m.abstain_reason) {
                (None, None) => {
                    let avg_xy = [
                        (c.entry_xy_norm[0] + m.entry_xy_norm[0]) * 0.5,
                        (c.entry_xy_norm[1] + m.entry_xy_norm[1]) * 0.5,
                    ];
                    let avg_px = [
                        center + avg_xy[0] * CANONICAL_RING1_RADIUS_PX,
                        center + avg_xy[1] * CANONICAL_RING1_RADIUS_PX,
                    ];
                    let inflated_unc = c
                        .tip_uncertainty_norm
                        .max(m.tip_uncertainty_norm)
                        .hypot(d * 0.5);
                    if d > self.hybrid_config.max_disagreement_norm {
                        out.push(DetectedArrow {
                            entry_px_rectified: avg_px,
                            tail_px_rectified: c.tail_px_rectified,
                            entry_xy_norm: avg_xy,
                            tip_uncertainty_norm: inflated_unc,
                            confidence: c.confidence.min(m.confidence).min(0.60),
                            abstain_reason: Some(AbstainReason::LowDetectionConfidence),
                        });
                    } else {
                        out.push(DetectedArrow {
                            entry_px_rectified: avg_px,
                            tail_px_rectified: c.tail_px_rectified,
                            entry_xy_norm: avg_xy,
                            tip_uncertainty_norm: inflated_unc,
                            confidence: c.confidence.max(m.confidence),
                            abstain_reason: None,
                        });
                    }
                }
                (Some(_), None) => out.push(m.clone()),
                (None, Some(AbstainReason::OccludedEntryPoint)) => {
                    let mut flagged = c.clone();
                    flagged.abstain_reason = Some(AbstainReason::OccludedEntryPoint);
                    flagged.confidence = flagged.confidence.min(m.confidence);
                    out.push(flagged);
                }
                (None, Some(_)) => out.push(c.clone()),
                (Some(c_reason), Some(_)) => {
                    let mut kept = if c.tip_uncertainty_norm <= m.tip_uncertainty_norm {
                        c.clone()
                    } else {
                        m.clone()
                    };
                    if kept.abstain_reason.is_none() {
                        kept.abstain_reason = Some(c_reason);
                    }
                    out.push(kept);
                }
            }
        }

        for (ci, c) in classical.iter().enumerate() {
            if !c_used[ci] {
                out.push(c.clone());
            }
        }
        for (mi, m) in ml.iter().enumerate() {
            if !m_used[mi] {
                out.push(m.clone());
            }
        }

        sort_detected_arrows(&mut out);
        Ok(out)
    }
}

pub fn compute_sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

pub fn verify_model_sha256(model_path: &Path, expected_hex: &str) -> Result<Vec<u8>, ScorerError> {
    let expected = expected_hex.trim().to_ascii_lowercase();
    if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ScorerError::InvalidModelConfig(format!(
            "expected SHA-256 must be 64 hexadecimal characters, got '{}'",
            expected_hex.trim()
        )));
    }

    let bytes = fs::read(model_path)?;
    let actual = compute_sha256_hex(&bytes);
    if actual != expected {
        return Err(ScorerError::ModelChecksumMismatch { expected, actual });
    }
    Ok(bytes)
}

pub fn read_sidecar_sha256(model_path: &Path) -> Result<Option<String>, ScorerError> {
    let mut sidecar_os = model_path.as_os_str().to_os_string();
    sidecar_os.push(".sha256");
    let sidecar_path = PathBuf::from(sidecar_os);
    if !sidecar_path.is_file() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&sidecar_path)?;
    Ok(raw
        .split_whitespace()
        .next()
        .map(|s| s.to_ascii_lowercase()))
}

pub fn rectified_to_nchw_rgb(
    rectified: &RgbImage,
    input_size: u32,
) -> Result<Vec<f32>, ScorerError> {
    if rectified.width() != CANONICAL_RECTIFIED_SIZE
        || rectified.height() != CANONICAL_RECTIFIED_SIZE
    {
        return Err(ScorerError::InvalidObservation(format!(
            "rectified image must be {CANONICAL_RECTIFIED_SIZE}x{CANONICAL_RECTIFIED_SIZE}, got {}x{}",
            rectified.width(),
            rectified.height()
        )));
    }
    if input_size == 0 || !input_size.is_multiple_of(32) {
        return Err(ScorerError::InvalidModelConfig(format!(
            "input_size ({input_size}) must be > 0 and divisible by 32"
        )));
    }

    let resized = resize(rectified, input_size, input_size, FilterType::Triangle);
    let s = input_size as usize;
    let hw = s * s;
    let mut nchw = vec![0.0_f32; 3 * hw];

    for y in 0..s {
        for x in 0..s {
            let px = resized.get_pixel(x as u32, y as u32).0;
            let idx = y * s + x;
            nchw[idx] = f32::from(px[0]) / 255.0;
            nchw[hw + idx] = f32::from(px[1]) / 255.0;
            nchw[2 * hw + idx] = f32::from(px[2]) / 255.0;
        }
    }

    Ok(nchw)
}

pub fn decode_onnx_detections(
    raw_tensor: &[f32],
    arrow_cfg: &ArrowDetectConfig,
    onnx_cfg: &OnnxDetectorConfig,
) -> Result<Vec<DetectedArrow>, ScorerError> {
    onnx_cfg.validate()?;
    if !raw_tensor.len().is_multiple_of(ONNX_DETECTION_STRIDE) {
        return Err(ScorerError::InvalidObservation(format!(
            "raw ONNX detection tensor length ({}) is not a multiple of {ONNX_DETECTION_STRIDE}",
            raw_tensor.len()
        )));
    }

    let mut rows: Vec<RawOnnxDetection> =
        Vec::with_capacity(raw_tensor.len() / ONNX_DETECTION_STRIDE);
    for chunk in raw_tensor.as_chunks::<ONNX_DETECTION_STRIDE>().0 {
        if chunk.iter().any(|v| !v.is_finite()) {
            return Err(ScorerError::InvalidObservation(
                "ONNX output contains non-finite coordinate or probability".to_string(),
            ));
        }
        let raw = RawOnnxDetection {
            entry_xy_norm: [f64::from(chunk[0]), f64::from(chunk[1])],
            tail_xy_norm: [f64::from(chunk[2]), f64::from(chunk[3])],
            tip_uncertainty_norm: f64::from(chunk[4]).max(0.0),
            confidence: f64::from(chunk[5]).clamp(0.0, 1.0),
            occluded_prob: f64::from(chunk[6]).clamp(0.0, 1.0),
        };
        if raw.confidence >= onnx_cfg.score_floor {
            rows.push(raw);
        }
    }

    // Deterministic descending confidence + canonical coordinate tie-break for NMS
    rows.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.entry_xy_norm[0].total_cmp(&b.entry_xy_norm[0]))
            .then_with(|| a.entry_xy_norm[1].total_cmp(&b.entry_xy_norm[1]))
            .then_with(|| a.tail_xy_norm[0].total_cmp(&b.tail_xy_norm[0]))
            .then_with(|| a.tail_xy_norm[1].total_cmp(&b.tail_xy_norm[1]))
    });

    let mut kept: Vec<RawOnnxDetection> = Vec::with_capacity(rows.len());
    for cand in rows {
        let suppressed = kept.iter().any(|other| {
            dist2(cand.entry_xy_norm, other.entry_xy_norm) <= onnx_cfg.nms_radius_norm
        });
        if !suppressed {
            kept.push(cand);
        }
    }

    let center = f64::from(CANONICAL_RECTIFIED_SIZE) / 2.0;
    let to_px = |xy: [f64; 2]| {
        [
            center + xy[0] * CANONICAL_RING1_RADIUS_PX,
            center + xy[1] * CANONICAL_RING1_RADIUS_PX,
        ]
    };

    let mut out = Vec::with_capacity(kept.len());
    for (idx, row) in kept.iter().enumerate() {
        let entry_px = to_px(row.entry_xy_norm);
        let tail_px = to_px(row.tail_xy_norm);

        let crossing_occluded = kept.iter().enumerate().any(|(j, other)| {
            if idx == j {
                return false;
            }
            let other_entry_px = to_px(other.entry_xy_norm);
            let other_tail_px = to_px(other.tail_xy_norm);
            dist_point_to_segment(entry_px, other_entry_px, other_tail_px)
                <= arrow_cfg.occlusion_clearance_px
        });

        let occluded = row.occluded_prob >= onnx_cfg.max_occlusion_prob || crossing_occluded;
        let abstain_reason = if occluded {
            Some(AbstainReason::OccludedEntryPoint)
        } else if row.confidence < arrow_cfg.min_confidence {
            Some(AbstainReason::LowDetectionConfidence)
        } else {
            None
        };

        out.push(DetectedArrow {
            entry_px_rectified: entry_px,
            tail_px_rectified: tail_px,
            entry_xy_norm: row.entry_xy_norm,
            tip_uncertainty_norm: row
                .tip_uncertainty_norm
                .max(onnx_cfg.min_tip_uncertainty_norm),
            confidence: row.confidence,
            abstain_reason,
        });
    }

    sort_detected_arrows(&mut out);
    Ok(out)
}

fn sort_detected_arrows(detections: &mut [DetectedArrow]) {
    detections.sort_by(compare_detected_coord);
}

fn compare_detected_coord(a: &DetectedArrow, b: &DetectedArrow) -> Ordering {
    a.entry_xy_norm[0]
        .total_cmp(&b.entry_xy_norm[0])
        .then_with(|| a.entry_xy_norm[1].total_cmp(&b.entry_xy_norm[1]))
        .then_with(|| match (a.abstain_reason, b.abstain_reason) {
            (None, Some(_)) => Ordering::Less,
            (Some(_), None) => Ordering::Greater,
            (x, y) => x.cmp(&y),
        })
        .then_with(|| b.confidence.total_cmp(&a.confidence))
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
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
