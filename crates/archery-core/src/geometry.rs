use image::{Rgb, RgbImage};
use nalgebra::{DMatrix, Matrix3, Vector3};
use serde::{Deserialize, Serialize};

use crate::error::ScorerError;

/// Projective 2D homography mapping canonical target-plane coordinates `(x, y)`
/// (`(0, 0)` center, `r = 1.0` outer ring 1) to image pixel coordinates `(u, v)` and back.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Homography {
    pub target_to_image: [[f64; 3]; 3],
    pub image_to_target: [[f64; 3]; 3],
}

impl Homography {
    /// Constructs a `Homography` from a `3x3` `target -> image` projective matrix.
    pub fn from_matrix(target_to_image: Matrix3<f64>) -> Result<Self, ScorerError> {
        if target_to_image.iter().any(|v| !v.is_finite()) {
            return Err(ScorerError::TargetDetectionFailed(
                "homography matrix contains non-finite values".to_string(),
            ));
        }

        let inv = target_to_image.try_inverse().ok_or_else(|| {
            ScorerError::TargetDetectionFailed("singular homography matrix".to_string())
        })?;

        Ok(Self {
            target_to_image: matrix_to_arrays(&target_to_image),
            image_to_target: matrix_to_arrays(&inv),
        })
    }

    /// Constructs a `Homography` from a `3x3` `image -> target` projective matrix.
    pub fn from_inverse_matrix(image_to_target: Matrix3<f64>) -> Result<Self, ScorerError> {
        if image_to_target.iter().any(|v| !v.is_finite()) {
            return Err(ScorerError::TargetDetectionFailed(
                "inverse homography matrix contains non-finite values".to_string(),
            ));
        }

        let fwd = image_to_target.try_inverse().ok_or_else(|| {
            ScorerError::TargetDetectionFailed("singular inverse homography matrix".to_string())
        })?;

        Ok(Self {
            target_to_image: matrix_to_arrays(&fwd),
            image_to_target: matrix_to_arrays(&image_to_target),
        })
    }

    /// Estimates a projective homography via Hartley-normalized Direct Linear Transform (DLT).
    pub fn from_correspondences(
        target_pts: &[[f64; 2]],
        image_pts: &[[f64; 2]],
    ) -> Result<Self, ScorerError> {
        if target_pts.len() < 4 || target_pts.len() != image_pts.len() {
            return Err(ScorerError::TargetDetectionFailed(
                "DLT requires at least 4 matching point pairs".to_string(),
            ));
        }

        let (t_norm, norm_target) = normalize_points(target_pts)?;
        let (u_norm, norm_image) = normalize_points(image_pts)?;

        let n = target_pts.len();
        let mut a = DMatrix::<f64>::zeros(2 * n, 9);

        for i in 0..n {
            let [x, y] = norm_target[i];
            let [u, v] = norm_image[i];

            a[(2 * i, 0)] = -x;
            a[(2 * i, 1)] = -y;
            a[(2 * i, 2)] = -1.0;
            a[(2 * i, 6)] = u * x;
            a[(2 * i, 7)] = u * y;
            a[(2 * i, 8)] = u;

            a[(2 * i + 1, 3)] = -x;
            a[(2 * i + 1, 4)] = -y;
            a[(2 * i + 1, 5)] = -1.0;
            a[(2 * i + 1, 6)] = v * x;
            a[(2 * i + 1, 7)] = v * y;
            a[(2 * i + 1, 8)] = v;
        }

        let ata = a.transpose() * &a;
        let eigen = ata.symmetric_eigen();
        let (min_idx, _) = eigen
            .eigenvalues
            .iter()
            .enumerate()
            .min_by(|(_, x), (_, y)| x.total_cmp(y))
            .ok_or_else(|| {
                ScorerError::TargetDetectionFailed("DLT eigendecomposition failed".to_string())
            })?;
        let col = eigen.eigenvectors.column(min_idx);

        let h_norm = Matrix3::new(
            col[0], col[1], col[2], col[3], col[4], col[5], col[6], col[7], col[8],
        );

        let u_norm_inv = u_norm.try_inverse().ok_or_else(|| {
            ScorerError::TargetDetectionFailed("normalization inverse failed".to_string())
        })?;

        let mut h = u_norm_inv * h_norm * t_norm;
        if h[(2, 2)].abs() > 1e-12 {
            h /= h[(2, 2)];
        }

        Self::from_matrix(h)
    }

    /// Projects canonical target-plane `[x, y]` to image pixel `[u, v]`.
    pub fn target_to_image(&self, xy: [f64; 2]) -> Option<[f64; 2]> {
        project(&self.target_to_image, xy)
    }

    /// Projects image pixel `[u, v]` back onto canonical target-plane `[x, y]`.
    pub fn image_to_target(&self, uv: [f64; 2]) -> Option<[f64; 2]> {
        project(&self.image_to_target, uv)
    }

    /// Scales image pixel coordinates by `(scale_x, scale_y)` (e.g., from downsampled work space back to original pixels).
    pub fn scaled(&self, scale_x: f64, scale_y: f64) -> Result<Self, ScorerError> {
        if !scale_x.is_finite() || !scale_y.is_finite() || scale_x <= 0.0 || scale_y <= 0.0 {
            return Err(ScorerError::TargetDetectionFailed(
                "invalid homography scale factors".to_string(),
            ));
        }
        let s = Matrix3::new(scale_x, 0.0, 0.0, 0.0, scale_y, 0.0, 0.0, 0.0, 1.0);
        let fwd = s * arrays_to_matrix(&self.target_to_image);
        Self::from_matrix(fwd)
    }
}

/// Rectifies `source` into a canonical square image of `canvas_size x canvas_size` pixels
/// where target center `(0, 0)` maps to `(canvas_size/2, canvas_size/2)` and outer ring 1 (`r = 1.0`)
/// maps to `ring1_radius_px`.
pub fn rectify_image(
    source: &RgbImage,
    homography: &Homography,
    canvas_size: u32,
    ring1_radius_px: f64,
) -> RgbImage {
    let mut out = RgbImage::from_pixel(canvas_size, canvas_size, Rgb([32, 32, 32]));
    if canvas_size == 0 || !ring1_radius_px.is_finite() || ring1_radius_px <= 0.0 {
        return out;
    }

    let half = f64::from(canvas_size) / 2.0;
    let w = source.width();
    let h = source.height();
    if w < 2 || h < 2 {
        return out;
    }

    for py in 0..canvas_size {
        let ty = (f64::from(py) - half) / ring1_radius_px;
        for px in 0..canvas_size {
            let tx = (f64::from(px) - half) / ring1_radius_px;
            if let Some([u, v]) = homography.target_to_image([tx, ty]) {
                if let Some(rgb) = sample_bilinear(source, u, v) {
                    out.put_pixel(px, py, rgb);
                }
            }
        }
    }

    out
}

fn sample_bilinear(img: &RgbImage, u: f64, v: f64) -> Option<Rgb<u8>> {
    let w = img.width();
    let h = img.height();
    if u < 0.0 || v < 0.0 || u > f64::from(w - 1) || v > f64::from(h - 1) {
        return None;
    }

    let x0 = u.floor() as u32;
    let y0 = v.floor() as u32;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);

    let fx = u - f64::from(x0);
    let fy = v - f64::from(y0);

    let p00 = img.get_pixel(x0, y0).0;
    let p10 = img.get_pixel(x1, y0).0;
    let p01 = img.get_pixel(x0, y1).0;
    let p11 = img.get_pixel(x1, y1).0;

    let mut out = [0u8; 3];
    for c in 0..3 {
        let top = f64::from(p00[c]) * (1.0 - fx) + f64::from(p10[c]) * fx;
        let bot = f64::from(p01[c]) * (1.0 - fx) + f64::from(p11[c]) * fx;
        let val = (top * (1.0 - fy) + bot * fy).round().clamp(0.0, 255.0);
        out[c] = val as u8;
    }
    Some(Rgb(out))
}

fn project(m: &[[f64; 3]; 3], xy: [f64; 2]) -> Option<[f64; 2]> {
    let [x, y] = xy;
    let w = m[2][0] * x + m[2][1] * y + m[2][2];
    if !w.is_finite() || w.abs() < 1e-9 {
        return None;
    }
    let u = (m[0][0] * x + m[0][1] * y + m[0][2]) / w;
    let v = (m[1][0] * x + m[1][1] * y + m[1][2]) / w;
    if u.is_finite() && v.is_finite() {
        Some([u, v])
    } else {
        None
    }
}

fn normalize_points(pts: &[[f64; 2]]) -> Result<(Matrix3<f64>, Vec<[f64; 2]>), ScorerError> {
    let n = pts.len() as f64;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for &[x, y] in pts {
        cx += x;
        cy += y;
    }
    cx /= n;
    cy /= n;

    let mut mean_dist = 0.0;
    for &[x, y] in pts {
        mean_dist += (x - cx).hypot(y - cy);
    }
    mean_dist /= n;
    if !mean_dist.is_finite() || mean_dist < 1e-9 {
        return Err(ScorerError::TargetDetectionFailed(
            "degenerate point configuration in DLT".to_string(),
        ));
    }

    let scale = std::f64::consts::SQRT_2 / mean_dist;
    let t = Matrix3::new(
        scale,
        0.0,
        -scale * cx,
        0.0,
        scale,
        -scale * cy,
        0.0,
        0.0,
        1.0,
    );
    let norm = pts
        .iter()
        .map(|&[x, y]| {
            let p = t * Vector3::new(x, y, 1.0);
            [p.x, p.y]
        })
        .collect();
    Ok((t, norm))
}

fn matrix_to_arrays(m: &Matrix3<f64>) -> [[f64; 3]; 3] {
    [
        [m[(0, 0)], m[(0, 1)], m[(0, 2)]],
        [m[(1, 0)], m[(1, 1)], m[(1, 2)]],
        [m[(2, 0)], m[(2, 1)], m[(2, 2)]],
    ]
}

fn arrays_to_matrix(a: &[[f64; 3]; 3]) -> Matrix3<f64> {
    Matrix3::new(
        a[0][0], a[0][1], a[0][2], a[1][0], a[1][1], a[1][2], a[2][0], a[2][1], a[2][2],
    )
}
