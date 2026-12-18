#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used, clippy::panic))]

use assert_cmd::Command;
use image::{Rgb, RgbImage};
use predicates::prelude::*;
use std::fs;
use tempfile::TempDir;

fn bin() -> Command {
    Command::cargo_bin("archery-image-scorer").unwrap()
}

#[test]
fn validate_manifest_succeeds_on_valid_and_fails_on_invalid() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("img1.jpg"), b"jpg").unwrap();
    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{
  "schema_version": "1.0.0",
  "created_date": "2026-12-18",
  "target_face": "wa_10_ring_full",
  "target_diameter_cm": 122,
  "images": [
    {
      "filename": "img1.jpg",
      "end_label": "end_1",
      "chronological_order": 1,
      "split": "dev_validation",
      "arrow_count": 2,
      "scores": ["X", "9"],
      "total": 19,
      "x_count": 1,
      "ten_count": 1
    }
  ]
}"#,
    )
    .unwrap();

    bin()
        .args([
            "validate-manifest",
            manifest_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"images\": 1"))
        .stderr(predicate::str::is_empty());

    let missing_path = dir.path().join("does_not_exist.json");
    bin()
        .args(["validate-manifest", missing_path.to_str().unwrap()])
        .assert()
        .code(2)
        .stderr(predicate::str::is_empty().not());
}

#[test]
fn score_validates_args_supports_single_and_batch_and_guards_multi_angle() {
    let dir = TempDir::new().unwrap();
    let blank_path = dir.path().join("blank.png");
    RgbImage::from_pixel(320, 240, Rgb([128, 128, 128]))
        .save(&blank_path)
        .unwrap();

    // Invalid shaft diameters -> exit 2
    for bad in ["0.0", "9.4", "-1.0"] {
        bin()
            .args([
                "score",
                blank_path.to_str().unwrap(),
                "--shaft-diameter-mm",
                bad,
            ])
            .assert()
            .code(2)
            .stderr(predicate::str::contains("shaft"));
    }

    // Missing image file -> exit 2
    bin()
        .args(["score", dir.path().join("missing.jpg").to_str().unwrap()])
        .assert()
        .code(2);

    // --multi-angle with single image -> exit 2
    bin()
        .args(["score", "--multi-angle", blank_path.to_str().unwrap()])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("at least 2"));

    // Blank image -> TargetDetectionFailed (exit 3)
    bin()
        .args(["score", blank_path.to_str().unwrap()])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("target detection failed"));

    // --multi-angle with blank images -> TargetDetectionFailed (exit 3)
    bin()
        .args([
            "score",
            "--multi-angle",
            blank_path.to_str().unwrap(),
            blank_path.to_str().unwrap(),
        ])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("target detection failed"));

    // Valid synthetic target with one angled arrow -> exit 0 + JSON + debug PNG
    let target_path = dir.path().join("scored_target.png");
    let debug_path = dir.path().join("scored_debug.png");
    save_synth_target_with_one_arrow(&target_path);

    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            "--debug-image",
            debug_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"schema_version\": \"1.0.0\""))
        .stdout(predicate::str::contains("\"score\": \"9\""))
        .stderr(predicate::str::is_empty());

    assert!(debug_path.is_file());

    // Batch mode with --debug-image -> exit 2
    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            target_path.to_str().unwrap(),
            "--debug-image",
            debug_path.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("--debug-image"));

    // Batch mode with --debug-dir -> exit 0 + Batch Summary (text) + PredictionSet (json)
    let batch_dir = dir.path().join("batch_overlays");
    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            target_path.to_str().unwrap(),
            "--debug-dir",
            batch_dir.to_str().unwrap(),
            "--format",
            "text",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("Batch Summary"))
        .stderr(predicate::str::is_empty());

    assert!(batch_dir.join("01_scored_target_scored.png").is_file());
    assert!(batch_dir.join("02_scored_target_scored.png").is_file());

    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            target_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"results\""))
        .stderr(predicate::str::is_empty());

    // Multi-angle mode on two synthetic 3D parallax views -> exit 0 + JSON + overlays
    let left_path = dir.path().join("view_left.png");
    let right_path = dir.path().join("view_right.png");
    save_synth_3d_parallax_view(&left_path, [-0.75, -0.25, 2.8]);
    save_synth_3d_parallax_view(&right_path, [0.75, -0.25, 2.8]);
    let ma_debug_img = dir.path().join("ma_fused.png");
    let ma_debug_dir = dir.path().join("ma_overlays");

    bin()
        .args([
            "score",
            "--multi-angle",
            left_path.to_str().unwrap(),
            right_path.to_str().unwrap(),
            "--debug-image",
            ma_debug_img.to_str().unwrap(),
            "--debug-dir",
            ma_debug_dir.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"mode\": \"multi_angle\""))
        .stdout(predicate::str::contains("\"score\": \"9\""))
        .stderr(predicate::str::is_empty());

    assert!(ma_debug_img.is_file());
    assert!(ma_debug_dir.join("multi_angle_fused.png").is_file());
    assert!(ma_debug_dir.join("01_view_left_scored.png").is_file());
    assert!(ma_debug_dir.join("02_view_right_scored.png").is_file());
}

fn save_synth_3d_parallax_view(path: &std::path::Path, cam_pos: [f64; 3]) {
    let w = 720u32;
    let h = 960u32;
    let focal = 840.0;
    let cx = 360.0;
    let cy = 480.0;

    let norm = |v: [f64; 3]| -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    };
    let cross = |a: [f64; 3], b: [f64; 3]| -> [f64; 3] {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| -> f64 { a[0] * b[0] + a[1] * b[1] + a[2] * b[2] };

    let forward = norm([-cam_pos[0], -cam_pos[1], -cam_pos[2]]);
    let right = norm(cross(forward, [0.0, 1.0, 0.0]));
    let down = cross(right, forward);

    let project = |p: [f64; 3]| -> [f64; 2] {
        let rel = [p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2]];
        let xc = dot(rel, right);
        let yc = dot(rel, down);
        let zc = dot(rel, forward);
        [cx + focal * (xc / zc), cy + focal * (yc / zc)]
    };

    let e_uv = project([0.16, 0.02, 0.0]);
    let t_uv = project([0.22, -0.18, 0.38]);
    let dx = t_uv[0] - e_uv[0];
    let dy = t_uv[1] - e_uv[1];
    let len2 = dx * dx + dy * dy;

    let mut img = RgbImage::from_pixel(w, h, Rgb([110, 125, 110]));
    for v in 0..h {
        for u in 0..w {
            let uf = u as f64;
            let vf = v as f64;
            let rx = (uf - cx) / focal;
            let ry = (vf - cy) / focal;
            let ray = [
                right[0] * rx + down[0] * ry + forward[0],
                right[1] * rx + down[1] * ry + forward[1],
                right[2] * rx + down[2] * ry + forward[2],
            ];
            let s = -cam_pos[2] / ray[2];
            let x = cam_pos[0] + s * ray[0];
            let y = cam_pos[1] + s * ray[1];

            let mut rgb = if x.abs() <= 1.15 && y.abs() <= 1.15 {
                let r = x.hypot(y);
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
            } else {
                [110, 125, 110]
            };

            let t = (((uf - e_uv[0]) * dx + (vf - e_uv[1]) * dy) / len2).clamp(0.0, 1.0);
            let d = (uf - (e_uv[0] + t * dx)).hypot(vf - (e_uv[1] + t * dy));
            if d <= 2.8 {
                rgb = [22, 22, 25];
            } else if (0.72..=0.93).contains(&t) && d <= 8.2 {
                rgb = [242, 242, 245];
            }
            if (uf - t_uv[0]).hypot(vf - t_uv[1]) <= 6.2 {
                rgb = [250, 95, 20];
            }
            img.put_pixel(u, v, Rgb(rgb));
        }
    }
    img.save(path).unwrap();
}

#[test]
fn eval_dataset_runs_end_to_end_on_manifest() {
    let dir = TempDir::new().unwrap();
    let img_path = dir.path().join("img1.png");
    save_synth_target_with_one_arrow(&img_path);

    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{
  "schema_version": "1.0.0",
  "created_date": "2026-12-18",
  "target_face": "wa_10_ring_full",
  "target_diameter_cm": 122,
  "images": [
    {
      "filename": "img1.png",
      "end_label": "end_1",
      "chronological_order": 1,
      "split": "dev_validation",
      "arrow_count": 1,
      "scores": ["9"],
      "total": 9,
      "x_count": 0,
      "ten_count": 0
    }
  ]
}"#,
    )
    .unwrap();

    let debug_dir = dir.path().join("overlays");
    bin()
        .args([
            "eval-dataset",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--split",
            "dev-validation",
            "--debug-dir",
            debug_dir.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"passed\": true"))
        .stderr(predicate::str::is_empty());

    assert!(debug_dir.join("img1_scored.png").is_file());
}

fn save_synth_target_with_one_arrow(path: &std::path::Path) {
    let mut img = RgbImage::from_pixel(600, 600, Rgb([215, 218, 222]));
    for v in 0..600 {
        for u in 0..600 {
            let x = (u as f64 - 300.0) / 240.0;
            let y = (v as f64 - 300.0) / 240.0;
            let r = x.hypot(y);
            let mut rgb = if r <= 0.20 {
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
                [120, 125, 120]
            };

            // One angled arrow entering at (0.15, 0.00) -> ring 9, tail at (0.50, -0.25)
            let dx = 0.35;
            let dy = -0.25;
            let t = (((x - 0.15) * dx + y * dy) / (dx * dx + dy * dy)).clamp(0.0, 1.0);
            let d = (x - (0.15 + t * dx)).hypot(y - t * dy);
            if d < 0.011 {
                rgb = [22, 22, 25];
            } else if (0.76..=0.93).contains(&t) && d < 0.030 {
                rgb = [242, 242, 245];
            }
            if (x - 0.50).hypot(y + 0.25) < 0.022 {
                rgb = [250, 95, 20];
            }
            img.put_pixel(u, v, Rgb(rgb));
        }
    }
    img.save(path).unwrap();
}

#[test]
fn eval_cli_enforces_precision_gate_and_outputs_clean_json() {
    let dir = TempDir::new().unwrap();
    fs::write(dir.path().join("img1.jpg"), b"jpg").unwrap();
    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{
  "schema_version": "1.0.0",
  "created_date": "2026-12-18",
  "target_face": "wa_10_ring_full",
  "target_diameter_cm": 122,
  "images": [
    {
      "filename": "img1.jpg",
      "end_label": "end_1",
      "chronological_order": 1,
      "split": "eval_holdout",
      "arrow_count": 2,
      "scores": ["X", "9"],
      "total": 19,
      "x_count": 1,
      "ten_count": 1
    }
  ]
}"#,
    )
    .unwrap();

    let preds_path = dir.path().join("preds.json");
    fs::write(
        &preds_path,
        r#"{
  "results": [
    {
      "schema_version": "1.0.0",
      "mode": "batch",
      "target_face": "wa_10_ring_full",
      "source_images": ["img1.jpg"],
      "expected_arrows": 2,
      "arrows": [
        {
          "id": 1,
          "score": "X",
          "points": 10,
          "is_x": true,
          "confidence": 0.99,
          "target_plane_xy": [0.01, 0.01],
          "abstain_reason": null,
          "candidate_scores": null
        },
        {
          "id": 2,
          "score": "9",
          "points": 9,
          "is_x": false,
          "confidence": 0.98,
          "target_plane_xy": [0.15, 0.0],
          "abstain_reason": null,
          "candidate_scores": null
        }
      ],
      "summary": {
        "detected_count": 2,
        "confirmed_count": 2,
        "uncertain_count": 0,
        "confirmed_total": 19,
        "min_possible_total": 19,
        "max_possible_total": 19,
        "x_count": 1,
        "ten_count": 1
      },
      "warnings": []
    }
  ]
}"#,
    )
    .unwrap();

    bin()
        .args([
            "eval",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--predictions",
            preds_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"passed\": true"))
        .stderr(predicate::str::is_empty());

    // Wrong prediction fails precision gate with exit code 1
    let bad_preds_path = dir.path().join("bad_preds.json");
    let bad_json = fs::read_to_string(&preds_path)
        .unwrap()
        .replace("\"score\": \"9\"", "\"score\": \"8\"");
    fs::write(&bad_preds_path, bad_json).unwrap();

    bin()
        .args([
            "eval",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--predictions",
            bad_preds_path.to_str().unwrap(),
        ])
        .assert()
        .code(1);
}

#[test]
fn inspect_target_outputs_json_overlays_and_exits_3_on_blank() {
    let dir = TempDir::new().unwrap();

    // Render a small synthetic WA target PNG
    let target_path = dir.path().join("synth_target.png");
    let mut img = RgbImage::from_pixel(480, 480, Rgb([215, 218, 222]));
    for v in 0..480 {
        for u in 0..480 {
            let x = (u as f64 - 240.0) / 180.0;
            let y = (v as f64 - 240.0) / 180.0;
            let r = x.hypot(y);
            let rgb = if r <= 0.20 {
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
                [120, 125, 120]
            };
            img.put_pixel(u, v, Rgb(rgb));
        }
    }
    img.save(&target_path).unwrap();

    let debug_path = dir.path().join("debug.png");
    let rect_path = dir.path().join("rectified.png");

    bin()
        .args([
            "inspect-target",
            target_path.to_str().unwrap(),
            "--debug-image",
            debug_path.to_str().unwrap(),
            "--rectified-image",
            rect_path.to_str().unwrap(),
            "--format",
            "json",
        ])
        .assert()
        .success()
        .stdout(predicate::str::contains("\"inlier_rmse_norm\""))
        .stderr(predicate::str::is_empty());

    assert!(debug_path.is_file());
    assert!(rect_path.is_file());

    // Blank image -> TargetDetectionFailed (exit 3)
    let blank_path = dir.path().join("blank.png");
    RgbImage::from_pixel(320, 240, Rgb([128, 128, 128]))
        .save(&blank_path)
        .unwrap();
    bin()
        .args(["inspect-target", blank_path.to_str().unwrap()])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("target detection failed"));

    // Missing file -> exit 2
    bin()
        .args([
            "inspect-target",
            dir.path().join("nope.png").to_str().unwrap(),
        ])
        .assert()
        .code(2);
}

#[test]
fn score_and_eval_dataset_validate_onnx_detector_flags() {
    let dir = TempDir::new().unwrap();
    let target_path = dir.path().join("target.png");
    save_synth_target_with_one_arrow(&target_path);

    let dummy_onnx = dir.path().join("dummy.onnx");
    fs::write(&dummy_onnx, b"dummy onnx payload").unwrap();

    let manifest_path = dir.path().join("manifest.json");
    fs::write(
        &manifest_path,
        r#"{
  "schema_version": "1.0.0",
  "created_date": "2026-12-18",
  "target_face": "wa_10_ring_full",
  "target_diameter_cm": 122,
  "images": [
    {
      "filename": "target.png",
      "end_label": "end_1",
      "chronological_order": 1,
      "split": "dev_validation",
      "arrow_count": 1,
      "scores": ["9"],
      "total": 9,
      "x_count": 0,
      "ten_count": 0
    }
  ]
}"#,
    )
    .unwrap();

    // Missing --onnx-model with --detector onnx -> exit 2
    bin()
        .args(["score", target_path.to_str().unwrap(), "--detector", "onnx"])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("--onnx-model"));

    // Missing checksum and missing sidecar -> exit 2
    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            "--detector",
            "onnx",
            "--onnx-model",
            dummy_onnx.to_str().unwrap(),
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("sha256"));

    // Wrong checksum with --detector hybrid -> exit 2 (ModelChecksumMismatch)
    let wrong_sha = "0".repeat(64);
    bin()
        .args([
            "score",
            target_path.to_str().unwrap(),
            "--detector",
            "hybrid",
            "--onnx-model",
            dummy_onnx.to_str().unwrap(),
            "--onnx-sha256",
            &wrong_sha,
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("checksum mismatch"));

    // eval-dataset --detector onnx without --onnx-model -> exit 2
    bin()
        .args([
            "eval-dataset",
            "--manifest",
            manifest_path.to_str().unwrap(),
            "--detector",
            "onnx",
        ])
        .assert()
        .code(2)
        .stderr(predicate::str::contains("--onnx-model"));
}
