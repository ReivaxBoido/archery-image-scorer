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

    // --multi-angle -> exit 3 (scheduled for Spec 004)
    bin()
        .args([
            "score",
            "--multi-angle",
            blank_path.to_str().unwrap(),
            blank_path.to_str().unwrap(),
        ])
        .assert()
        .code(3)
        .stderr(predicate::str::contains("Spec 004"));

    // Blank image -> TargetDetectionFailed (exit 3)
    bin()
        .args(["score", blank_path.to_str().unwrap()])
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
