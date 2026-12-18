#!/usr/bin/env python3
"""Offline synthetic 1024x1024 rectified WA target dataset generator with 7-col entry labels."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

CANONICAL_SIZE = 1024
CANONICAL_RING1_RADIUS_PX = 460.0


def _ring_rgb(r: np.ndarray) -> np.ndarray:
    img = np.empty((*r.shape, 3), dtype=np.uint8)
    img[:, :] = [215, 218, 222]
    img[r <= 1.00] = [235, 235, 238]
    img[r <= 0.80] = [28, 28, 32]
    img[r <= 0.60] = [30, 145, 215]
    img[r <= 0.40] = [205, 35, 35]
    img[r <= 0.20] = [240, 210, 25]
    for rk in (0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00):
        img[np.abs(r - rk) < 0.0035] = [45, 45, 48]
    return img


def _write_png_rgb(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def _dist_seg(x: np.ndarray, y: np.ndarray, ax: float, ay: float, bx: float, by: float) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    t = np.clip(((x - ax) * dx + (y - ay) * dy) / max(len2, 1e-9), 0.0, 1.0)
    d = np.hypot(x - (ax + t * dx), y - (ay + t * dy))
    return d, t


def generate_sample(rng: np.random.Generator) -> tuple[np.ndarray, list[list[float]]]:
    coords = (np.arange(CANONICAL_SIZE, dtype=np.float64) - CANONICAL_SIZE / 2.0) / CANONICAL_RING1_RADIUS_PX
    x, y = np.meshgrid(coords, coords)
    r = np.hypot(x, y)
    img = _ring_rgb(r).astype(np.float32)

    # Simulate outdoor sun wear/punctures on center gold
    n_punct = int(rng.integers(25, 65))
    for _ in range(n_punct):
        px = int(rng.integers(420, 604))
        py = int(rng.integers(420, 604))
        img[max(0, py - 2) : py + 2, max(0, px - 2) : px + 2] = [38, 34, 24]

    n_arrows = int(rng.integers(2, 7))
    labels: list[list[float]] = []
    sun_dx, sun_dy = 0.22, 0.30

    entries = []
    for _ in range(n_arrows):
        rad = float(rng.uniform(0.02, 0.86))
        theta = float(rng.uniform(0.0, 2.0 * math.pi))
        ex, ey = rad * math.cos(theta), rad * math.sin(theta)
        shaft_angle = float(rng.uniform(0.0, 2.0 * math.pi))
        shaft_len = float(rng.uniform(0.24, 0.42))
        tx, ty = ex + shaft_len * math.cos(shaft_angle), ey + shaft_len * math.sin(shaft_angle)
        entries.append((ex, ey, tx, ty))

    # Draw translucent cast shadows first
    for ex, ey, _, _ in entries:
        sd, _ = _dist_seg(x, y, ex, ey, ex + sun_dx, ey + sun_dy)
        mask = sd <= 0.009
        img[mask] *= 0.58

    # Draw opaque shafts, vanes, nocks, and record 7-column contract labels
    for ex, ey, tx, ty in entries:
        d, t = _dist_seg(x, y, ex, ey, tx, ty)
        img[d <= 0.0095] = [22, 22, 25]
        vane_mask = (t >= 0.74) & (t <= 0.93) & (d > 0.0095) & (d <= 0.028)
        img[vane_mask] = [242, 242, 245]
        nock_mask = np.hypot(x - tx, y - ty) <= 0.019
        img[nock_mask] = [250, 95, 20]
        labels.append([round(ex, 6), round(ey, 6), round(tx, 6), round(ty, 6), 0.006, 1.0, 0.0])

    noise = rng.normal(0.0, 3.0, size=img.shape).astype(np.float32)
    out = np.clip(img + noise, 0.0, 255.0).astype(np.uint8)
    return out, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic rectified WA target samples and ONNX contract labels.")
    parser.add_argument("--count", type=int, default=10, help="Number of synthetic samples to generate")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    records: list[dict[str, Any]] = []
    for idx in range(args.count):
        rgb, labels = generate_sample(rng)
        img_name = f"sample_{idx:04d}.png"
        _write_png_rgb(out_dir / img_name, rgb)
        records.append({"image": img_name, "detections": labels})

    (out_dir / "labels.json").write_text(json.dumps({"contract": "OnnxModelContract/1.0.0", "samples": records}, indent=2))
    print(f"Generated {len(records)} synthetic samples in {os.fspath(out_dir)}")


if __name__ == "__main__":
    main()
