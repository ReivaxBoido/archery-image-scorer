#!/usr/bin/env python3
"""Offline ONNX export template enforcing OnnxModelContract v1.0.0 and SHA-256 sidecar pinning."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path


def write_sha256_sidecar(model_path: Path) -> Path:
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    sidecar = Path(f"{model_path}.sha256")
    sidecar.write_text(f"{digest}  {model_path.name}\n", encoding="utf-8")
    return sidecar


def export_contract_onnx(out_path: Path, input_size: int = 512, num_queries: int = 16) -> None:
    try:
        import onnx
        import torch
        import torch.nn as nn
    except ImportError as exc:
        raise SystemExit(
            "PyTorch (`torch`) and `onnx` packages are required for export; "
            "install optional dependencies (`pip install -e .[export]`)."
        ) from exc

    class ArrowContractStubNet(nn.Module):
        """Reference backbone interface producing [1, N, 7] OnnxModelContract detections."""

        def __init__(self, queries: int) -> None:
            super().__init__()
            self.queries = queries
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.head = nn.Linear(3, queries * 7)

        def forward(self, image: torch.Tensor) -> torch.Tensor:
            feat = self.pool(image).flatten(1)
            out = self.head(feat).view(-1, self.queries, 7)
            entry_tail = torch.tanh(out[:, :, 0:4])
            unc = torch.sigmoid(out[:, :, 4:5]) * 0.05 + 0.005
            probs = torch.sigmoid(out[:, :, 5:7])
            return torch.cat([entry_tail, unc, probs], dim=-1)

    model = ArrowContractStubNet(num_queries).eval()
    dummy = torch.zeros(1, 3, input_size, input_size, dtype=torch.float32)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["detections"],
    )
    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)
    sidecar = write_sha256_sidecar(out_path)
    print(f"Exported ONNX contract model to {out_path} with sidecar {sidecar}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export OnnxModelContract v1.0.0 weights and .sha256 sidecar.")
    parser.add_argument("--out", type=Path, required=True, help="Destination .onnx path")
    parser.add_argument("--input-size", type=int, default=512, help="Square RGB input resolution")
    parser.add_argument("--num-queries", type=int, default=16, help="Fixed detection query count N")
    args = parser.parse_args()
    export_contract_onnx(args.out, args.input_size, args.num_queries)


if __name__ == "__main__":
    main()
