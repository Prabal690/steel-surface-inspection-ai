"""Export a trained checkpoint to ONNX for edge/plant deployment.

    python export_onnx.py --checkpoint outputs/exp2_resnet34_unetpp/best.pth
    python export_onnx.py --checkpoint checkpoints/best.pth --out checkpoints/model.onnx --verify

The exported graph is the bare model (input: float32 NCHW tile in [0,1],
output: logits). CLAHE, tiling/overlap stitching and post-processing stay in
Python (see src/inference.py) - on the edge device, run the same steps around
the ONNX session, e.g. with onnxruntime + TensorRT/cuda provider.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.utils import build_model_from_checkpoint, load_checkpoint


class InferenceWrapper(nn.Module):
    """Strip deep-supervision aux heads: ONNX export wants a single output."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        out = self.model(x)
        return out[0] if isinstance(out, tuple) else out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="checkpoints/model.onnx")
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--verify", action="store_true",
                        help="run onnxruntime (if installed) and compare vs PyTorch")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    ckpt = load_checkpoint(checkpoint)
    model, cfg = build_model_from_checkpoint(ckpt, device="cpu")
    model.eval()
    wrapper = InferenceWrapper(model).eval()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, 3, args.tile_size, args.tile_size)
    export_kwargs = dict(
        input_names=["image"], output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset)
    try:
        torch.onnx.export(wrapper, dummy, str(out_path), dynamo=False, **export_kwargs)
    except TypeError:  # older torch without the dynamo flag
        torch.onnx.export(wrapper, dummy, str(out_path), **export_kwargs)
    print(f"Exported -> {out_path} "
          f"(encoder={cfg.get('model', {}).get('encoder')}, "
          f"aspp={cfg.get('model', {}).get('use_aspp', False)})")

    if args.verify:
        try:
            import onnxruntime as ort
        except ImportError:
            print("onnxruntime not installed - install it to verify: pip install onnxruntime")
            return
        session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        sample = rng.random((1, 3, args.tile_size, args.tile_size), dtype=np.float32)
        with torch.no_grad():
            torch_out = wrapper(torch.from_numpy(sample)).numpy()
        ort_out = session.run(None, {"image": sample})[0]
        max_diff = float(np.abs(torch_out - ort_out).max())
        print(f"verify: shapes torch={torch_out.shape} onnx={ort_out.shape} "
              f"max|diff|={max_diff:.6f}")
        assert ort_out.shape == torch_out.shape
        print("ONNX VERIFY PASSED" if max_diff < 1e-3 else "WARNING: outputs differ")


if __name__ == "__main__":
    main()
