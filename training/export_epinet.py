#!/usr/bin/env python3
"""Edge model exporter for EpiNet encoders (pure NumPy, zero tinygrad/PyTorch required).

Supports:
  1. RepVGG-Tiny exact linear branch folding (3x3 + 1x1 + Identity -> single Conv3x3)
     followed by per-output-channel symmetric int8 quantization (~1.50 MB on disk).
  2. Generic EpiNet architectures (e.g., ConvNeXtV2-Micro, ResNet-Tiny+CoordAtt,
     StarNet-S050) per-output-channel symmetric int8 quantization (~1.87 MB for
     ConvNeXtV2-Micro), compatible directly with pure-Rust `epigraphy-rs` inference.
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Dict, Optional

import numpy as np


_DTYPE_MAP = {
    "F32": np.float32,
    "F16": np.float16,
    "I8": np.int8,
    "U8": np.uint8,
    "I32": np.int32,
}
_REV_DTYPE = {np.dtype(v): k for k, v in _DTYPE_MAP.items()}


def load_safetensors(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a `.safetensors` checkpoint into a `{name: ndarray}` dict using pure NumPy."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data = f.read()
    out: Dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dt = _DTYPE_MAP[meta["dtype"]]
        s, e = meta["data_offsets"]
        out[k] = np.frombuffer(data[s:e], dtype=dt).reshape(meta["shape"]).copy()
    return out


def save_safetensors(sd: Dict[str, np.ndarray], path: str | Path) -> None:
    """Save a `{name: ndarray}` dict to `.safetensors` format using pure NumPy."""
    header = {}
    chunks = []
    offset = 0
    for k in sorted(sd.keys()):
        arr = np.ascontiguousarray(sd[k])
        b = arr.tobytes()
        header[k] = {
            "dtype": _REV_DTYPE[arr.dtype],
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(b)],
        }
        chunks.append(b)
        offset += len(b)
    hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def load_safetensors_metadata(path: str | Path) -> Dict[str, str]:
    """Read optional `__metadata__` string dict from a `.safetensors` header."""
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    meta = header.get("__metadata__")
    return dict(meta) if isinstance(meta, dict) else {}


def is_repvgg_state_dict(sd: Dict[str, np.ndarray]) -> bool:
    """Return True if the state dict contains unfused RepVGG multi-branch weights."""
    return any(k.endswith(".rbr_3x3.weight") for k in sd)


def fold_repvgg_state_dict(
    sd: Dict[str, np.ndarray],
    has_id_map: Optional[Dict[str, bool]] = None,
) -> Dict[str, np.ndarray]:
    """Fold every RepVGGGNBlock's (rbr_3x3 + rbr_1x1 + optional identity) into a single Conv3x3.

    Identity branch resolution order per block prefix `pfx`:
      1. Explicit `has_id_map[pfx]` if provided (validates `c_out == c_in` when True).
      2. Explicit 1-element tensor `sd[f"{pfx}.has_id"]` if present in the state dict.
      3. Exact v2 RepVGGTinyBackbone rule: `c_out == c_in` and block is not `blocks.0`
         (the only stride-2 block with equal input/output channels in RepVGGTinyBackbone).
    """
    out: Dict[str, np.ndarray] = {}
    handled = set()

    prefixes = [k[: -len(".rbr_3x3.weight")] for k in sd.keys() if k.endswith(".rbr_3x3.weight")]
    for pfx in sorted(prefixes):
        k_w3 = f"{pfx}.rbr_3x3.weight"
        k_b3 = f"{pfx}.rbr_3x3.bias"
        k_w1 = f"{pfx}.rbr_1x1.weight"
        w3 = sd[k_w3].astype(np.float64)  # (C_out, C_in, 3, 3)
        b3 = sd[k_b3].astype(np.float64)  # (C_out,)
        w1 = sd[k_w1].astype(np.float64)  # (C_out, C_in, 1, 1)
        if w3.ndim != 4 or w3.shape[2:] != (3, 3):
            raise ValueError(f"Expected 3x3 conv weight for {k_w3}, got shape {w3.shape}")
        c_out, c_in = w3.shape[0], w3.shape[1]
        if w1.shape != (c_out, c_in, 1, 1):
            raise ValueError(f"Expected 1x1 conv weight shape {(c_out, c_in, 1, 1)} for {k_w1}, got {w1.shape}")
        if b3.shape != (c_out,):
            raise ValueError(f"Expected bias shape {(c_out,)} for {k_b3}, got {b3.shape}")
        handled.update([k_w3, k_b3, k_w1])

        w_fused = w3.copy()
        w_fused[:, :, 1:2, 1:2] += w1

        meta_key = f"{pfx}.has_id"
        if has_id_map is not None and pfx in has_id_map:
            add_id = bool(has_id_map[pfx])
            if add_id and c_out != c_in:
                raise ValueError(f"has_id=True for {pfx} requires c_out==c_in, got {c_out} vs {c_in}")
        elif meta_key in sd:
            add_id = bool(np.asarray(sd[meta_key]).reshape(-1)[0])
            handled.add(meta_key)
            if add_id and c_out != c_in:
                raise ValueError(f"{meta_key}=True requires c_out==c_in, got {c_out} vs {c_in}")
        else:
            is_block0 = pfx == "blocks.0" or pfx.endswith(".blocks.0")
            add_id = (c_out == c_in) and not is_block0

        if add_id:
            for c in range(c_out):
                w_fused[c, c, 1, 1] += 1.0

        out[f"{pfx}.conv3x3.weight"] = w_fused.astype(np.float32)
        out[f"{pfx}.conv3x3.bias"] = b3.astype(np.float32)

    for k, v in sd.items():
        if k not in handled:
            out[k] = v.astype(np.float32) if v.dtype == np.float64 else v
    return out


def quantize_model_int8_per_channel(sd: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Per-output-channel symmetric int8 quantization for 2D/4D weights (>=256 elems); fp16 for biases/norms."""
    q_sd: Dict[str, np.ndarray] = {}
    for k, v in sd.items():
        if v.ndim in (2, 4) and v.size >= 256:
            v32 = v.astype(np.float32)
            axes = tuple(range(1, v32.ndim))
            scale = np.max(np.abs(v32), axis=axes, keepdims=True) / 127.0 + 1e-8
            q_sd[k] = np.clip(np.round(v32 / scale), -127, 127).astype(np.int8)
            q_sd[f"{k}.scale"] = scale.reshape(-1).astype(np.float16)
        else:
            q_sd[k] = v.astype(np.float16)
    return q_sd


def dequantize_model_int8(q_sd: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Reconstruct float32 weights from a per-output-channel quantized state dict."""
    out: Dict[str, np.ndarray] = {}
    for k, v in q_sd.items():
        if k.endswith(".scale"):
            continue
        scale_key = f"{k}.scale"
        if v.dtype == np.int8 and scale_key in q_sd:
            scale = q_sd[scale_key].astype(np.float32).reshape((-1,) + (1,) * (v.ndim - 1))
            out[k] = v.astype(np.float32) * scale
        else:
            out[k] = v.astype(np.float32)
    return out


def export_checkpoint(
    input_path: str | Path,
    output_prefix: str | Path,
    arch: str = "auto",
    formats: tuple[str, ...] = ("int8", "fp16", "fp32"),
    has_id_map: Optional[Dict[str, bool]] = None,
) -> Dict[str, Path]:
    """Fold (if RepVGG) and export checkpoint in the requested precision formats."""
    sd = load_safetensors(input_path)
    if has_id_map is None:
        meta = load_safetensors_metadata(input_path)
        raw_map = meta.get("repvgg_has_id")
        if raw_map:
            has_id_map = {str(k): bool(v) for k, v in json.loads(raw_map).items()}
    do_fold = (arch == "repvgg") or (arch == "auto" and is_repvgg_state_dict(sd))
    prepared = fold_repvgg_state_dict(sd, has_id_map=has_id_map) if do_fold else {
        k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in sd.items()
    }
    tag = "_folded" if do_fold else ""

    written: Dict[str, Path] = {}
    if "fp32" in formats:
        p_fp32 = Path(f"{output_prefix}{tag}_fp32.safetensors")
        save_safetensors({k: v.astype(np.float32) for k, v in prepared.items()}, p_fp32)
        written["fp32"] = p_fp32
    if "fp16" in formats:
        p_fp16 = Path(f"{output_prefix}{tag}_fp16.safetensors")
        save_safetensors({k: v.astype(np.float16) for k, v in prepared.items()}, p_fp16)
        written["fp16"] = p_fp16
    if "int8" in formats:
        p_int8 = Path(f"{output_prefix}{tag}_int8.safetensors")
        save_safetensors(quantize_model_int8_per_channel(prepared), p_int8)
        written["int8"] = p_int8

    orig_params = sum(v.size for v in sd.values())
    prep_params = sum(v.size for v in prepared.values())
    mode_str = "RepVGG folded" if do_fold else "Generic EpiNet"
    print(f"{mode_str}: {orig_params:,} -> {prep_params:,} params")
    for fmt, path in written.items():
        print(f"  {fmt}: {path} ({path.stat().st_size / 1e6:.2f} MB)")
    return written


def main() -> None:
    p = argparse.ArgumentParser(
        description="Export EpiNet safetensors checkpoints (RepVGG branch folding + per-channel int8 quantization)."
    )
    p.add_argument("input_safetensors", help="Path to trained encoder .safetensors checkpoint")
    p.add_argument("output_prefix", help="Output path prefix (e.g. ./models/repvgg_tiny_all9)")
    p.add_argument(
        "--arch",
        default="auto",
        choices=["auto", "repvgg", "generic"],
        help="Architecture mode: 'auto' detects RepVGG branches; 'generic' quantizes ConvNeXtV2/other encoders directly.",
    )
    p.add_argument(
        "--formats",
        default="int8,fp16,fp32",
        help="Comma-separated export formats from {int8,fp16,fp32} (default: int8,fp16,fp32).",
    )
    args = p.parse_args()
    fmts = tuple(f.strip().lower() for f in args.formats.split(",") if f.strip())
    export_checkpoint(args.input_safetensors, args.output_prefix, arch=args.arch, formats=fmts)


if __name__ == "__main__":
    main()
