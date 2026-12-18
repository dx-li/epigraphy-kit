#!/usr/bin/env python3
"""Pure JAX / Flax NNX DINOv2 ViT-S/14 zero-shot baseline for EpiBench (zero PyTorch).

Loads official `facebook/dinov2-small` weights from HuggingFace safetensors directly
into a `flax.nnx.Module`, extracts L2-normalized CLS + mean-patch retrieval embeddings
(standard DINOv2 image-retrieval recipe), and evaluates Recall@{1,5,10,20,50} and MRR
on EpiBench splits.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_metrics import compute_rank, format_summary_row, summarize_ranks

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _interpolate_pos_embed(pos_embed: np.ndarray, target_grid: int) -> np.ndarray:
    """Bicubic-interpolate DINOv2 (1, 1 + 37*37, D) position embeddings to target_grid."""
    cls_pos = pos_embed[:, :1, :]
    patch_pos = pos_embed[:, 1:, :]
    n_orig = patch_pos.shape[1]
    orig_grid = int(round(n_orig ** 0.5))
    dim = patch_pos.shape[2]
    if orig_grid == target_grid:
        return pos_embed.astype(np.float32)
    grid = patch_pos.reshape(orig_grid, orig_grid, dim)
    grid_jax = jnp.asarray(grid, dtype=jnp.float32)
    resized = jax.image.resize(grid_jax, (target_grid, target_grid, dim), method="bicubic")
    resized_np = np.asarray(resized).reshape(1, target_grid * target_grid, dim)
    return np.concatenate([cls_pos.astype(np.float32), resized_np], axis=1)


class DinoV2Block(nnx.Module):
    def __init__(self, dim: int, num_heads: int, mlp_dim: int, eps: float, rngs: nnx.Rngs):
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.norm1 = nnx.LayerNorm(dim, epsilon=eps, rngs=rngs)
        self.q_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.k_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.v_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.out_proj = nnx.Linear(dim, dim, rngs=rngs)
        self.ls1 = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

        self.norm2 = nnx.LayerNorm(dim, epsilon=eps, rngs=rngs)
        self.fc1 = nnx.Linear(dim, mlp_dim, rngs=rngs)
        self.fc2 = nnx.Linear(mlp_dim, dim, rngs=rngs)
        self.ls2 = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        b, n, d = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(b, n, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        attn = jax.nn.softmax(jnp.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale, axis=-1)
        out = jnp.matmul(attn, v).transpose(0, 2, 1, 3).reshape(b, n, d)
        x = x + self.ls1[...] * self.out_proj(out)

        h2 = self.norm2(x)
        h2 = self.fc2(jax.nn.gelu(self.fc1(h2), approximate=False))
        x = x + self.ls2[...] * h2
        return x


class DinoV2NNX(nnx.Module):
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 14,
        dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_dim: int = 1536,
        eps: float = 1e-6,
    ):
        rngs = nnx.Rngs(0)
        grid = img_size // patch_size
        self.patch_proj = nnx.Conv(
            in_features=3,
            out_features=dim,
            kernel_size=(patch_size, patch_size),
            strides=(patch_size, patch_size),
            padding="VALID",
            rngs=rngs,
        )
        self.cls_token = nnx.Param(jnp.zeros((1, 1, dim), dtype=jnp.float32))
        self.pos_embed = nnx.Param(jnp.zeros((1, 1 + grid * grid, dim), dtype=jnp.float32))
        self.blocks = nnx.List([DinoV2Block(dim, num_heads, mlp_dim, eps, rngs) for _ in range(depth)])
        self.norm = nnx.LayerNorm(dim, epsilon=eps, rngs=rngs)

    def __call__(self, x: jax.Array) -> jax.Array:
        # x: (B, H, W, 3) normalized float32
        b = x.shape[0]
        p = self.patch_proj(x)
        p = p.reshape(b, -1, p.shape[-1])
        cls = jnp.broadcast_to(self.cls_token[...], (b, 1, p.shape[-1]))
        tokens = jnp.concatenate([cls, p], axis=1) + self.pos_embed[...]
        for blk in self.blocks:
            tokens = blk(tokens)
        tokens = self.norm(tokens)
        cls_tok = tokens[:, 0, :]
        patch_mean = jnp.mean(tokens[:, 1:, :], axis=1)
        feat = jnp.concatenate([cls_tok, patch_mean], axis=-1)
        feat = feat / jnp.maximum(jnp.linalg.norm(feat, axis=-1, keepdims=True), 1e-8)
        return feat


def load_dinov2_small_nnx(img_size: int = 224) -> DinoV2NNX:
    wt_path = hf_hub_download("facebook/dinov2-small", "model.safetensors")
    model = DinoV2NNX(img_size=img_size, patch_size=14, dim=384, depth=12, num_heads=6, mlp_dim=1536, eps=1e-6)
    grid = img_size // 14

    def _lin(layer: nnx.Linear, w: np.ndarray, b: np.ndarray) -> None:
        layer.kernel[...] = jnp.asarray(w.T, dtype=jnp.float32)
        layer.bias[...] = jnp.asarray(b, dtype=jnp.float32)

    def _ln(layer: nnx.LayerNorm, w: np.ndarray, b: np.ndarray) -> None:
        layer.scale[...] = jnp.asarray(w, dtype=jnp.float32)
        layer.bias[...] = jnp.asarray(b, dtype=jnp.float32)

    with safe_open(wt_path, framework="numpy") as f:
        # Patch conv: HF (out, in, kh, kw) -> Flax (kh, kw, in, out)
        pw = f.get_tensor("embeddings.patch_embeddings.projection.weight")
        pb = f.get_tensor("embeddings.patch_embeddings.projection.bias")
        model.patch_proj.kernel[...] = jnp.asarray(pw.transpose(2, 3, 1, 0), dtype=jnp.float32)
        model.patch_proj.bias[...] = jnp.asarray(pb, dtype=jnp.float32)
        model.cls_token[...] = jnp.asarray(f.get_tensor("embeddings.cls_token"), dtype=jnp.float32)
        pos = _interpolate_pos_embed(f.get_tensor("embeddings.position_embeddings"), grid)
        model.pos_embed[...] = jnp.asarray(pos, dtype=jnp.float32)

        for i, blk in enumerate(model.blocks):
            pfx = f"encoder.layer.{i}"
            _ln(blk.norm1, f.get_tensor(f"{pfx}.norm1.weight"), f.get_tensor(f"{pfx}.norm1.bias"))
            _lin(
                blk.q_proj,
                f.get_tensor(f"{pfx}.attention.attention.query.weight"),
                f.get_tensor(f"{pfx}.attention.attention.query.bias"),
            )
            _lin(
                blk.k_proj,
                f.get_tensor(f"{pfx}.attention.attention.key.weight"),
                f.get_tensor(f"{pfx}.attention.attention.key.bias"),
            )
            _lin(
                blk.v_proj,
                f.get_tensor(f"{pfx}.attention.attention.value.weight"),
                f.get_tensor(f"{pfx}.attention.attention.value.bias"),
            )
            _lin(
                blk.out_proj,
                f.get_tensor(f"{pfx}.attention.output.dense.weight"),
                f.get_tensor(f"{pfx}.attention.output.dense.bias"),
            )
            blk.ls1[...] = jnp.asarray(f.get_tensor(f"{pfx}.layer_scale1.lambda1"), dtype=jnp.float32)

            _ln(blk.norm2, f.get_tensor(f"{pfx}.norm2.weight"), f.get_tensor(f"{pfx}.norm2.bias"))
            _lin(blk.fc1, f.get_tensor(f"{pfx}.mlp.fc1.weight"), f.get_tensor(f"{pfx}.mlp.fc1.bias"))
            _lin(blk.fc2, f.get_tensor(f"{pfx}.mlp.fc2.weight"), f.get_tensor(f"{pfx}.mlp.fc2.bias"))
            blk.ls2[...] = jnp.asarray(f.get_tensor(f"{pfx}.layer_scale2.lambda1"), dtype=jnp.float32)

        _ln(model.norm, f.get_tensor("layernorm.weight"), f.get_tensor("layernorm.bias"))

    return model


def preprocess_letterbox_rgb(im: Image.Image, img_size: int) -> np.ndarray:
    im = im.convert("RGB")
    w, h = im.size
    scale = img_size / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = im.resize((nw, nh), Image.Resampling.BICUBIC)
    bg = tuple(int(v) for v in np.percentile(np.array(im).reshape(-1, 3), 90, axis=0))
    canvas = Image.new("RGB", (img_size, img_size), bg)
    canvas.paste(resized, ((img_size - nw) // 2, (img_size - nh) // 2))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr


def embed_images(model: DinoV2NNX, images: List[np.ndarray], batch_size: int = 32) -> np.ndarray:
    @nnx.jit
    def forward(m: DinoV2NNX, x: jax.Array) -> jax.Array:
        return m(x)

    outs = []
    n = len(images)
    for s in range(0, n, batch_size):
        chunk = images[s : s + batch_size]
        real_len = len(chunk)
        if real_len < batch_size:
            pad = [chunk[-1]] * (batch_size - real_len)
            arr = np.stack(chunk + pad, axis=0)
        else:
            arr = np.stack(chunk, axis=0)
        emb = np.asarray(forward(model, jnp.asarray(arr)))[:real_len]
        outs.append(emb)
    return np.concatenate(outs, axis=0)


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark JAX/Flax NNX DINOv2-Small on EpiBench")
    p.add_argument("--manifest", required=True)
    p.add_argument("--gallery-tsv", required=True, help="TSV of gallery entries to embed")
    p.add_argument("--max-gallery", type=int, default=0, help="Optional cap for quick timing test")
    p.add_argument("--img-size", type=int, default=112, help="Input size (112 or 224, multiple of 14)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(args.manifest).read_text())

    print(f"Loading DINOv2-Small in Flax NNX (img_size={args.img_size}, devices={jax.devices()})...")
    model = load_dinov2_small_nnx(img_size=args.img_size)

    # Read gallery TSV
    gal_rows = []
    with open(args.gallery_tsv) as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                gal_rows.append(parts)
    if args.max_gallery > 0:
        gal_rows = gal_rows[: args.max_gallery]
    print(f"Embedding {len(gal_rows)} gallery glyphs...")

    # Group by zip for fast sequential reads
    by_zip: Dict[str, List[Tuple[int, str]]] = {}
    gal_unicodes = [""] * len(gal_rows)
    for i, (_, _, zp, member, cp) in enumerate(gal_rows):
        gal_unicodes[i] = cp
        by_zip.setdefault(zp, []).append((i, member))

    gal_embs = np.zeros((len(gal_rows), 768), dtype=np.float32)
    t0 = time.perf_counter()
    done = 0
    buf_imgs: List[np.ndarray] = []
    buf_idxs: List[int] = []

    @nnx.jit
    def forward(m: DinoV2NNX, x: jax.Array) -> jax.Array:
        return m(x)

    def flush() -> None:
        nonlocal done
        if not buf_imgs:
            return
        real_len = len(buf_imgs)
        if real_len < args.batch_size:
            arr = np.stack(buf_imgs + [buf_imgs[-1]] * (args.batch_size - real_len), axis=0)
        else:
            arr = np.stack(buf_imgs, axis=0)
        emb = np.asarray(forward(model, jnp.asarray(arr)))[:real_len]
        for idx, vec in zip(buf_idxs, emb):
            gal_embs[idx] = vec
        done += real_len
        buf_imgs.clear()
        buf_idxs.clear()

    for zp, items in by_zip.items():
        with zipfile.ZipFile(zp) as zf:
            for i, member in items:
                im = Image.open(io.BytesIO(zf.read(member)))
                buf_imgs.append(preprocess_letterbox_rgb(im, args.img_size))
                buf_idxs.append(i)
                if len(buf_imgs) >= args.batch_size:
                    flush()
                    if done % 2048 == 0:
                        rate = done / max(1e-3, time.perf_counter() - t0)
                        print(f"  {done}/{len(gal_rows)} ({rate:.1f} img/s)")
    flush()
    gal_dt = time.perf_counter() - t0
    print(f"Gallery embedded in {gal_dt:.1f}s ({len(gal_rows)/gal_dt:.1f} img/s)")

    gal_unicodes_arr = np.array(gal_unicodes)
    for split_key, tag in [("crossbook_queries", "crossbook"), ("physdeg_queries", "physdeg")]:
        queries = manifest[split_key]
        q_imgs = [preprocess_letterbox_rgb(Image.open(q["path"]), args.img_size) for q in queries]
        tq0 = time.perf_counter()
        q_embs = embed_images(model, q_imgs, batch_size=args.batch_size)
        sims = q_embs @ gal_embs.T
        ranks: List[Optional[int]] = []
        books: List[str] = []
        for qi, q in enumerate(queries):
            order = np.argsort(-sims[qi])[:100]
            ranked_cps = [str(gal_unicodes_arr[j]) for j in order]
            ranks.append(compute_rank(ranked_cps, q["unicode"]))
            books.append(q["book_id"])
        tq_dt = time.perf_counter() - tq0
        summary = summarize_ranks(ranks, books=books)
        ms_per_q = (tq_dt * 1000.0) / max(1, len(queries))
        name = f"DINOv2-S/14 NNX ({args.img_size}px)"
        print(f"=== {tag} ({len(queries)} queries vs {len(gal_rows)} gallery) ===")
        print(format_summary_row(name, summary, latency_ms=ms_per_q))
        out_path = out_dir / f"dinov2_nnx_{args.img_size}_{tag}.json"
        out_path.write_text(
            json.dumps(
                {
                    "name": name,
                    "split": split_key,
                    "img_size": args.img_size,
                    "gallery_size": len(gal_rows),
                    "ms_per_query": ms_per_q,
                    "summary": summary,
                    "ranks": ranks,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
