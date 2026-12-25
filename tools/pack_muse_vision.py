#!/usr/bin/env python3
"""Lossless packer for Meta Muse-Glimmer-1.5-30B-INT4 ViT-G/14 vision encoder -> GGUF v3.

Reads shard 4 (model-00004-of-00004.safetensors) + config.json directly and preserves Meta's
IMATRIX-calibrated int4_affine (g=32) and int8_symmetric (g=32) vision weights bit-for-bit
without requantization (~1.65 GiB total).
"""

import argparse
import json
import os
import struct
import time
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

# Standard GGML tensor types
GGML_F32 = 0
GGML_F16 = 1
GGML_I8 = 24
GGML_I32 = 26

# GGUF KV value types
KV_UINT32 = 4
KV_FLOAT32 = 6
KV_STRING = 8
KV_ARRAY = 9


def _bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def _load_safetensors_header(path: Path):
    with open(path, "rb") as f:
        hlen = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen


class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wmap = idx["weight_map"]
        self.files = {}
        self.headers = {}

    def _open(self, fname: str):
        if fname not in self.files:
            p = self.dir / fname
            hdr, base = _load_safetensors_header(p)
            self.headers[fname] = (hdr, base)
            self.files[fname] = open(p, "rb")
        return self.files[fname], self.headers[fname]

    def read_raw(self, name: str):
        fname = self.wmap[name]
        f, (hdr, base) = self._open(fname)
        meta = hdr[name]
        s, e = meta["data_offsets"]
        f.seek(base + s)
        return f.read(e - s), meta["dtype"], tuple(meta["shape"])

    def read_f32(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        if dt == "BF16":
            arr = _bf16_to_f32(raw)
        elif dt == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        else:
            raise ValueError(f"unsupported dtype {dt} for {name}")
        return arr.reshape(sh)

    def read_u8(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        assert dt == "U8", f"expected U8 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.uint8).reshape(sh)

    def read_i8(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        assert dt == "I8", f"expected I8 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.int8).reshape(sh)

    def read_f16_u16(self, name: str) -> np.ndarray:
        raw, dt, sh = self.read_raw(name)
        assert dt == "F16", f"expected F16 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.uint16).reshape(sh)

    def close(self):
        for f in self.files.values():
            f.close()


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, vtype: int, val) -> bytes:
    out = _pack_str(key) + struct.pack("<I", vtype)
    if vtype == KV_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == KV_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == KV_STRING:
        out += _pack_str(str(val))
    elif vtype == KV_ARRAY:
        sub_type, arr = val
        out += struct.pack("<IQ", sub_type, len(arr))
        for x in arr:
            if sub_type == KV_FLOAT32:
                out += struct.pack("<f", float(x))
            elif sub_type == KV_UINT32:
                out += struct.pack("<I", int(x))
            else:
                raise ValueError(f"unsupported array sub_type {sub_type}")
    else:
        raise ValueError(f"unsupported kv type {vtype}")
    return out


def _pad_to(n: int, align: int = ALIGN) -> int:
    return (n + align - 1) // align * align


def pack_vision(src_dir: Path, out_path: Path):
    t0 = time.monotonic()
    cfg = json.loads((src_dir / "config.json").read_text())
    vc = cfg["vision_config"]
    layers = int(vc["num_hidden_layers"])
    hidden = int(vc["hidden_size"])
    heads = int(vc["num_attention_heads"])
    ff = int(vc["intermediate_size"])
    patch_size = int(vc["patch_size"])
    patch_temporal = int(vc.get("patch_temporal", 2))
    merge_size = int(vc["merge_size"])
    eps = float(vc["layer_norm_eps"])
    out_hidden = int(cfg["text_config"]["hidden_size"]) if "text_config" in cfg else 6656

    rd = SafetensorsReader(src_dir)
    tensors = []  # list of (name, ggml_type, gguf_ne_dims, raw_bytes)

    def add_f32(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float32)
        ne = tuple(reversed(a.shape))  # GGUF ne[0] is innermost
        tensors.append((name, GGML_F32, ne, a.tobytes()))

    def add_f16(name: str, arr: np.ndarray):
        a = np.ascontiguousarray(arr, dtype=np.float16)
        ne = tuple(reversed(a.shape))
        tensors.append((name, GGML_F16, ne, a.tobytes()))

    def add_q4_g32(prefix: str, q4: np.ndarray, sc_u16: np.ndarray, mn_u16: np.ndarray):
        # q4: U8 [N, K/2], sc_u16 & mn_u16: U16 [N, K/32] -> interleaved U32 [N, K/32] (low=scale, high=min)
        q4c = np.ascontiguousarray(q4, dtype=np.uint8)
        sm = sc_u16.astype(np.uint32) | (mn_u16.astype(np.uint32) << 16)
        smc = np.ascontiguousarray(sm, dtype=np.uint32)
        tensors.append((prefix + ".q4", GGML_I8, tuple(reversed(q4c.shape)), q4c.tobytes()))
        tensors.append((prefix + ".sm", GGML_I32, tuple(reversed(smc.shape)), smc.tobytes()))

    def add_i8_g32(prefix: str, i8: np.ndarray, sc_u16: np.ndarray):
        i8c = np.ascontiguousarray(i8, dtype=np.int8)
        scc = np.ascontiguousarray(sc_u16, dtype=np.uint16)
        tensors.append((prefix + ".i8", GGML_I8, tuple(reversed(i8c.shape)), i8c.tobytes()))
        tensors.append((prefix + ".sc", GGML_F16, tuple(reversed(scc.shape)), scc.tobytes()))

    # 1. Patch embedder: sum temporal slices [hidden, pt=2, 3, 14, 14] -> [hidden, 588], pad cols -> 608
    pw = rd.read_f32("model.vision_tower.patch_embedder.patch_embedding.weight")
    pw = pw.reshape(hidden, patch_temporal, 3, patch_size, patch_size).sum(axis=1).reshape(hidden, -1)
    pad_cols = ((pw.shape[1] + 31) // 32) * 32
    pw_pad = np.zeros((hidden, pad_cols), dtype=np.float32)
    pw_pad[:, :pw.shape[1]] = pw
    add_f16("v.patch_embd.weight", pw_pad)

    pos_emb = rd.read_f32("model.vision_tower.patch_embedder.position_embedding_table.weight")
    add_f32("v.position_embd.weight", pos_emb)

    add_f32("v.pre_ln.weight", rd.read_f32("model.vision_tower.ln_pre.weight"))
    add_f32("v.pre_ln.bias", rd.read_f32("model.vision_tower.ln_pre.bias"))

    # 2. 50 ViT layers (native int4_affine g=32 + int8_symmetric g=32)
    for il in range(layers):
        sp = f"model.vision_tower.layers.{il}."
        dp = f"v.blk.{il}."
        add_f32(dp + "ln1.weight", rd.read_f32(sp + "norm1.weight"))
        add_f32(dp + "ln1.bias", rd.read_f32(sp + "norm1.bias"))

        # Fuse q_proj + k_proj (both int4_affine g=32) into attn_qk [2*hidden, hidden]
        qk_q4 = np.concatenate([rd.read_u8(sp + "attn.q_proj.weight_packed"),
                                rd.read_u8(sp + "attn.k_proj.weight_packed")], axis=0)
        qk_sc = np.concatenate([rd.read_f16_u16(sp + "attn.q_proj.weight_scale"),
                                rd.read_f16_u16(sp + "attn.k_proj.weight_scale")], axis=0)
        qk_mn = np.concatenate([rd.read_f16_u16(sp + "attn.q_proj.weight_min"),
                                rd.read_f16_u16(sp + "attn.k_proj.weight_min")], axis=0)
        add_q4_g32(dp + "attn_qk", qk_q4, qk_sc, qk_mn)
        add_f32(dp + "attn_qk.bias", np.concatenate([rd.read_f32(sp + "attn.q_proj.bias"),
                                                     rd.read_f32(sp + "attn.k_proj.bias")], axis=0))

        # v_proj (int8_symmetric g=32)
        add_i8_g32(dp + "attn_v", rd.read_i8(sp + "attn.v_proj.weight"),
                   rd.read_f16_u16(sp + "attn.v_proj.weight_scale"))
        add_f32(dp + "attn_v.bias", rd.read_f32(sp + "attn.v_proj.bias"))

        # attn.proj (int4_affine g=32)
        add_q4_g32(dp + "attn_out", rd.read_u8(sp + "attn.proj.weight_packed"),
                   rd.read_f16_u16(sp + "attn.proj.weight_scale"),
                   rd.read_f16_u16(sp + "attn.proj.weight_min"))
        add_f32(dp + "attn_out.bias", rd.read_f32(sp + "attn.proj.bias"))

        add_f32(dp + "ln2.weight", rd.read_f32(sp + "norm2.weight"))
        add_f32(dp + "ln2.bias", rd.read_f32(sp + "norm2.bias"))

        # mlp.fc1 (int4_affine g=32)
        add_q4_g32(dp + "ffn_up", rd.read_u8(sp + "mlp.fc1.weight_packed"),
                   rd.read_f16_u16(sp + "mlp.fc1.weight_scale"),
                   rd.read_f16_u16(sp + "mlp.fc1.weight_min"))
        add_f32(dp + "ffn_up.bias", rd.read_f32(sp + "mlp.fc1.bias"))

        # mlp.fc2 (int8_symmetric g=32)
        add_i8_g32(dp + "ffn_down", rd.read_i8(sp + "mlp.fc2.weight"),
                   rd.read_f16_u16(sp + "mlp.fc2.weight_scale"))
        add_f32(dp + "ffn_down.bias", rd.read_f32(sp + "mlp.fc2.bias"))

    # 3. Post-LN + 3-layer adapter/projection MLP (F16)
    add_f32("v.post_ln.weight", rd.read_f32("model.vision_tower.ln_post.weight"))
    add_f32("v.post_ln.bias", rd.read_f32("model.vision_tower.ln_post.bias"))
    add_f16("mm.0.weight", rd.read_f32("model.vision_adapter.fc1.weight"))
    add_f16("mm.1.weight", rd.read_f32("model.vision_adapter.fc2.weight"))
    add_f16("mm.2.weight", rd.read_f32("model.vision_projection.weight"))
    rd.close()

    kvs = [
        ("general.alignment", KV_UINT32, ALIGN),
        ("clip.projector_type", KV_STRING, "muse-glimmer-1.5"),
        ("shifter.vision_format", KV_STRING, "muse-q4q8-g32-v1"),
        ("clip.vision.block_count", KV_UINT32, layers),
        ("clip.vision.embedding_length", KV_UINT32, hidden),
        ("clip.vision.attention.head_count", KV_UINT32, heads),
        ("clip.vision.feed_forward_length", KV_UINT32, ff),
        ("clip.vision.patch_size", KV_UINT32, patch_size),
        ("clip.vision.spatial_merge_size", KV_UINT32, merge_size),
        ("clip.vision.projection_dim", KV_UINT32, out_hidden),
        ("clip.vision.attention.layer_norm_epsilon", KV_FLOAT32, eps),
        ("clip.vision.image_mean", KV_ARRAY, (KV_FLOAT32, [0.5, 0.5, 0.5])),
        ("clip.vision.image_std", KV_ARRAY, (KV_FLOAT32, [0.5, 0.5, 0.5])),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION, len(tensors), len(kvs))
    for k, vt, v in kvs:
        header += _pack_kv(k, vt, v)

    off = 0
    for name, gtype, ne, raw in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(ne))
        for d in ne:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", gtype, off)
        off = _pad_to(off + len(raw), ALIGN)

    data_start = _pad_to(len(header), ALIGN)
    header += b"\x00" * (data_start - len(header))

    with open(out_path, "wb") as f:
        f.write(header)
        cur = 0
        for _, _, _, raw in tensors:
            f.write(raw)
            cur += len(raw)
            pad = _pad_to(cur, ALIGN) - cur
            if pad:
                f.write(b"\x00" * pad)
                cur += pad

    dt = time.monotonic() - t0
    sz_gib = out_path.stat().st_size / (1024 ** 3)
    print(f"packed {len(tensors)} vision tensors -> {out_path} ({sz_gib:.3f} GiB) in {dt:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to Meta Muse-Glimmer-1.5-30B-INT4 HF snapshot dir")
    ap.add_argument("--out", default="models/muse-glimmer/mmproj-Muse-Glimmer-1.5-INT4.gguf")
    args = ap.parse_args()
    pack_vision(Path(args.src), Path(args.out))


if __name__ == "__main__":
    main()
