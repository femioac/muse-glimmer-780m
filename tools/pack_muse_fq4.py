#!/usr/bin/env python3
"""Direct lossless packer from Meta QAD INT4 safetensors (fractional_q4 g=256) to Shifter GGUF."""
import argparse
import glob
import json
import os
import shutil
import struct
import time
import numpy as np

ALIGN = 32
GGML_F32, GGML_I8, GGML_BF16 = 0, 24, 30


def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def f32_to_bf16(x: np.ndarray) -> np.ndarray:
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    r = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (r >> np.uint32(16)).astype(np.uint16)


def bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


class StStore:
    def __init__(self, src_dir: str):
        self.src_dir = src_dir
        self.tensors = {}
        idx = os.path.join(src_dir, "model.safetensors.index.json")
        if os.path.exists(idx):
            wmap = json.load(open(idx))["weight_map"]
            files = sorted(set(wmap.values()))
            st_files = [os.path.join(src_dir, fn) for fn in files]
        else:
            st_files = sorted(glob.glob(os.path.join(src_dir, "*.safetensors")))
        for sf in st_files:
            with open(sf, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
                base = 8 + hlen
                for k, v in hdr.items():
                    if k == "__metadata__":
                        continue
                    off0, off1 = v["data_offsets"]
                    self.tensors[k] = (sf, base + off0, off1 - off0, v["dtype"], list(v["shape"]))

    def shape(self, name: str):
        return self.tensors[name][4]

    def read_bytes(self, name: str) -> bytes:
        sf, off, nbytes, _, _ = self.tensors[name]
        with open(sf, "rb") as f:
            f.seek(off)
            return f.read(nbytes)

    def read_u16(self, name: str) -> np.ndarray:
        sf, off, nbytes, _, shape = self.tensors[name]
        with open(sf, "rb") as f:
            f.seek(off)
            return np.frombuffer(f.read(nbytes), dtype=np.uint16).reshape(shape)

    def read_f32(self, name: str, shift: float = 0.0) -> np.ndarray:
        sf, off, nbytes, dt, shape = self.tensors[name]
        with open(sf, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        if dt == "BF16":
            arr = bf16_to_f32(np.frombuffer(raw, dtype=np.uint16)).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy().reshape(shape)
        else:
            raise ValueError(f"unsupported dtype {dt} for {name}")
        if shift != 0.0:
            arr = arr + np.float32(shift)
        return np.ascontiguousarray(arr, dtype=np.float32)

    def stream_raw_to(self, name: str, out_f):
        sf, off, nbytes, _, _ = self.tensors[name]
        buf = bytearray(32 << 20)
        mv = memoryview(buf)
        rem = nbytes
        with open(sf, "rb") as f:
            f.seek(off)
            while rem > 0:
                n = f.readinto(mv[:min(rem, len(buf))])
                if not n:
                    raise IOError(f"short read on {name}")
                out_f.write(mv[:n])
                rem -= n


def write_gguf_streaming(out_path: str, meta_kv, specs):
    # specs: list of (gguf_name, ggml_type, ne_ggml_order, nbytes, writer_fn)
    tmp = out_path + ".tmp"
    t0 = time.time()
    with open(tmp, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(specs), len(meta_kv)))
        for k, v in meta_kv:
            put_str(f, k)
            if isinstance(v, str):
                f.write(struct.pack("<I", 8))
                put_str(f, v)
            elif isinstance(v, int):
                f.write(struct.pack("<II", 4, v))
            else:
                raise ValueError(f"unsupported meta type for {k}")

        offset = 0
        for gname, gt, ne, sz, _ in specs:
            put_str(f, gname)
            f.write(struct.pack("<I", len(ne)))
            for d in ne:
                f.write(struct.pack("<Q", d))
            f.write(struct.pack("<IQ", gt, offset))
            offset += (sz + ALIGN - 1) // ALIGN * ALIGN

        pos = f.tell()
        pad = (ALIGN - (pos % ALIGN)) % ALIGN
        if pad:
            f.write(b"\x00" * pad)

        for gname, gt, ne, sz, writer in specs:
            start = f.tell()
            writer(f)
            wrote = f.tell() - start
            if wrote != sz:
                raise RuntimeError(f"size mismatch for {gname}: wrote {wrote}, expected {sz}")
            rpad = (ALIGN - (sz % ALIGN)) % ALIGN
            if rpad:
                f.write(b"\x00" * rpad)
    os.replace(tmp, out_path)
    dt = time.time() - t0
    sz = os.path.getsize(out_path)
    print(f"Wrote {out_path}: {sz / (1024**3):.2f} GiB ({len(specs)} tensors) in {dt:.1f}s")


def make_scale_off_writer(st: StStore, prefixes):
    def writer(f):
        for p in prefixes:
            sc = st.read_u16(p + ".weight_scale")
            of = st.read_u16(p + ".weight_offset")
            packed = sc.astype(np.uint32) | (of.astype(np.uint32) << np.uint32(16))
            f.write(np.ascontiguousarray(packed).tobytes())
    return writer


def make_packed_writer(st: StStore, prefixes):
    def writer(f):
        for p in prefixes:
            st.stream_raw_to(p + ".weight_packed", f)
    return writer


def encode_i8_rowwise(st: StStore, src_name: str):
    w = st.read_f32(src_name, 0.0)
    peak = np.max(np.abs(w), axis=1)
    so_bf16 = f32_to_bf16(np.maximum(peak / 127.0, 1e-30).astype(np.float32))
    so_f32 = bf16_to_f32(so_bf16)
    q = np.clip(np.rint(w / so_f32[:, None]), -127.0, 127.0).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(so_bf16)


def pack_target(src_dir: str, out_gguf: str):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    tc = cfg["text_config"]
    st = StStore(src_dir)

    weights = []
    parameters = {}
    storage = []
    specs = []
    offset = 0

    def add_tensor(mname, gt, shape_rm, nbytes, writer):
        nonlocal offset
        ne = list(reversed(shape_rm))
        specs.append((mname, gt, ne, nbytes, writer))
        storage.append({
            "name": mname, "offset": offset, "bytes": nbytes, "shape": shape_rm, "type": gt,
        })
        offset += (nbytes + ALIGN - 1) // ALIGN * ALIGN

    def add_fq4(wname, prefixes):
        total_n = 0
        k = None
        for p in prefixes:
            sh = st.shape(p + ".weight_packed")
            if k is None:
                k = sh[1] * 2
            elif k != sh[1] * 2:
                raise ValueError(f"K mismatch in {wname}")
            total_n += sh[0]
        assert k % 256 == 0
        ng = k // 256
        add_tensor(wname + ".weight", GGML_I8, [total_n, k // 2], total_n * (k // 2),
                   make_packed_writer(st, prefixes))
        add_tensor(wname + ".scale_off", GGML_F32, [total_n, ng], total_n * ng * 4,
                   make_scale_off_writer(st, prefixes))
        weights.append({
            "codec": "fq4-g256-v1",
            "name": wname,
            "shape": [total_n, k],
            "core": wname + ".weight",
            "output_scale": wname + ".scale_off",
            "quantization": {"bits": 4, "group": 256, "format": "fractional_q4"},
        })
        parameters[wname] = {"parts": [{"tensor": wname, "range": [0, total_n * k]}]}

    def add_f32_norm(wname, src_name, shift):
        sh = st.shape(src_name)
        n = int(np.prod(sh))
        add_tensor(wname, GGML_F32, sh, n * 4,
                   lambda f, sn=src_name, shf=shift: f.write(st.read_f32(sn, shf).tobytes()))
        weights.append({"codec": "fp32", "name": wname, "shape": sh, "core": wname})
        parameters[wname] = {"tensor": wname}

    add_fq4("token_embd", ["model.language_model.embed_tokens"])
    add_fq4("lm_head", ["lm_head"])
    add_f32_norm("output_norm", "model.language_model.norm.weight", 0.0)

    n_layers = tc["num_hidden_layers"]
    for i in range(n_layers):
        hp = f"model.language_model.layers.{i}."
        op = f"blk.{i}."
        add_f32_norm(op + "attn_norm", hp + "input_layernorm.weight", 1.0)
        add_f32_norm(op + "attn_post_norm", hp + "post_attention_layernorm.weight", 1.0)
        add_f32_norm(op + "ffn_norm", hp + "pre_feedforward_layernorm.weight", 1.0)
        add_f32_norm(op + "ffn_post_norm", hp + "post_feedforward_layernorm.weight", 1.0)
        add_fq4(op + "attn_qkv_gate", [
            hp + "self_attn.q_proj", hp + "self_attn.k_proj",
            hp + "self_attn.v_proj", hp + "self_attn.gate_proj",
        ])
        add_fq4(op + "attn_output", [hp + "self_attn.o_proj"])
        add_fq4(op + "ffn_gate_up", [hp + "mlp.gate_proj", hp + "mlp.up_proj"])
        add_fq4(op + "ffn_down", [hp + "mlp.down_proj"])

    text_cfg = {
        "model_type": "muse_glimmer_text",
        "hidden_size": tc["hidden_size"],
        "intermediate_size": tc["intermediate_size"],
        "num_hidden_layers": tc["num_hidden_layers"],
        "num_attention_heads": tc["num_attention_heads"],
        "num_key_value_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "vocab_size": tc["vocab_size"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "post_norm_eps": tc["post_norm_eps"],
        "qk_scale_factor": tc["qk_scale_factor"],
        "output_multiplier": tc["output_multiplier"],
        "final_logit_softcapping": tc["final_logit_softcapping"],
        "sliding_window": tc["sliding_window"],
        "rope_theta": tc["rope_parameters"]["rope_theta"],
        "layer_types": tc["layer_types"],
        "bos_token_id": tc["bos_token_id"],
        "eos_token_id": tc["eos_token_id"],
    }
    model_map = {
        "contract": {"format_version": "ggml-muse-glimmer-mapped-0.1", "execution_profile": "protected-a8"},
        "preset": "Muse-Glimmer-1.5-30B Meta QAD FQ4-G256 (fq4-g256-v1)",
        "model_components": {"text": {"config": text_cfg}},
        "weights": weights,
        "parameters": parameters,
        "storage": storage,
    }
    meta_kv = [
        ("shifter.schema", "shifter-ggml-0.1"),
        ("shifter.profile", "muse-glimmer-mapped-sq"),
        ("shifter.model_map", json.dumps(model_map, separators=(",", ":"))),
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_gguf)), exist_ok=True)
    write_gguf_streaming(out_gguf, meta_kv, specs)

    out_dir = os.path.dirname(os.path.abspath(out_gguf))
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "config.json"):
        src_f = os.path.join(src_dir, fn)
        dst_f = os.path.join(out_dir, fn)
        if os.path.exists(src_f) and not os.path.exists(dst_f):
            shutil.copy2(src_f, dst_f)


def pack_dflash(src_dir: str, out_gguf: str):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    dc = cfg["dflash_config"]
    st = StStore(src_dir)

    specs = []
    tmeta = {}
    weights_meta = {}

    def add_tensor(name, dtype_str, gt, shape_rm, nbytes, writer):
        ne = list(reversed(shape_rm))
        specs.append((name, gt, ne, nbytes, writer))
        tmeta[name] = {"dtype": dtype_str, "shape": shape_rm}

    def add_fq4(wname, prefixes):
        total_n = 0
        k = None
        for p in prefixes:
            sh = st.shape(p + ".weight_packed")
            if k is None:
                k = sh[1] * 2
            elif k != sh[1] * 2:
                raise ValueError(f"K mismatch in {wname}")
            total_n += sh[0]
        assert k % 256 == 0
        ng = k // 256
        add_tensor(wname + ".weight", "i8", GGML_I8, [total_n, k // 2], total_n * (k // 2),
                   make_packed_writer(st, prefixes))
        add_tensor(wname + ".scale_off", "u32", GGML_F32, [total_n, ng], total_n * ng * 4,
                   make_scale_off_writer(st, prefixes))
        weights_meta[wname] = {
            "codec": "fq4-g256-v1", "shape": [total_n, k],
            "core": wname + ".weight", "scale_out": wname + ".scale_off",
        }

    def add_i8(wname, src_name):
        sh = st.shape(src_name)
        n, k = sh
        q, so = encode_i8_rowwise(st, src_name)
        add_tensor(wname + ".weight", "i8", GGML_I8, [n, k], n * k, lambda f, d=q: f.write(d.tobytes()))
        add_tensor(wname + ".scale_out", "bf16", GGML_BF16, [n], n * 2, lambda f, d=so: f.write(d.tobytes()))
        weights_meta[wname] = {
            "codec": "int8-channel-v1", "shape": [n, k],
            "core": wname + ".weight", "scale_out": wname + ".scale_out",
        }

    def add_f32(wname, src_name):
        sh = st.shape(src_name)
        n = int(np.prod(sh))
        add_tensor(wname, "f32", GGML_F32, sh, n * 4,
                   lambda f, sn=src_name: f.write(st.read_f32(sn, 0.0).tobytes()))

    def add_bf16(wname, src_name):
        sh = st.shape(src_name)
        n = int(np.prod(sh))
        add_tensor(wname, "bf16", GGML_BF16, sh, n * 2,
                   lambda f, sn=src_name: st.stream_raw_to(sn, f))

    add_fq4("fc", ["fc"])
    add_f32("hidden_norm", "hidden_norm.weight")
    add_f32("norm", "norm.weight")
    add_bf16("selector_hidden", "candidate_selector.hidden_projection.weight")
    add_bf16("selector_prev", "candidate_selector.predecessor_codebook")
    add_bf16("selector_next", "candidate_selector.successor_codebook")

    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        add_f32(p + "input_layernorm", p + "input_layernorm.weight")
        add_f32(p + "post_attention_layernorm", p + "post_attention_layernorm.weight")
        add_f32(p + "q_norm", p + "self_attn.q_norm.weight")
        add_f32(p + "k_norm", p + "self_attn.k_norm.weight")
        add_f32(p + "attn_conv_base", p + "attention_conv.base_kernel")
        add_f32(p + "ffn_conv_base", p + "mlp_conv.base_kernel")
        add_i8(p + "attn_conv_proj", p + "attention_conv.kernel_projection.weight")
        add_i8(p + "ffn_conv_proj", p + "mlp_conv.kernel_projection.weight")
        add_fq4(p + "qkv_proj", [p + "self_attn.q_proj", p + "self_attn.k_proj", p + "self_attn.v_proj"])
        add_fq4(p + "o_proj", [p + "self_attn.o_proj"])
        add_fq4(p + "gate_up_proj", [p + "mlp.gate_proj", p + "mlp.up_proj"])
        add_fq4(p + "down_proj", [p + "mlp.down_proj"])

    dflash_map = {
        "config": {
            "hidden_size": cfg["hidden_size"],
            "intermediate_size": cfg["intermediate_size"],
            "num_hidden_layers": cfg["num_hidden_layers"],
            "num_attention_heads": cfg["num_attention_heads"],
            "num_key_value_heads": cfg["num_key_value_heads"],
            "head_dim": cfg["head_dim"],
            "rms_norm_eps": cfg["rms_norm_eps"],
            "rope_theta": cfg["rope_parameters"]["rope_theta"],
            "vocab_size": cfg["vocab_size"],
            "sliding_window": cfg["sliding_window"],
            "block_size": dc["block_size"],
            "mask_token_id": dc["mask_token_id"],
            "target_layer_ids": dc["target_layer_ids"],
            "conv_kernel_size": dc["conv_kernel_size"],
            "conv_group_size": dc["conv_group_size"],
            "selector_rank": dc["selector_rank"],
            "selector_top_k": dc["selector_top_k"],
        },
        "weights": weights_meta,
        "tensors": tmeta,
    }
    meta_kv = [
        ("shifter.schema", "shifter-ggml-0.1"),
        ("shifter.profile", "muse-dflash2-0.1"),
        ("shifter.dflash2_map", json.dumps(dflash_map, separators=(",", ":"))),
    ]
    os.makedirs(os.path.dirname(os.path.abspath(out_gguf)), exist_ok=True)
    write_gguf_streaming(out_gguf, meta_kv, specs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("target", "dflash"), required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "target":
        pack_target(args.src, args.out)
    else:
        pack_dflash(args.src, args.out)


if __name__ == "__main__":
    main()
