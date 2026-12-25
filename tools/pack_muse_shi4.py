#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import struct
import sys

ALIGN = 32
GGML_F32, GGML_I8, GGML_BF16 = 0, 24, 30


def put_str(f, s):
    b = s.encode("utf-8")
    f.write(struct.pack("<Q", len(b)))
    f.write(b)


def write_gguf(out_path, meta_kv, entries):
    # entries: list of (gguf_name, ggml_type, ne_list_ggml_order, file_path, nbytes)
    tmp = out_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<4sIQQ", b"GGUF", 3, len(entries), len(meta_kv)))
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
        for gname, gt, ne, _, sz in entries:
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

        buf = bytearray(32 << 20)
        mv = memoryview(buf)
        for gname, gt, ne, fpath, sz in entries:
            rem = sz
            with open(fpath, "rb") as sf:
                while rem > 0:
                    n = sf.readinto(mv[:min(rem, len(buf))])
                    if not n:
                        raise IOError(f"short read on {fpath}")
                    f.write(mv[:n])
                    rem -= n
            rpad = (ALIGN - (sz % ALIGN)) % ALIGN
            if rpad:
                f.write(b"\x00" * rpad)
    os.replace(tmp, out_path)


def pack_target(src_dir, parts_dir, out_gguf):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    tc = cfg["text_config"]
    manifest = json.load(open(os.path.join(parts_dir, "manifest.json")))

    weights = []
    parameters = {}
    storage = []
    entries = []
    offset = 0

    def add_file(mname, gt, shape_row_major, fpath):
        nonlocal offset
        sz = os.path.getsize(fpath)
        ne = list(reversed(shape_row_major))
        entries.append((mname, gt, ne, fpath, sz))
        storage.append({
            "name": mname,
            "offset": offset,
            "bytes": sz,
            "shape": shape_row_major,
            "type": gt,
        })
        offset += (sz + ALIGN - 1) // ALIGN * ALIGN

    for wname, e in manifest.items():
        codec = e["codec"]
        shape = e["shape"]
        base = os.path.join(parts_dir, wname)
        if codec == "shi4-g8-planar-v1":
            n, k = shape
            hblk = e["hadamard_block"]
            add_file(wname + ".weight", GGML_I8, [n, k // 2], base + ".codes")
            add_file(wname + ".corr", GGML_I8, [n, k // 16], base + ".corr")
            add_file(wname + ".scale_in", GGML_BF16, [1, k], base + ".si")
            add_file(wname + ".scale_out", GGML_BF16, [n], base + ".so")
            add_file(wname + ".signs", GGML_BF16, [k], base + ".signs")
            weights.append({
                "codec": "shi4-g8-planar-v1",
                "name": wname,
                "shape": [n, k],
                "core": wname + ".weight",
                "corrections": wname + ".corr",
                "input_scale": wname + ".scale_in",
                "output_scale": wname + ".scale_out",
                "signs": wname + ".signs",
                "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                "rotation": {"block": hblk, "kind": "normalized_signed_hadamard", "order": "signs_then_hadamard_then_input_scale"},
                "quantization": {
                    "bits": 4, "group": 8, "append_bits": 4, "shift_bits": 0,
                    "base_signed": True, "correction": "signed_additive",
                    "saturation": "int8", "drop_lsb_bits": 0, "layout": "planar",
                },
                "fit_rel_error": e["rel_error"],
            })
            parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}
        elif codec == "int8-channel-v1":
            n, k = shape
            add_file(wname + ".weight", GGML_I8, [n, k], base + ".i8")
            add_file(wname + ".scale_in", GGML_BF16, [1, k], base + ".si")
            add_file(wname + ".scale_out", GGML_BF16, [n], base + ".so")
            weights.append({
                "codec": "int8-channel-v1",
                "name": wname,
                "shape": [n, k],
                "core": wname + ".weight",
                "input_scale": wname + ".scale_in",
                "output_scale": wname + ".scale_out",
                "input_scale_segments": [{"begin": 0, "end": n, "scale_index": 0}],
                "fit_rel_error": e["rel_error"],
            })
            parameters[wname] = {"parts": [{"tensor": wname, "range": [0, n * k]}]}
        elif codec == "fp32":
            add_file(wname, GGML_F32, shape, base + ".f32")
            weights.append({"codec": "fp32", "name": wname, "shape": shape, "core": wname})
            parameters[wname] = {"tensor": wname}
        else:
            raise ValueError(f"unsupported codec {codec}")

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
        "preset": "Muse-Glimmer-1.5-30B SHI4 (shi4-g8-planar-v1) + I8 head/embed",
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
    write_gguf(out_gguf, meta_kv, entries)

    # Copy tokenizer/chat template alongside model for serve.py auto-detection
    out_dir = os.path.dirname(os.path.abspath(out_gguf))
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "config.json"):
        src_f = os.path.join(src_dir, fn)
        dst_f = os.path.join(out_dir, fn)
        if os.path.exists(src_f) and not os.path.exists(dst_f):
            shutil.copy2(src_f, dst_f)

    sz = os.path.getsize(out_gguf)
    print(f"Wrote {out_gguf}: {sz / (1024**3):.2f} GiB ({len(entries)} tensors)")


def pack_dflash(src_dir, parts_dir, out_gguf):
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    dc = cfg["dflash_config"]
    manifest = json.load(open(os.path.join(parts_dir, "manifest.json")))

    entries = []
    tmeta = {}
    offset = 0

    def add_file(name, dtype_str, gt, shape, fpath):
        nonlocal offset
        sz = os.path.getsize(fpath)
        ne = list(reversed(shape))
        entries.append((name, gt, ne, fpath, sz))
        tmeta[name] = {"dtype": dtype_str, "shape": shape}
        offset += (sz + ALIGN - 1) // ALIGN * ALIGN

    weights_meta = {}
    for wname, e in manifest.items():
        codec = e["codec"]
        shape = e["shape"]
        base = os.path.join(parts_dir, wname)
        if codec == "shi4-g8-planar-v1":
            n, k = shape
            add_file(wname + ".weight", "i8", GGML_I8, [n, k // 2], base + ".codes")
            add_file(wname + ".corr", "i8", GGML_I8, [n, k // 16], base + ".corr")
            add_file(wname + ".scale_in", "bf16", GGML_BF16, [1, k], base + ".si")
            add_file(wname + ".scale_out", "bf16", GGML_BF16, [n], base + ".so")
            add_file(wname + ".signs", "bf16", GGML_BF16, [k], base + ".signs")
            weights_meta[wname] = {
                "codec": "shi4-g8-planar-v1", "shape": [n, k], "hadamard_block": e["hadamard_block"],
                "core": wname + ".weight", "corr": wname + ".corr",
                "scale_in": wname + ".scale_in", "scale_out": wname + ".scale_out", "signs": wname + ".signs",
            }
        elif codec == "int8-channel-v1":
            n, k = shape
            add_file(wname + ".weight", "i8", GGML_I8, [n, k], base + ".i8")
            add_file(wname + ".scale_out", "bf16", GGML_BF16, [n], base + ".so")
            weights_meta[wname] = {
                "codec": "int8-channel-v1", "shape": [n, k],
                "core": wname + ".weight", "scale_out": wname + ".scale_out",
            }
        elif codec == "fp32":
            add_file(wname, "f32", GGML_F32, shape, base + ".f32")
        elif codec == "bf16":
            add_file(wname, "bf16", GGML_BF16, shape, base + ".bf16")
        else:
            raise ValueError(f"unsupported codec {codec}")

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
    write_gguf(out_gguf, meta_kv, entries)
    sz = os.path.getsize(out_gguf)
    print(f"Wrote {out_gguf}: {sz / (1024**3):.2f} GiB ({len(entries)} tensors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("target", "dflash"), required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "target":
        pack_target(args.src, args.parts, args.out)
    else:
        pack_dflash(args.src, args.parts, args.out)


if __name__ == "__main__":
    main()
