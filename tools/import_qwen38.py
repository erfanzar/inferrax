"""Import a local Gyro-M GGUF pair. Keep PLE and TQ2_T mapped in their original files."""

import argparse
import json
import re
import shutil
import struct
import sys
from pathlib import Path

import numpy as np


def config(m):
    return {
        "model_type": "qwen38_flash_next",
        "architectures": ["Qwen38FlashNextForCausalLM"],
        "eos_token_id": [248046, 248044],
        "text_config": {
            "model_type": "qwen38_flash_next_text",
            "num_hidden_layers": 48,
            "hidden_size": 2560,
            "num_attention_heads": 24,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "vocab_size": 248320,
            "num_experts": 512,
            "num_experts_per_tok": 10,
            "moe_intermediate_size": 640,
            "shared_expert_intermediate_size": 640,
            "max_position_embeddings": 262144,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
            "linear_conv_kernel_dim": 4,
            "linear_num_value_heads": 48,
            "linear_num_key_heads": 16,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "hc_count": 4,
            "hc_lowrank": 320,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "indexer_n_heads": 4,
            "indexer_head_dim": 128,
            "layer_types": [
                "full_attention" if i % 4 == 3 else "linear_attention"
                for i in range(48)
            ],
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "ple_layer_ids": [2],
            "ple_embed_dim": 2560,
            "ple_conv_kernel_size": 4,
            "split_ngram_parts": 1,
            "eos_token_id": m["qwen4exp.ple.eos_token_id"],
        },
    }


def restore_v(a, axis=0):
    # GGUF stores [v_per_k, k_heads, head_dim]. Restore the grouped HF order.
    idx = np.arange(a.shape[axis]).reshape(3, 16, -1).transpose(1, 0, 2).reshape(-1)
    return np.take(a, idx, axis=axis)


names = {
    "attn_gate": "linear_attn.in_proj_z",
    "attn_qkv": "linear_attn.in_proj_qkv",
    "ssm_alpha": "linear_attn.in_proj_a",
    "ssm_beta": "linear_attn.in_proj_b",
    "ssm_out": "linear_attn.out_proj",
    "ssm_conv1d": "linear_attn.conv1d",
    "ssm_norm": "linear_attn.norm",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt": "linear_attn.dt_bias",
    "ffn_gate_inp": "mlp.gate",
    "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
    "attn_output": "self_attn.o_proj",
    "output": "lm_head",
    "token_embd": "model.embed_tokens",
    "indexer.q_norm": "self_attn.indexer.q_layernorm",
    "indexer.k_norm": "self_attn.indexer.k_layernorm",
    "ple_key": "ple.key_proj",
    "ple_value": "ple.value_proj",
    "ple_conv1d": "ple.conv1d",
}
for a in ["q", "k", "v", "q_norm", "k_norm"]:
    names["attn_" + a] = "self_attn." + a + ("" if "norm" in a else "_proj")
for a in ["gate", "up", "down"]:
    names["ffn_" + a + "_shexp"] = "mlp.shared_expert." + a + "_proj"
for a in ["key", "query", "conv"]:
    names["ple_norm_" + a] = "ple.norm_" + a
for pre, dest in [
    ("hc_attn", "attn_hyper_connection"),
    ("hc_ffn", "mlp_hyper_connection"),
    ("output_hc", "model.hyper_connection_mixer"),
]:
    for s, d in [
        ("down", "input_mix_weight_down"),
        ("up", "input_mix_weight_up"),
        ("norm", "hc_norm"),
        ("inject", "block_inject_weight"),
    ]:
        names[pre + "_" + s] = dest + "." + d


def convert(args):
    sys.path.insert(0, str(args.strata / "terminal/tools"))
    from gguf_reader import GGUFFile

    f = GGUFFile(args.main)
    p = GGUFFile(args.ple)
    m = f.metadata
    if f.by_type().get("TQ2_T") != 144 or m["qwen4exp.block_count"] != 48:
        raise ValueError(f.by_type())
    tokenizer = json.loads((args.tokenizer / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"].copy()
    vocab.update({tok["content"]: tok["id"] for tok in tokenizer["added_tokens"]})
    tokens = m["tokenizer.ggml.tokens"]
    if (
        len(tokens) != 248320
        or len(vocab) < 248077
        or any(tokens[i] != k for k, i in vocab.items())
    ):
        raise ValueError("token ID mismatch")
    merges = [
        " ".join(v) if isinstance(v, list) else v for v in tokenizer["model"]["merges"]
    ]
    if merges != m["tokenizer.ggml.merges"]:
        raise ValueError("BPE merge mismatch")
    t = p.tensors[0]
    if len(p.tensors) != 1 or t.type_name != "Q8_0" or t.shape != [160, 320001536]:
        raise ValueError("wrong PLE")
    cfg = config(m)
    out = args.out
    out.mkdir(exist_ok=False)
    links = [args.main, args.ple]
    for file, label in zip(links, ["experts.gguf", "ple.gguf"]):
        (out / label).symlink_to(file.resolve(strict=True))
    lut = (
        (args.strata / "engine/third_party/ggml/ggml-common-tq.h")
        .read_text()
        .split("tq_lut_f16[4096] = {")[1]
        .split("}")[0]
    )
    code = np.array(
        [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", lut)], dtype="<u2"
    )
    if code.size != 4096:
        raise ValueError("codebook")
    code.tofile(out / "codebook.bin")
    signs = m["prism.hadamard.sign_values"]
    if (
        len(signs) != 3200
        or m["prism.hadamard.sign_widths"] != [640, 2560]
        or set(signs) != {-1, 1}
    ):
        raise ValueError("rotation")
    np.array(signs, dtype="f4").tofile(out / "signs.bin")
    offsets = [[None] * 3 for _ in range(48)]
    cfg["gyro"] = {"layers": offsets, "ple_offset": p.data_start + t.offset}
    header = {}
    with (out / "model.safetensors").open("wb") as fh:
        header_size = 262144
        fh.seek(8 + header_size)

        def write(name, a, dtype):
            start = fh.tell() - 8 - header_size
            if name in header:
                raise ValueError(name)
            if dtype == "BF16":
                b = a.astype("f4", copy=False).view("u4")
                a = ((b + 32767 + ((b >> 16) & 1)) >> 16).astype("u2")
            a.tofile(fh)
            header[name] = {
                "dtype": dtype,
                "shape": a.shape,
                "data_offsets": [start, fh.tell() - 8 - header_size],
            }

        for src, dst in [
            ("layer_multipliers", "layer_multipliers"),
            ("head_offsets", "ngram_heads_offsets"),
            ("head_vocab_sizes", "ngram_heads_vocab_sizes"),
        ]:
            write(
                "model.layers.1.ple.ple_embedding." + dst,
                np.array(m["qwen4exp.ple." + src], dtype="i8"),
                "I64",
            )
        parts = {}
        for t in f.tensors:
            key = t.name.removesuffix(".weight").removesuffix(".bias")
            prefix = ""
            if key.startswith("blk."):
                _, i, key = key.split(".", 2)
                prefix = f"model.layers.{i}."
            off = f.data_start + t.offset
            if key.endswith("_exps"):
                if t.type_id != 144 or t.name not in m["prism.hadamard.weight_names"]:
                    raise ValueError(t.name)
                expected = (
                    [640, 2560, 512] if key == "ffn_down_exps" else [2560, 640, 512]
                )
                if t.shape != expected:
                    raise ValueError(t.name)
                offsets[int(i)][
                    ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].index(key)
                ] = off
                continue
            if t.type_name == "Q8_0":
                buf = np.memmap(
                    args.main,
                    dtype="u1",
                    mode="r",
                    offset=off,
                    shape=(t.elements // 32, 34),
                )
                if not prefix and key in ("output", "token_embd"):
                    name = names[key] + ".weight"
                    start = fh.tell() - 8 - header_size
                    for j in range(0, len(buf), 131072):
                        v = buf[j : j + 131072]
                        w = v[:, 2:].view("i1").astype("f4") * v[:, :2].view("f2")
                        b = w.view("u4")
                        ((b + 32767 + ((b >> 16) & 1)) >> 16).astype("u2").tofile(fh)
                    header[name] = {
                        "dtype": "BF16",
                        "shape": t.shape[::-1],
                        "data_offsets": [start, fh.tell() - 8 - header_size],
                    }
                    continue
                a = (
                    buf[:, 2:].view("i1").astype("f4") * buf[:, :2].view("f2")
                ).reshape(t.shape[::-1])
            elif t.type_name == "F32":
                a = np.memmap(
                    args.main,
                    dtype="f4",
                    mode="r",
                    offset=off,
                    shape=tuple(t.shape[::-1]),
                )
            elif t.type_name == "BF16":
                a = (
                    np.memmap(
                        args.main,
                        dtype="u2",
                        mode="r",
                        offset=off,
                        shape=tuple(t.shape[::-1]),
                    ).astype("u4")
                    << 16
                ).view("f4")
            else:
                raise ValueError(t.name)
            if key.startswith("indexer.") and key.endswith("_proj"):
                parts[key] = a
                if len(parts) == 2:
                    write(
                        prefix + "self_attn.indexer.index_qk_proj.weight",
                        np.vstack([parts["indexer.q_proj"], parts["indexer.k_proj"]]),
                        "BF16",
                    )
                    parts.clear()
                continue
            if key in ("attn_gate", "ssm_alpha", "ssm_beta", "ssm_dt", "ssm_a"):
                a = restore_v(a)
            if key in ("attn_qkv", "ssm_conv1d"):
                a = np.concatenate([a[:4096], restore_v(a[4096:])])
            if key == "ssm_out":
                a = restore_v(a, 1)
            if key == "ssm_a":
                a = np.log(-a)
            if key in ("ssm_conv1d", "ple_conv1d"):
                a = a[..., None]
            if key == "ffn_gate_inp_shexp":
                a = a[None, :]
            if "norm" in key and key != "ssm_norm":
                a = a - 1
            name = (
                prefix + names[key] + ("" if key in ("ssm_a", "ssm_dt") else ".weight")
            )
            write(name, a, "BF16" if a.ndim == 2 else "F32")
        if parts or any(None in row for row in offsets):
            raise ValueError("incomplete Gyro-M checkpoint")
        h = json.dumps(header).encode()
        if len(h) > header_size:
            raise ValueError("header too large")
        fh.seek(0)
        fh.write(struct.pack("<Q", header_size) + h.ljust(header_size))

    for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]:
        if (args.tokenizer / name).exists():
            shutil.copyfile(args.tokenizer / name, out / name)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(len(header), "dense tensors")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("main", "ple", "strata", "tokenizer", "out"):
        ap.add_argument("--" + key, type=Path, required=True)
    convert(ap.parse_args())
