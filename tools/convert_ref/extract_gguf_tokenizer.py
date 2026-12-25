#!/usr/bin/env python3
"""Extract tokenizer.json and tokenizer_config.json from a NemoChonk GGUF v3 file.

Usage:
  python3 tools/convert_ref/extract_gguf_tokenizer.py --gguf model.gguf --out-dir tok_dir
"""
import argparse
import json
import os
import struct


def read_str(buf, p):
    n, = struct.unpack_from("<Q", buf, p)
    p += 8
    return buf[p : p + n].decode("utf-8"), p + n


def read_val(buf, t, p):
    if t == 0:
        return struct.unpack_from("<B", buf, p)[0], p + 1
    if t == 1:
        return struct.unpack_from("<b", buf, p)[0], p + 1
    if t == 2:
        return struct.unpack_from("<H", buf, p)[0], p + 2
    if t == 3:
        return struct.unpack_from("<h", buf, p)[0], p + 2
    if t == 4:
        return struct.unpack_from("<I", buf, p)[0], p + 4
    if t == 5:
        return struct.unpack_from("<i", buf, p)[0], p + 4
    if t == 6:
        return struct.unpack_from("<f", buf, p)[0], p + 4
    if t == 7:
        return bool(struct.unpack_from("<B", buf, p)[0]), p + 1
    if t == 8:
        return read_str(buf, p)
    if t == 9:
        et, ln = struct.unpack_from("<IQ", buf, p)
        p += 12
        out = []
        for _ in range(ln):
            v, p = read_val(buf, et, p)
            out.append(v)
        return out, p
    if t == 10:
        return struct.unpack_from("<Q", buf, p)[0], p + 8
    if t == 11:
        return struct.unpack_from("<q", buf, p)[0], p + 8
    if t == 12:
        return struct.unpack_from("<d", buf, p)[0], p + 8
    raise ValueError(f"Unknown GGUF type {t}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Read header (first 64 MiB is plenty for any GGUF KV section)
    with open(args.gguf, "rb") as f:
        buf = f.read(64 * 1024 * 1024)
    magic, ver, n_tensors, n_kv = struct.unpack_from("<4sIQQ", buf, 0)
    assert magic == b"GGUF" and ver == 3, (magic, ver)
    pos = 24
    kv = {}
    for _ in range(n_kv):
        k, pos = read_str(buf, pos)
        t, = struct.unpack_from("<I", buf, pos)
        pos += 4
        v, pos = read_val(buf, t, pos)
        if k.startswith("tokenizer."):
            kv[k] = v

    tokens = kv["tokenizer.ggml.tokens"]
    merges = kv.get("tokenizer.ggml.merges", [])
    token_types = kv.get("tokenizer.ggml.token_type", [1] * len(tokens))
    vocab = {tok: i for i, tok in enumerate(tokens)}

    added_tokens = []
    for i, (tok, tt) in enumerate(zip(tokens, token_types)):
        if tt in (3, 4):  # CONTROL / USER_DEFINED
            added_tokens.append({
                "id": i,
                "content": tok,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": (tt == 3),
            })

    tekken_regex = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
        r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added_tokens,
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {"Regex": tekken_regex},
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": True,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": True,
            "trim_offsets": True,
            "use_regex": True,
        },
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": tokens[kv.get("tokenizer.ggml.unknown_token_id", 0)],
            "continuing_subword_prefix": None,
            "end_of_word_suffix": None,
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    tok_cfg = {
        "bos_token": tokens[kv.get("tokenizer.ggml.bos_token_id", 1)],
        "eos_token": tokens[kv.get("tokenizer.ggml.eos_token_id", 2)],
        "unk_token": tokens[kv.get("tokenizer.ggml.unknown_token_id", 0)],
        "pad_token": tokens[kv.get("tokenizer.ggml.padding_token_id", 11)],
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    with open(os.path.join(args.out_dir, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tok_json, f, ensure_ascii=False)
    with open(os.path.join(args.out_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(tok_cfg, f, indent=2, ensure_ascii=False)
    print(f"Extracted {len(tokens)} tokens, {len(merges)} merges, {len(added_tokens)} added tokens -> {args.out_dir}")


if __name__ == "__main__":
    main()
