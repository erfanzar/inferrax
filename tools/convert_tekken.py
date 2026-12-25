#!/usr/bin/env python3
"""Convert tekken.json (mistral-common tiktoken byte-BPE) to an HF tokenizer.json
that inferrax (tokenizers crate 0.23.2) can load, byte-exact with tiktoken.

Design (verified against crate source):
- pre_tokenizer = Sequence[ Split(tekken pattern, Isolated), ByteLevel(use_regex=false) ]
  -> tekken's own pre-tokenizer regex splits first; ByteLevel then maps every
     char's UTF-8 bytes to GPT-2 bytes_to_unicode chars (so the BPE model sees bytes).
- BPE model vocab keys = bytes_to_unicode-mapped token bytes; ids = rank + 1000
  (regular tokens), specials occupy ids 0..999 via added_tokens.
- merges = every valid split (a,b) of every token, both parts in vocab, sorted by
  product rank (rank = priority, matching tiktoken's mergeable_ranks semantics).
- decoder = ByteLevel (maps byte-chars back to utf-8).
"""
import json
import base64
import sys

tekken_path = sys.argv[1] if len(sys.argv) > 1 else "tekken.json"
out_path = sys.argv[2] if len(sys.argv) > 2 else "tokenizer.json"

d = json.load(open(tekken_path))
vocab = d["vocab"]                # 261,144 entries {rank, token_bytes, token_str}
specials = d["special_tokens"]    # 1000 entries, ranks 0..999
pattern = d["config"]["pattern"]
N_SPECIAL = len(specials)         # 1000

# --- GPT-2 bytes_to_unicode (identical to tokenizers crate's bytes_char()) ---
bs = list(range(33, 127)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
cs = bs[:]
n = 0
for b in range(256):
    if b not in bs:
        bs.append(b)
        cs.append(256 + n)
        n += 1
B2U = {b: chr(c) for b, c in zip(bs, cs)}


def mapped(tb: bytes) -> str:
    return "".join(B2U[b] for b in tb)


# --- model vocab: mapped token bytes -> id (rank + N_SPECIAL) ---
vout = {}
for e in vocab:
    tb = base64.b64decode(e["token_bytes"])
    vout[mapped(tb)] = e["rank"] + N_SPECIAL

# --- merges: all valid splits (a, b both vocab keys) per token, by product rank ---
merges = []
for e in vocab:
    r = e["rank"]
    if r < 256:  # single bytes are base symbols, never merge products
        continue
    tb = base64.b64decode(e["token_bytes"])
    s = mapped(tb)
    for i in range(1, len(s)):
        a, b = s[:i], s[i:]
        if a in vout and b in vout:
            merges.append((r, a, b))
merges.sort(key=lambda p: p[0])
merge_strs = [f"{a} {b}" for _, a, b in merges]

# --- added_tokens: the 1000 special tokens (ids 0..999) ---
added = [{
    "id": e["rank"],
    "content": e["token_str"],
    "single_word": False,
    "lstrip": False,
    "rstrip": False,
    "normalized": False,
    "special": True,
} for e in specials]

spec = {
    "version": "1.0",
    "truncation": None,
    "padding": None,
    "added_tokens": added,
    "normalizer": None,
    "pre_tokenizer": {
        "type": "Sequence",
        "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        ],
    },
    "post_processor": None,
    "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False},
    "model": {
        "type": "BPE",
        "dropout": None,
        "unk_token": None,
        "continuing_subword_prefix": None,
        "end_of_word_suffix": None,
        "fuse_unk": False,
        "vocab": vout,
        "merges": merge_strs,
    },
}

with open(out_path, "w") as f:
    json.dump(spec, f, ensure_ascii=False, separators=(",", ":"))
import os
print(f"vocab={len(vout)} merges={len(merge_strs)} added={len(added)} "
      f"size={os.path.getsize(out_path)/1e6:.1f}MB -> {out_path}")