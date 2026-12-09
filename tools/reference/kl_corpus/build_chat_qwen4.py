"""tools/reference/kl_corpus/build_chat_qwen4.py

Builds the held-out KL corpus of the Qwen4-35B-A3B (qwen4_moe) GSQ+RCO track (docs/qwen4moe-gsq-rco.md, G0).
Tokenized with the checkpoint's own tokenizer (OpenUncensored/Qwen4-35B-A3B-Uncensored/tokenizer-compat, `tokenizers`
canonical mode). It writes two files:

  chat_qwen4.json    The twelve conversations of build_chat_lfm2.py, rendered with the Qwen4 chat template. Every assistant
                     turn thinks: the generation prompt is `<|im_start|>assistant\\n<think>`. Each turn's scored span is
                     `{thought}</think>{answer}<|im_end|>`; for a tool turn it ends in the tool call instead of the answer.
  tokens_qwen4.json  Raw segments from the english / python / cpp / thai text files in this directory, 1024 tokens each,
                     with no BOS.

The conversations are the same ones as build_chat_q35.py, so the provenance and the disjointness check are the same
too. Run it on the CPU:

    D:\\venvs\\r4dx-qwen4-ref\\Scripts\\python.exe -I tools\\reference\\kl_corpus\\build_chat_qwen4.py
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("HIP_VISIBLE_DEVICES", "-1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import build_chat_lfm2 as L  # noqa: E402
from build_chat_q35 import template_messages, token_ids_sha256  # noqa: E402
from common import RefTokenizer  # noqa: E402

MODEL_DIR = Path(os.environ.get("R4DX_QWEN4_TOKENIZER",
                                r"E:\models\OpenUncensored\Qwen4-35B-A3B-Uncensored\tokenizer-compat"))
GEN_PROMPT_TAIL = "<|im_start|>assistant\n<think>"
IM_END = "<|im_end|>"


def build_chat_segment(tok: RefTokenizer, conv: dict) -> dict:
    msgs, tools = template_messages(conv), conv["tools"]
    kw = {"tools": tools} if tools else {}
    text = tok.render_chat(msgs, **kw)
    ref_ids = tok.hf.apply_chat_template(msgs, tokenize=True, **kw)
    if not isinstance(ref_ids, list):
        ref_ids = list(ref_ids["input_ids"])
    spans = [(m.start(1), m.end()) for m in re.finditer(r"<\|im_start\|>assistant\n<think>(.*?<\|im_end\|>)", text, re.S)]
    n_asst = sum(1 for m in msgs if m["role"] == "assistant")
    assert len(spans) == n_asst, f"{conv['name']}: {len(spans)} assistant spans for {n_asst} assistant messages"
    pieces, cur = [], 0
    for a, b in spans:
        pieces += [(text[cur:a], 0), (text[a:b], 1)]
        cur = b
    pieces.append((text[cur:], 0))
    ids, mask = [], []
    for t, sc in pieces:
        if not t:
            continue
        p = tok.encode(t)
        ids += p
        mask += [sc] * len(p)
    joint = tok.encode(text)
    assert ids == joint, f"{conv['name']}: piecewise tokenization differs from the joint tokenization"
    assert joint == list(ref_ids), f"{conv['name']}: ids differ from apply_chat_template(tokenize=True)"
    first_asst = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    gen_prompt = tok.render_chat(msgs[:first_asst], add_generation_prompt=True, **kw)
    assert gen_prompt.endswith(GEN_PROMPT_TAIL) and text.startswith(gen_prompt), f"{conv['name']}: prompt != generation prompt"
    im_end_id = tok.encode(IM_END)[0]
    last_scored = max(i for i, m in enumerate(mask) if m)
    assert ids[last_scored] == im_end_id and mask[last_scored + 1:] in ([], [0])
    first_scored = mask.index(1)
    return {"name": conv["name"], "group": conv["group"], "tools": bool(tools), "n_assistant_turns": n_asst,
            "token_ids": ids, "score_mask": mask, "prompt_len": first_scored, "scored_tokens": sum(mask),
            "joint_tokenization_equals_concat": True, "text": text}


def main() -> int:
    tok = RefTokenizer(MODEL_DIR, "canonical")
    convs = L.conversations()
    problems = L.check_disjoint(convs)
    if problems:
        print("\n".join(problems))
        raise SystemExit("corpus is not disjoint from the calibration/raw corpora")
    segs = []
    for c in convs:
        s = build_chat_segment(tok, c)
        segs.append(s)
        print(f"{s['name']:15s} group={s['group']:8s} turns={s['n_assistant_turns']} prompt={s['prompt_len']:4d} "
              f"scored={s['scored_tokens']:4d} total={len(s['token_ids']):4d}")
    prov = tok.provenance()
    doc = {
        "format": "r4dx-kl-chat-v1", "tokenizer": tok.describe(), "tokenizer_arch": "qwen4_moe", "tokenizer_mode": "canonical",
        "tokenizer_provenance": prov, "add_bos": False, "chat_template": True,
        "score_mask_semantics":
            "score_mask[i]=1 for model-turn tokens: for every assistant turn, the thought, </think>, the answer or the tool "
            "call, and the closing <|im_end|> (the generation prompt ends after <think>, which is NOT scored). Row i of a "
            "logprob file predicts token i+1, so row i is scored when score_mask[i+1]=1.",
        "provenance": "The same twelve conversations as chat_lfm2.json / chat_q35moe.json, re-rendered with the Qwen4-35B-A3B "
                      "chat template. Disjoint from tools/quant2/corpus_v2_prompts.json and kl_corpus/*.txt.",
        "gate_groups": "english, thai, python+cpp (reported as code), tool, and chat-ALL",
        "segments": segs,
    }
    out = HERE / "chat_qwen4.json"
    out.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({sum(len(s['token_ids']) for s in segs)} tokens, {sum(s['scored_tokens'] for s in segs)} scored)")

    txt = {p.stem: p.read_text(encoding="utf-8") for p in sorted(HERE.glob("*.txt"))}
    raw_doc = {"tokenizer": tok.describe(), "tokenizer_mode": "canonical", "tokenizer_arch": "qwen4_moe",
               "tokenizer_provenance": prov, "add_special_tokens": False, "chat_template": False, "max_tokens": 1024}
    raw = []
    for name, text in sorted(txt.items()):
        ids = tok.encode(text)[:1024]
        raw.append({"name": name, "token_ids": [int(i) for i in ids]})
        print(f"{name:20s} {len(ids):6d} tokens (sha256 {token_ids_sha256(ids)[:16]}...)")
    (HERE / "tokens_qwen4.json").write_text(json.dumps({**raw_doc, "segments": raw}, indent=1), encoding="utf-8")
    print("wrote tokens_qwen4.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
