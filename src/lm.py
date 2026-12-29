"""Model loading, prompting, generation and scoring."""
import json, math, os, time
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from qias import LETTERS, SYSTEM, user_text, read_answer

cuda = torch.cuda.is_available()
dev = "cuda" if cuda else "cpu"
bf16 = cuda and torch.cuda.is_bf16_supported(including_emulation=False)
dtype = torch.bfloat16 if bf16 else torch.float16 if cuda else torch.float32
BIG = cuda and torch.cuda.get_device_properties(0).total_memory > 30e9     # A100 class: larger batches
ANSWER = "الجواب:"


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def save_jsonl(p, rows):
    with open(p, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def tokenizer(name):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token_id is None: tok.pad_token = tok.eos_token
    return tok


def base_model(name):
    try: m = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation="sdpa")
    except TypeError: m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa")
    return m.to(dev).eval()


def prompt(tok, row, steps, shots=(), think=False):
    msg = [dict(role="system", content=SYSTEM)]
    for s in shots:
        msg += [dict(role="user", content=user_text(s, steps)), dict(role="assistant", content=target(s, steps))]
    msg.append(dict(role="user", content=user_text(row, steps)))
    return tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=think)


def target(row, steps):
    """What the model is trained to write."""
    end = f"{ANSWER} {row['label']}"
    if not steps or not row.get("why"): return end
    return f"{row['why']}\nالمطلوب: {row['options'][LETTERS.index(row['label'])]}\n{end}"


def batches(lengths, new, budget, cap):
    """Group prompts of similar length, longest first, inside a token budget."""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i]); out, cur = [], []
    for i in order:
        L = lengths[cur[0]] if cur else lengths[i]
        if cur and ((len(cur) + 1) * (L + new) > budget or len(cur) >= cap):
            out.append(cur); cur = []
        cur.append(i)
    return out + [cur] if cur else out


@torch.no_grad()
def generate(m, tok, texts, new=640, budget=None, cap=None, log=print):
    budget, cap = budget or (200000 if BIG else 60000), cap or (256 if BIG else 96)
    tok.padding_side = "left"
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    out, cut, t0, done, made = [""] * len(texts), [False] * len(texts), time.time(), 0, 0
    todo = batches([len(x) for x in ids], new, budget, cap)
    while todo:
        b = todo.pop(0)
        enc = tok.pad(dict(input_ids=[ids[i] for i in b]), return_tensors="pt").to(dev)
        try:
            g = m.generate(**enc, max_new_tokens=new, do_sample=False, temperature=None, top_p=None, top_k=None,
                           eos_token_id=stop, pad_token_id=tok.pad_token_id)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); assert len(b) > 1
            todo = [b[:len(b) // 2], b[len(b) // 2:]] + todo; continue
        g = g[:, enc["input_ids"].shape[1]:]
        for i, row in zip(b, g):
            hit = [k for k, t in enumerate(row.tolist()) if t in stop]
            cut[i] = not hit; made += hit[0] if hit else len(row)
            out[i] = tok.decode(row, skip_special_tokens=True).strip("\n")
        done += len(b); log(f"generated {done}/{len(texts)}, {made / (time.time() - t0):.0f} tokens/s")
    return out, cut


@torch.no_grad()
def pick_letter(m, tok, texts, budget=16000):
    """Most likely letter right after 'الجواب:'. No text is generated."""
    tok.padding_side = "left"
    ids = [tok(t + ANSWER, add_special_tokens=False)["input_ids"] for t in texts]
    cand = [tok(" " + l, add_special_tokens=False)["input_ids"] for l in LETTERS]
    assert all(len(c) == 1 for c in cand); cand = [c[0] for c in cand]
    out = [None] * len(texts)
    for b in batches([len(x) for x in ids], 0, budget, 64):
        enc = tok.pad(dict(input_ids=[ids[i] for i in b]), return_tensors="pt").to(dev)
        z = m(**enc, logits_to_keep=1).logits[:, -1, cand].float()
        for i, k in zip(b, z.argmax(-1).tolist()): out[i] = LETTERS[k]
    return out


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(c - h) / d, (c + h) / d]


def score(rows, preds):
    ok = [p == r["label"] for r, p in zip(rows, preds)]
    s = dict(n=len(rows), correct=sum(ok), accuracy=sum(ok) / len(ok), ci95=wilson(sum(ok), len(ok)))
    for lv in sorted({r["level"] for r in rows}):
        k = [o for o, r in zip(ok, rows) if r["level"] == lv]; s[lv] = sum(k) / len(k)
    s["unreadable"] = sum(p is None for p in preds)
    return s
