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
    """Greedy decoding. Finished answers leave the batch at once, so nobody waits for the longest one."""
    budget, cap = budget or (200000 if BIG else 60000), cap or (256 if BIG else 96)
    tok.padding_side = "left"
    ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts]
    stop = torch.tensor(sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}), device=dev)
    out, cut, t0, done, made = [""] * len(texts), [True] * len(texts), time.time(), 0, 0
    todo = batches([len(x) for x in ids], new, budget, cap)
    while todo:
        b = todo.pop(0)
        try:
            enc = tok.pad(dict(input_ids=[ids[i] for i in b]), return_tensors="pt").to(dev)
            att, x, cache = enc["attention_mask"], enc["input_ids"], None
            pos = (att.cumsum(-1) - 1).clamp(min=0); live = torch.arange(len(b), device=dev); hist = [[] for _ in b]; ended = set()
            for step in range(new):
                r = m(input_ids=x, attention_mask=att, position_ids=pos, past_key_values=cache, use_cache=True, logits_to_keep=1)
                cache = r.past_key_values; nxt = r.logits[:, -1].argmax(-1); fin = torch.isin(nxt, stop)
                for j, t, f in zip(live.tolist(), nxt.tolist(), fin.tolist()):
                    if j in ended: continue
                    if f: ended.add(j)
                    else: hist[j].append(t)
                if len(ended) == len(b): break
                pos = pos[:, -1:] + 1; att = torch.cat([att, att.new_ones(len(att), 1)], 1); x = nxt[:, None]
                if len(b) - len(ended) <= 0.85 * len(live):
                    k = torch.tensor([n for n, j in enumerate(live.tolist()) if j not in ended], device=dev)
                    cache.batch_select_indices(k); live, x, att, pos = live[k], x[k], att[k], pos[k]
        except torch.cuda.OutOfMemoryError:
            r = cache = None; torch.cuda.empty_cache(); assert len(b) > 1
            todo = [b[:len(b) // 2], b[len(b) // 2:]] + todo; continue
        r = cache = None
        for n, i in enumerate(b):
            out[i], cut[i] = tok.decode(hist[n], skip_special_tokens=True).strip("\n"), n not in ended; made += len(hist[n])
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
