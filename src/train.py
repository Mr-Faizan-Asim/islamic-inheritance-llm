"""Score the untuned model, fine-tune it with LoRA, score it again. One model on one GPU."""
import argparse, gc, random
from lm import *
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--name", required=True)
ap.add_argument("--mode", choices=["answer", "steps"], required=True)
ap.add_argument("--data", default="train.jsonl")
ap.add_argument("--init", default="", help="continue from this adapter")
ap.add_argument("--baseline", action="store_true", help="also score the untuned model")
ap.add_argument("--think", type=int, default=0, help="test questions for the untuned model in thinking mode")
ap.add_argument("--shots", type=int, default=300, help="test questions for the untuned model with worked examples")
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--micro_tokens", type=int, default=16384 if BIG else 4096, help="tokens per forward pass; larger batches are split")
ap.add_argument("--lr", type=float, default=2e-4)
ap.add_argument("--r", type=int, default=32)
ap.add_argument("--max_len", type=int, default=1536)
ap.add_argument("--evals", type=int, default=5, help="validation checks over the run")
ap.add_argument("--sets", default="test,dev,fresh")
ap.add_argument("--shuffled", action="store_true", help="also score the test set with the options in a new order")
ap.add_argument("--limit", type=int, default=0, help="smoke test: keep only this many rows")
a = ap.parse_args()

random.seed(42); torch.manual_seed(42)
steps = a.mode == "steps"
out = f"runs/{a.name}"; os.makedirs(out, exist_ok=True)
T0 = time.time()


def log(*x): print(f"[{a.name} {(time.time() - T0) / 60:6.1f}m]", *x, flush=True)


tok = tokenizer(a.model)
train, val = load_jsonl(a.data), load_jsonl("val.jsonl")
shots = [next(r for r in train if r["why"] and r["source"] == "calc" and w in r["question"])
         for w in ("النهائي الذي تقسم", "لكل صنف من الورثة من التركة", "كل فرد وارث بعد")]
sets = {s: load_jsonl(f"{s}.jsonl") for s in a.sets.split(",") if s}
if a.limit:
    train, val = train[:a.limit], val[:max(8, a.limit // 8)]
    sets = {k: v[:max(8, a.limit // 8)] for k, v in sets.items()}
res = dict(model=a.model, name=a.name, args=vars(a), scores={})
if cuda: res["gpu"], res["dtype"] = torch.cuda.get_device_name(0), str(dtype)


def shuffled(row, rnd):
    """Same question, options in a new order, so no letter can be favoured."""
    k = list(range(6)); rnd.shuffle(k)
    return dict(row, options=[row["options"][i] for i in k], label=LETTERS[k.index(LETTERS.index(row["label"]))])


def evaluate(m, tag, rows, how, shots=(), new=640):
    t = time.time()
    if how == "letter":
        preds = pick_letter(m, tok, [prompt(tok, r, False, shots) for r in rows]); reps = [""] * len(rows); cut = [False] * len(rows)
    else:
        reps, cut = generate(m, tok, [prompt(tok, r, True, shots, think=how == "think") for r in rows], new, log=log)
        preds = [read_answer(x.split("</think>")[-1]) for x in reps]
    s = score(rows, preds); s.update(minutes=round((time.time() - t) / 60, 1), cut_off=sum(cut))
    res["scores"][tag] = s
    save_jsonl(f"{out}/{tag}.jsonl", [dict(id=r["id"], label=r["label"], level=r["level"], pred=p, reply=x) for r, p, x in zip(rows, preds, reps)])
    json.dump(res, open(f"{out}/results.json", "w"), indent=2)
    log("SCORE", tag, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items() if k != "ci95"})


model = PeftModel.from_pretrained(base_model(a.model), a.init, is_trainable=True) if a.init else base_model(a.model)
if a.baseline:
    for s, rows in sets.items(): evaluate(model, f"base_direct_{s}", rows, "letter")
    few = random.Random(0).sample(sets["test"], min(a.shots, len(sets["test"])))
    evaluate(model, "base_shots_test", few, "steps", shots, new=640)
    sub = few[:a.think]
    if sub: evaluate(model, "base_think_test", sub, "think", new=3072)


def encode(row):
    p = tok(prompt(tok, row, steps), add_special_tokens=False)["input_ids"]
    y = tok(target(row, steps) + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return p + y, len(p)


enc_val = [e for e in map(encode, val) if len(e[0]) <= a.max_len]


def epoch_data(ep):
    """Fresh option order every epoch, then batches of similar length."""
    r = random.Random(1000 + ep)
    data = [e for e in (encode(shuffled(x, r)) for x in train) if len(e[0]) <= a.max_len]
    idx = list(range(len(data))); r.shuffle(idx); bs = []
    for s in range(0, len(idx), a.bs * 25):
        chunk = sorted(idx[s:s + a.bs * 25], key=lambda i: len(data[i][0]))
        bs += [[data[i] for i in chunk[j:j + a.bs]] for j in range(0, len(chunk), a.bs)]
    r.shuffle(bs)
    return bs


def micro(rows):
    parts, cur = [], []
    for e in sorted(rows, key=lambda e: len(e[0])):
        if cur and (len(cur) + 1) * len(e[0]) > a.micro_tokens: parts.append(cur); cur = []
        cur.append(e)
    return parts + [cur]


def loss_sum(m, batch):
    """Cross entropy on the reply only. The output layer runs on just those positions."""
    L = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); att = torch.zeros(len(batch), L, dtype=torch.long); lab = torch.full((len(batch), L), -100)
    for i, (x, n) in enumerate(batch):
        t = torch.tensor(x); ids[i, :len(x)] = t; att[i, :len(x)] = 1; lab[i, n:len(x)] = t[n:]
    ids, att, lab = ids.to(dev), att.to(dev), lab.to(dev)
    core = m.get_base_model()
    h = core.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state[:, :-1]
    y = lab[:, 1:]; keep = y != -100
    return F.cross_entropy(core.lm_head(h[keep]).float(), y[keep], reduction="sum"), int(keep.sum())


if not a.init:
    model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for mod in model.modules():                         # keep one 16-bit copy of each layer input, not a 32-bit extra
    if hasattr(mod, "cast_input_dtype_enabled"): mod.cast_input_dtype_enabled = False
params = [p for p in model.parameters() if p.requires_grad]
for p in params: p.data = p.data.float()
res["trainable_params"] = sum(p.numel() for p in params); res["total_params"] = sum(p.numel() for p in model.parameters()) - res["trainable_params"]
log(f"trainable {res['trainable_params']:,} of {res['total_params']:,}")

eps = [epoch_data(e) for e in range(math.ceil(a.epochs))]
total = max(1, int(len(eps[0]) * a.epochs)); warm = max(1, int(0.05 * total)); every = max(1, total // a.evals)
res["train_rows"], res["with_reasoning"] = len(train), sum(bool(r.get("why")) for r in train) if steps else 0
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.05 + 0.475 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
amp = lambda: torch.autocast("cuda", dtype=dtype, enabled=cuda)


@torch.no_grad()
def val_loss():
    model.eval()
    while True:
        try:
            t = n = 0
            for b in micro(enc_val):
                with amp(): l, k = loss_sum(model, b)
                t += l.item(); n += k
            break
        except torch.cuda.OutOfMemoryError:
            shrink()
    model.train(); return t / n


def shrink():
    """Free what can be freed and use smaller forward passes from here on. One row per pass is the floor."""
    gc.collect(); torch.cuda.empty_cache(); a.micro_tokens = int(a.micro_tokens * 0.8)
    log(f"out of memory, splitting to {a.micro_tokens} tokens"); assert a.micro_tokens >= 128


def probe():
    """Run the longest batch first, so an out-of-memory error shows up now and not an hour in."""
    longest = sorted((e for ep in eps for b in ep for e in b), key=lambda e: -len(e[0]))[:a.bs]
    try:
        for b in micro(longest):
            with amp(): l, k = loss_sum(model, b)
            (l / k * 1e-3).backward()
        return True
    except torch.cuda.OutOfMemoryError: return False


model.train()
if cuda: torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
while not probe():
    opt.zero_grad(set_to_none=True); gc.collect(); torch.cuda.empty_cache(); a.micro_tokens = int(a.micro_tokens * 0.75)
    log(f"longest batch did not fit, splitting to {a.micro_tokens} tokens"); assert a.micro_tokens >= 128
opt.zero_grad(set_to_none=True)
if cuda: log(f"longest batch fits at {a.micro_tokens} tokens, peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")

hist, best, step, seen, tt = [], float("inf"), 0, 0, time.time()
v = val_loss(); hist.append(dict(step=0, val=v)); log(f"step 0/{total} val {v:.4f}")
run_l = run_n = 0
for bl in eps:
    for rows in bl:
        if step >= total: break
        ntok = sum(len(x) - n for x, n in rows)
        while True:                                 # if memory runs out, split this batch further and do it again
            try:
                got = [0.0, 0, 0]
                for b in micro(rows):
                    with amp(): l, k = loss_sum(model, b)
                    scaler.scale(l / ntok).backward()
                    got[0] += l.item(); got[1] += k; got[2] += sum(len(x) for x, _ in b)
                break
            except torch.cuda.OutOfMemoryError:
                l = None; opt.zero_grad(set_to_none=True); shrink()
        run_l += got[0]; run_n += got[1]; seen += got[2]
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 25 == 0 or step == total:
            tr = run_l / max(run_n, 1); run_l = run_n = 0; hist.append(dict(step=step, train=tr)); assert math.isfinite(tr), "training loss is not finite"
            if step % 100 == 0 or step == total:
                el = time.time() - tt; log(f"step {step}/{total} train {tr:.4f} {seen / el:.0f} tok/s, about {el / step * (total - step) / 60:.0f} min left")
        if step % every == 0 or step == total:
            v = val_loss(); hist.append(dict(step=step, val=v)); log(f"step {step} val {v:.4f}")
            if v < best: best = v; res["best_step"] = step; model.save_pretrained(f"{out}/adapter")
res.update(best_val=best, train_minutes=round((time.time() - tt) / 60, 1), steps=total, tokens_seen=seen,
           peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2) if cuda else None)
json.dump(hist, open(f"{out}/history.json", "w")); tok.save_pretrained(f"{out}/adapter")

# Reload the best adapter from disk, so the scored model is exactly the saved one.
del model, opt, params; gc.collect()
if cuda: torch.cuda.empty_cache()
model = PeftModel.from_pretrained(base_model(a.model), f"{out}/adapter").merge_and_unload().eval()
for s, rows in sets.items(): evaluate(model, f"tuned_{s}", rows, "steps" if steps else "letter")
if a.shuffled and "test" in sets:
    r = random.Random(7); evaluate(model, "tuned_test_shuffled", [shuffled(x, r) for x in sets["test"]], "steps" if steps else "letter")
res["total_minutes"] = round((time.time() - T0) / 60, 1)
json.dump(res, open(f"{out}/results.json", "w"), indent=2); log("done")
