"""Second round of data. The tuned model reads the free-text fatwa questions the solver could not read and writes
its own reasoning. A text is kept only when the solver, given the heirs the model listed, writes the same steps and
the final letter is the official one."""
import argparse, random
from collections import Counter
from lm import *
from peft import PeftModel
from selfcheck import DROP, sound

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--adapter", required=True)
ap.add_argument("--calc", type=int, default=4000, help="calculator rows mixed in, so nothing is forgotten")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()


if __name__ == "__main__":
    tok = tokenizer(a.model); train = load_jsonl("train.jsonl")
    todo = [r for r in train if not r["why"]]
    if a.limit: todo = todo[:a.limit]
    m = PeftModel.from_pretrained(base_model(a.model), a.adapter).merge_and_unload().eval()
    start = "الورثة:"
    reps, _ = generate(m, tok, [prompt(tok, r, True) + start for r in todo], 512, log=lambda *x: print("[self-train]", *x, flush=True))
    c, kept = Counter(), {}
    for r, x in zip(todo, reps):
        x = start + (x if x.startswith(" ") else " " + x)
        right, good = read_answer(x) == r["label"], sound(x)
        c["right letter" if right else "wrong letter", "sound steps" if good else "unsound steps"] += 1
        if right and good: kept[r["id"]] = "\n".join(l for l in x.split("\n") if not l.startswith(DROP))
    for r in train:
        if r["id"] in kept: r["why"] = kept[r["id"]]
    calc = [r for r in train if r["source"] == "calc"]; fatwa = [r for r in train if r["source"] == "fatwa"]
    random.seed(1); rows = fatwa + random.sample(calc, min(a.calc, len(calc))); random.shuffle(rows)
    save_jsonl("train_round2.jsonl", rows)
    rep = dict(asked=len(todo), kept=len(kept), rows=len(rows), outcome={" / ".join(k): v for k, v in c.items()})
    json.dump(rep, open("selftrain_report.json", "w"), indent=2); print(json.dumps(rep, indent=2))
