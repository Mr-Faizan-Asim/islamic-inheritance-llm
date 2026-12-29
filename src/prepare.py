"""Build the training, validation and test files from the QIAS 2025 questions."""
import argparse, json, random
from collections import Counter
from qias import *

ap = argparse.ArgumentParser()
ap.add_argument("--qias", default="qias/data", help="data folder of github.com/bouchekif/inheritance_evaluation")
ap.add_argument("--fresh", type=int, default=300)
a = ap.parse_args()
random.seed(42)


def dump(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")


def fresh_cases(n, seen):
    """New, larger families: 6 to 9 people in a class, while the training questions stop at 5."""
    pool = [x for x in ORDER_POOL]
    out = []
    while len(out) < n:
        k = random.randint(3, 7)
        c = {x: 1 for x in random.sample(pool, k)}
        if H in c and W in c: continue
        many = [x for x in c if x not in SINGLE]
        if not many: continue
        for x in many: c[x] = random.choice([1, 2, 3, 6, 7, 8, 9])
        if not any(v > 5 for v in c.values()): continue
        try: r = solve(c)
        except Unsupported: continue
        if r["kind"] != "adil" or r["final"] > 5000 or frozenset(c.items()) in seen: continue
        seen.add(frozenset(c.items()))
        order = list(c); random.shuffle(order)
        txt = " و ".join(f"{x} ({c[x]})" if c[x] > 1 else x for x in order)
        dead = "ماتت وتركت" if H in c else "مات وترك"
        x = random.choice([y for y in r["person"] if r["person"][y]])
        if random.random() < 0.5:
            q, gold = f"{dead}: {txt} كم إجمالي عدد الأسهم النهائي الذي تقسم عليه التركة بعد التصحيح؟", r["final"]
        else:
            each = "لكل " if c[x] > 1 else ""
            q, gold = f"{dead}: {txt}، كم عدد الأسهم بعد التصحيح التي يحصل عليها {each}{x}؟", r["person"][x]
        near = {r["base"], r["final"], gold * 2, gold + 1, gold + 3, gold + 4, gold + 5, gold * 4, gold + 2, gold * 3, max(1, gold - 1), *r["person"].values()} - {gold, 0}
        opts = random.sample(sorted(near), 5) + [gold]; random.shuffle(opts)
        row = dict(id=f"fresh_{len(out)}", question=q, options=[f"{v} سهم" for v in opts], label=LETTERS[opts.index(gold)], level="Fresh")
        if reason(row)[0]: out.append(row)
    return out


SINGLE = {H, F, FF, FFF, M, *GRANNIES}
ORDER_POOL = sorted(KNOWN - {"ابن عم الأب لأب"})

calc, fatwa, dev, test = (load(a.qias, s) for s in ("train_calc", "train_fatwa", "dev", "test"))
report = dict(raw=dict(train_calc=len(calc), train_fatwa=len(fatwa), dev=len(dev), test=len(test)))

# Many dev questions ask about a fatwa that also appears in training. Those training rows are dropped.
dev_cases = {case_id(r["id"]) for r in dev}
n = len(fatwa); fatwa = [r for r in fatwa if case_id(r["id"]) not in dev_cases]
report["fatwa_dropped_same_case_as_dev"] = n - len(fatwa)
seen_q = {r["question"] for r in dev + test}
n = len(fatwa); fatwa = [r for r in fatwa if r["question"] not in seen_q]
report["fatwa_dropped_same_question"] = n - len(fatwa)
key = lambda r: frozenset(read_calc(r["question"])[0].items())
train_keys, test_keys = {key(r) for r in calc}, {key(r) for r in test}
report["test_cases_also_in_training"] = len(train_keys & test_keys)

for name, rows in (("calc", calc), ("fatwa", fatwa)):
    c = Counter()
    for r in rows:
        r["why"], w = reason(r); r["source"] = name; c["verified" if r["why"] else w] += 1
    report[f"reasoning_{name}"] = dict(c)
c = Counter(reason(r)[0] is not None for r in test); report["solver_alone_on_test"] = c[True] / len(test)

# Calculator rows the solver cannot confirm are left out of both training runs.
calc = [r for r in calc if r["why"]]
cases = sorted({case_id(r["id"]) for r in calc}); random.shuffle(cases); held = set(cases[:70])
val = [r for r in calc if case_id(r["id"]) in held][:300]
fc = sorted({case_id(r["id"]) for r in fatwa}); random.shuffle(fc); hf = set(fc[:40])
val += [r for r in fatwa if case_id(r["id"]) in hf][:100]
train = [r for r in calc if case_id(r["id"]) not in held] + [r for r in fatwa if case_id(r["id"]) not in hf]
random.shuffle(train)
fresh = fresh_cases(a.fresh, train_keys | test_keys)
report.update(train=len(train), train_with_reasoning=sum(bool(r["why"]) for r in train), val=len(val), fresh=len(fresh))
for p, rows in (("train", train), ("val", val), ("dev", dev), ("test", test), ("fresh", fresh)): dump(f"{p}.jsonl", rows)
json.dump(report, open("data_report.json", "w"), indent=2)
print(json.dumps(report, indent=2))
