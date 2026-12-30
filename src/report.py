"""Turn the saved answers into tables, checks and charts. Needs no GPU. Run it in the folder that holds runs/."""
import json, math, os, re
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, BLUE, GREY, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#b9bec6", "#f47230"
plt.rcParams.update({"font.size": 11, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False})
PUBLISHED = [("Published prompting baseline (Fanar)", 51.5), ("Published best (Gumball, tuned Qwen3-4B)", 97.2)]
SETS = [("test", "Official test"), ("dev", "Real fatwa questions"), ("fresh", "Larger families")]


def jsonl(p): return [json.loads(l) for l in open(p, encoding="utf-8")]


R = {n: json.load(open(f"runs/{n}/results.json")) for n in sorted(os.listdir("runs")) if os.path.exists(f"runs/{n}/results.json") and not n.startswith("smoke")}
P = lambda n, t: jsonl(f"runs/{n}/{t}.jsonl")
acc = lambda n, t: 100 * R[n]["scores"][t]["accuracy"] if n in R and t in R[n]["scores"] else None


def mcnemar(a, b):
    """Exact two-sided McNemar test on paired answers: (fixed, broken, log10 p)."""
    up = sum((not x) and y for x, y in zip(a, b)); down = sum(x and not y for x, y in zip(a, b)); n, k = up + down, min(up, down)
    if not n: return up, down, 0.0
    logs = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]; m = max(logs)
    return up, down, min(0.0, (m + math.log(sum(math.exp(l - m) for l in logs)) + math.log(2)) / math.log(10))


def kind(rid, q):
    from qias import read_calc
    g = read_calc(q); return g[1] if g else "other"


summary = dict(data=json.load(open("data_report.json")), runs={})
for n, r in R.items():
    s = {k: r.get(k) for k in ("model", "total_params", "trainable_params", "train_rows", "with_reasoning", "train_minutes", "peak_gpu_gb", "gpu", "best_val")}
    s["scores"] = {t: dict(accuracy=round(100 * v["accuracy"], 1), ci95=[round(100 * x, 1) for x in v["ci95"]], n=v["n"], cut_off=v["cut_off"], unreadable=v["unreadable"],
                           **{k: round(100 * v[k], 1) for k in ("Beginner", "Advanced") if k in v}) for t, v in r["scores"].items()}
    summary["runs"][n] = s

# Is the written reasoning itself right? Compare every line with the solver's own working.
if os.path.exists("test.jsonl"):
    from qias import read_calc, reason
    from faraid import parse_heirs, solve
    from workings import trace
    from selfcheck import same_steps
    Q = {s: jsonl(f"{s}.jsonl") for s, _ in SETS if os.path.exists(f"{s}.jsonl")}
    for n in R:
        for t, _ in SETS:
            if not n.startswith("steps") or f"tuned_{t}" not in R[n]["scores"] or t == "dev": continue
            rows = P(n, f"tuned_{t}"); c = defaultdict(int)
            for q, p in zip(Q[t], rows): c[("right" if p["pred"] == p["label"] else "wrong") + (" answer, sound steps" if same_steps(q["question"], p["reply"]) else " answer, faulty steps")] += 1
            summary["runs"][n].setdefault("steps_check", {})[t] = dict(c)
    by = defaultdict(lambda: defaultdict(list))
    for n in R:
        if "tuned_test" in R[n]["scores"]:
            for q, p in zip(Q["test"], P(n, "tuned_test")): by[kind(q["id"], q["question"])][n].append(p["pred"] == p["label"])
    summary["by_question_type"] = {k: dict(n=len(next(iter(v.values()))), **{n: round(100 * sum(x) / len(x), 1) for n, x in v.items()}) for k, v in by.items()}

best = "steps2-1.7B" if "steps2-1.7B" in R else "steps-1.7B"
both = "tuned_test" in R.get("answer-1.7B", {}).get("scores", {}) and best in R
if both:
    for t in ("test", "dev", "fresh"):
        a, b = ([p["pred"] == p["label"] for p in P(n, f"tuned_{t}")] for n in ("answer-1.7B", "steps-1.7B"))
        u, d, lp = mcnemar(a, b); summary.setdefault("reasoning_vs_answer_only", {})[t] = dict(fixed=u, broken=d, log10_p=round(lp, 1))
json.dump(summary, open("summary.json", "w"), indent=2)
print(json.dumps(summary, indent=1))

# Chart 1: official test, every setup
shots = "1.7B untuned, 3 worked examples"
bars = [("1.7B untuned, answers directly", acc("answer-1.7B", "base_direct_test"), GREY),
        (shots, acc("answer-1.7B", "base_shots_test"), GREY),
        ("0.6B tuned on answers only", acc("answer-0.6B", "tuned_test"), GREY),
        ("1.7B tuned on answers only", acc("answer-1.7B", "tuned_test"), GREY),
        ("0.6B tuned on checked reasoning", acc("steps-0.6B", "tuned_test"), BLUE),
        ("1.7B tuned on checked reasoning", acc("steps-1.7B", "tuned_test"), BLUE),
        ("1.7B after the second round", acc("steps2-1.7B", "tuned_test"), BLUE)]
bars = [b for b in bars if b[1] is not None]
fig, ax = plt.subplots(figsize=(9, .5 * len(bars) + 1.5)); ys = range(len(bars))[::-1]
for y, (l, v, c) in zip(ys, bars):
    ax.barh(y, v, .62, color=c, zorder=2); ax.text(v + 1, y, f"{v:.1f}%", va="center", color=INK, fontweight="bold" if c == BLUE else None, zorder=4, bbox=dict(fc="white", ec="none", pad=1))
for l, v in PUBLISHED: ax.plot([v, v], [-.6, len(bars) - .5], color=INK2, lw=1, ls=(0, (4, 3)), zorder=1); ax.text(v, len(bars) - .4, f"{l.split(' (')[0]} {v}%", ha="center" if v < 90 else "right", va="bottom", fontsize=9.5, color=INK2)
ax.set_yticks(list(ys), [b[0] for b in bars]); ax.set_xlim(0, 108); ax.set_ylim(-.6, len(bars) - .1); ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
ax.tick_params(length=0); ax.spines["bottom"].set_visible(False)
fig.suptitle("Correct answers on the official 1,000-question inheritance test", x=.02, ha="left", fontsize=13, fontweight="bold")
fig.tight_layout(rect=(0, 0, 1, 1.02)); fig.savefig("accuracy.png", dpi=160, facecolor="white"); plt.close(fig)

# Chart 2: does it carry over to other questions?
ser = [("Tuned on answers only", "answer-1.7B", ORANGE), ("Tuned on checked reasoning", "steps-1.7B", BLUE)]
if both:
    fig, ax = plt.subplots(figsize=(8.5, 4.4)); w = .34
    for j, (l, n, c) in enumerate(ser):
        for i, (t, _) in enumerate(SETS):
            v = acc(n, f"tuned_{t}"); x = i + (j - .5) * (w + .02)
            ax.bar(x, v, w, color=c, label=l if i == 0 else None, zorder=2); ax.text(x, v + 2.2, f"{v:.1f}%", ha="center", color=INK, zorder=3, bbox=dict(fc="white", ec="none", pad=.3))
    ax.set_xticks(range(3), [f"{l}\n{R['steps-1.7B']['scores'][f'tuned_{t}']['n']:,} questions" for t, l in SETS]); ax.set_ylim(0, 112); ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, lw=.8, zorder=0); ax.tick_params(length=0)
    fig.suptitle("The same 1.7B model, tuned two ways", x=.02, ha="left", fontsize=13, fontweight="bold"); fig.legend(loc="upper left", bbox_to_anchor=(.01, .93), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .88)); fig.savefig("transfer.png", dpi=160, facecolor="white"); plt.close(fig)

# Chart 3: loss curves of the reasoning runs
names = [n for n in ("steps-0.6B", "steps-1.7B") if n in R]
if names:
    fig, axs = plt.subplots(1, len(names), figsize=(4.8 * len(names), 3.8), sharey=True, squeeze=False)
    for ax, n in zip(axs[0], names):
        h = json.load(open(f"runs/{n}/history.json"))
        ax.plot(*zip(*[(x["step"], x["train"]) for x in h if "train" in x]), color=BLUE, lw=2, label="Training")
        ax.plot(*zip(*[(x["step"], x["val"]) for x in h if "val" in x]), color=ORANGE, lw=2, marker="o", ms=5, label="Validation")
        ax.set_yscale("log"); ax.set_title(n.replace("steps-", "Qwen3 "), loc="left", fontsize=11); ax.set_xlabel("Optimiser step"); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0)
    axs[0][0].set_ylabel("Loss per reply token (log scale)")
    fig.suptitle("Training and validation loss, tuned on checked reasoning", x=.02, ha="left", fontsize=13, fontweight="bold"); fig.legend(*axs[0][0].get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.01, .93), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .87)); fig.savefig("loss.png", dpi=160, facecolor="white")
