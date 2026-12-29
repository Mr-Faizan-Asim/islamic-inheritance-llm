"""Write a solved case as a short, fixed-order reasoning trace in Arabic."""
from faraid import *

FRAC = {Fr(1, 2): "النصف", Fr(1, 4): "الربع", Fr(1, 8): "الثمن", Fr(2, 3): "الثلثان", Fr(1, 3): "الثلث", Fr(1, 6): "السدس"}
ORDER = [H, W, S, D, SS, SD, SSS, SSD, F, FF, FFF, M, MM, MF, MMM, MMF, MFF, UB, UZ, FB, FZ, PB, PZ, *FAR]
FEM = {W, D, SD, SSD, M, *GRANNIES, FZ, PZ, UZ}


def nm(c, x):
    return x if c[x] == 1 else f"{x} ({c[x]})"


def label(c, xs):
    return " و ".join(nm(c, x) for x in xs)


def blocker(c, r, x):
    """Name what shuts heir x out."""
    first = lambda *k: next((y for y in k if c.get(y)), None)
    gf = first(FF, FFF)
    if x in (FF, FFF): return first(F, FF)
    if x == MFF and not c.get(M) and first(F, FF): return first(F, FF)
    if x in (MF, MMF) and not c.get(M) and c.get(F): return F
    if x in GRANNIES: return M if c.get(M) else first(MM, MF)
    if x in (SS, SD): b = first(S)
    elif x in (SSS, SSD): b = first(S, SS)
    if x in (SS, SD, SSS, SSD): return b or "استكمال البنات الثلثين"
    male = first(S, SS, SSS)
    if x in (UB, UZ): return male or first(D, SD, SSD, F) or gf
    if male or c.get(F): return male or F
    if x in (PB, PZ):
        if c.get(FB): return FB
        if c.get(FZ) and x == PZ and c[FZ] >= 2 and not first(D, SD, SSD): return "استكمال الشقيقات الثلثين"
        return FZ
    if gf: return gf
    if first(FB, PB): return first(FB, PB)
    if first(D, SD, SSD) and first(FZ, PZ): return first(FZ, PZ)
    return next(y for y in FAR if c.get(y))


def why(c, r, x):
    first = lambda *k: next((y for y in k if c.get(y)), None)
    desc, male = first(S, SS, SSS, D, SD, SSD), first(S, SS, SSS)
    sibs = sum(c.get(y, 0) for y in (FB, FZ, PB, PZ, UB, UZ))
    if x in (H, W): return "لوجود فرع وارث" if desc else "لعدم الفرع الوارث"
    if x in (F, FF, FFF):
        if r.get("jadd"): return "الأفضل للجد"
        return "لوجود فرع وارث ذكر" if male else "مع الباقي لوجود فرع وارث أنثى"
    if x == M:
        if desc: return "لوجود فرع وارث"
        if sibs >= 2: return "لوجود جمع من الإخوة"
        return "ثلث الباقي مع الأب وأحد الزوجين" if r["fixed"][M] not in (Fr(1, 3),) else "لعدم الفرع وجمع الإخوة"
    if x in GRANNIES: return "لعدم الأم"
    if r["fixed"].get(x) == Fr(1, 6) and x in (SD, SSD, PZ): return "تكملة الثلثين"
    if x in (UB, UZ): return "أولاد الأم أكثر من واحد" if c.get(UB, 0) + c.get(UZ, 0) > 1 else "واحد من أولاد الأم"
    return "واحدة" if c[x] == 1 else "أكثر من واحدة"


def fstr(f):
    return FRAC.get(f) or (f"{f.numerator}/{f.denominator}" if f else "لا شيء")


def trace(c, r, depth):
    """depth: 1 shares, 2 base, 3 shares held by each class, 4 correction, 5 shares per person."""
    seq = sorted(c, key=ORDER.index)
    first = lambda *k: next((y for y in k if c.get(y)), None)
    L = ["الورثة: " + "، ".join(nm(c, x) for x in seq)]
    male, fem = first(S, SS, SSS), first(D, SD, SSD)
    sibs = sum(c.get(y, 0) for y in (FB, FZ, PB, PZ, UB, UZ))
    L.append(f"الفرع الوارث: {'ذكر' if male else 'أنثى' if fem else 'لا يوجد'}، عدد الإخوة: {sibs}")
    if r.get("jadd"):
        o = r["jadd"]; d = lcm(*[f.denominator for f in o.values()])
        L.append("الجد مع الإخوة: " + f"المقاسمة {int(o['share'] * d)}/{d}، ثلث الباقي {int(o['third'] * d)}/{d}، السدس {int(o['sixth'] * d)}/{d}، الأفضل "
                 + {"share": "المقاسمة", "third": "ثلث الباقي", "sixth": "السدس"}[r["jadd_pick"]])
    done = set()
    combined = [x for x in r["residue"]]
    for x in seq:
        if x in done: continue
        if x in r["blocked"]:
            b = blocker(c, r, x)
            L.append(f"{nm(c, x)}: {'محجوبة' if x in FEM else 'محجوب'} ب{b}" if not b.startswith("است") else f"{nm(c, x)}: محجوبة لـ{b}")
            continue
        key = next((k for k in r["fixed"] if k == x or (isinstance(k, tuple) and x in k)), None)
        if key is not None:
            mem = [y for y in seq if y in key] if isinstance(key, tuple) else [x]
            done |= set(mem)
            f = r["fixed"][key]
            L.append(f"{label(c, mem)}: {fstr(f)}، {why(c, r, x)}")
        else:
            mem = [y for y in seq if y in combined]; done |= set(mem)
            what = "كل التركة" if not r["fixed"] else "الباقي" if r["left"] > 0 else "الباقي ولم يبق شيء"
            two = len(set(weights(mem).values())) > 1
            L.append(f"{label(c, mem)}: {what}{' للذكر مثل حظ الأنثيين' if two else ''}، عصبة")
    if depth == 1: return L

    groups = r["groups"]
    fr = {k: v for k, v in r["fixed"].items()}
    dens = sorted({f.denominator for f in fr.values()} - {1})
    if not fr:
        mem, v, w, h = groups[0]
        if len(mem) == 1: L.append(f"الأصل: عدد الرؤوس {r['base']}")
        else: L.append("الأصل: 1 للعصبة معا")
    elif r["kind"] == "awl":
        L.append(f"الأصل: مقامات {'، '.join(map(str, dens))} = {r['before']}، المجموع {r['base']}، تعول إلى {r['base']}")
    elif r["kind"] == "radd":
        if "radd_parts" in r:
            parts = "، ".join(f"{label(c, k if isinstance(k, tuple) else (k,))} {v}" for k, v in r["radd_parts"].items())
            L.append(f"الرد: لا عاصب، الباقي بعد الزوجية {r['radd_rest']} على سهام {parts} مجموعها {r['radd_total']}، الأصل {r['base']}")
        else:
            L.append(f"الرد: لا عاصب، الأصل {r['base']}")
    else:
        tail = ""
        if len(r["residue"]) == 1 and r["residue"][0] in fr and r["left"] > 0:
            x = r["residue"][0]; t = fr[x] + r["left"]
            tail = f"، مجموع {x} {t.numerator}/{t.denominator}"
            dens = sorted(({f.denominator for k, f in fr.items() if k != x} | {t.denominator}) - {1})
        L.append(f"الأصل: مقامات {'، '.join(map(str, dens))}{tail} = {r['base']}")
    if depth == 2: return L

    parts, used = [], 0
    for mem, v, w, h in groups:
        if mem == r["residue"] and (mem[0] not in fr) and used:
            parts.append(f"{label(c, mem)} {r['base']}-{used}={v}")
        else:
            parts.append(f"{label(c, mem)} {v}")
        used += v
    L.append("السهام: " + "، ".join(parts))
    if depth == 3: return L

    parts = []
    for (mem, v, w, h), need in zip(groups, r["needs"]):
        if not v: continue
        heads = f"{h}" if len(set(w.values())) == 1 else "+".join(f"{c[x]}×{w[x]}" for x in mem) + f"={h}"
        parts.append(f"{label(c, mem)} {v} على {heads} ← {need}")
    L.append("التصحيح: " + "، ".join(parts))
    L.append(f"المضروب: {r['mult']}، {r['base']}×{r['mult']}={r['final']}")
    if depth == 4: return L

    parts = []
    for mem, v, w, h in groups:
        if not v: continue
        for x in mem:
            parts.append(f"{x} {v}×{r['mult']}={v * r['mult']} على {h}{' ×2' if w[x] == 2 else ''} = {r['person'][x]}")
    L.append("لكل فرد: " + "، ".join(parts))
    return L
