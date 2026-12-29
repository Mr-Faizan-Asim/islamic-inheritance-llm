"""Rule program for Islamic inheritance cases (fara'id), following the majority view used by the QIAS 2025 data.

solve({"زوجة": 1, "بنت": 2, ...}) returns each heir's fixed share, the base of the problem before and after
correction (tas-hih), and the number of shares per class and per person.
"""
import re
from fractions import Fraction as Fr
from math import gcd

H, W = "زوج", "زوجة"
S, SS, SSS = "ابن", "ابن ابن", "ابن ابن ابن"
D, SD, SSD = "بنت", "بنت ابن", "بنت ابن ابن"
F, FF, FFF = "أب", "أب الأب", "أب أب الأب"
M, MM, MF, MMM, MMF, MFF = "أم", "أم الأم", "أم الأب", "أم أم الأم", "أم أم الأب", "أم أب الأب"
FB, FZ, PB, PZ, UB, UZ = "أخ شقيق", "أخت شقيقة", "أخ لأب", "أخت لأب", "أخ لأم", "أخت لأم"
FAR = ["ابن أخ شقيق", "ابن أخ لأب", "ابن ابن أخ شقيق", "ابن ابن أخ لأب",
       "عم شقيق", "عم لأب", "ابن عم شقيق", "ابن عم لأب", "ابن ابن عم شقيق", "ابن ابن عم لأب",
       "عم الأب", "عم الأب لأب", "ابن عم الأب", "ابن عم الأب لأب"]          # nearest first
KNOWN = {H, W, S, SS, SSS, D, SD, SSD, F, FF, FFF, M, MM, MF, MMM, MMF, MFF, FB, FZ, PB, PZ, UB, UZ, *FAR}
MALE = {S, SS, SSS, FB, PB, FF, FFF}
GRANNIES = [MM, MF, MMM, MMF, MFF]


def norm(s):
    s = re.sub(r"ـ", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_heirs(text):
    """'زوجـة (3) و ابن أخ لأب' -> {'زوجة': 3, 'ابن أخ لأب': 1}; None when a name is not known."""
    out = {}
    for part in norm(text).split(" و "):
        m = re.fullmatch(r"(.+?)\s*(?:\((\d+)\))?", part.strip())
        name = m.group(1).strip()
        if name not in KNOWN or name in out:
            return None
        out[name] = int(m.group(2) or 1)
    return out


def lcm(*xs):
    r = 1
    for x in xs:
        r = r * x // gcd(r, x)
    return r


class Unsupported(Exception):
    pass


def shares(c):
    """Return (fixed, residue, why): fixed {heir or group: fraction}, residue list of heirs sharing what is left."""
    n = lambda *k: sum(c.get(x, 0) for x in k)
    has = lambda *k: n(*k) > 0
    fixed, why, res = {}, {}, []
    male_desc, fem_desc = has(S, SS, SSS), has(D, SD, SSD)
    desc = male_desc or fem_desc
    sibs = n(FB, FZ, PB, PZ, UB, UZ)
    gf = None if has(F) else FF if has(FF) else FFF if has(FFF) else None

    if has(H): fixed[H] = Fr(1, 4) if desc else Fr(1, 2)
    if has(W): fixed[W] = Fr(1, 8) if desc else Fr(1, 4)

    # daughters and sons' daughters, level by level
    females_two_thirds = 0
    levels = [(S, D), (SS, SD), (SSS, SSD)]
    top_male = next((i for i, (m, _) in enumerate(levels) if has(m)), None)
    for i, (m, f) in enumerate(levels):
        if top_male is not None and i > top_male:
            break
        if top_male == i:
            res = [x for x in (m, f) if has(x)]
            break
        if has(f):
            if females_two_thirds == 0:
                fixed[f] = Fr(1, 2) if c[f] == 1 else Fr(2, 3); females_two_thirds = 1 if c[f] == 1 else 2
            elif females_two_thirds == 1:
                fixed[f] = Fr(1, 6); females_two_thirds = 2
            elif top_male is not None:
                res.append(f)                       # carried into the residue by a lower son's son
    if top_male is not None:
        extra = [f for i, (_, f) in enumerate(levels) if i < top_male and has(f) and f not in fixed]
        res = extra + [x for x in levels[top_male] if has(x)]

    # mother and grandmothers
    if has(M):
        if desc or sibs >= 2: fixed[M] = Fr(1, 6)
        elif has(F) and has(H, W): fixed[M] = (1 - fixed[H if has(H) else W]) / 3
        else: fixed[M] = Fr(1, 3)
    else:
        g = [x for x in GRANNIES if has(x)]
        if has(F): g = [x for x in g if x in (MM, MMM)]
        if has(FF): g = [x for x in g if x != MFF]
        if MM in g: g = [x for x in g if x in (MM, MF)]
        elif MF in g: g = [x for x in g if x in (MF, MMM)]
        if g: fixed[tuple(g)] = Fr(1, 6)

    # uterine siblings
    if has(UB, UZ) and not (desc or has(F) or gf):
        g = tuple(x for x in (UB, UZ) if has(x))
        fixed[g if len(g) > 1 else g[0]] = Fr(1, 6) if n(UB, UZ) == 1 else Fr(1, 3)

    anc = F if has(F) else gf
    ag = has(FB, FZ, PB, PZ)
    if male_desc:
        if anc: fixed[anc] = Fr(1, 6)
        return fixed, res, {}
    if has(F):
        if fem_desc: fixed[F] = Fr(1, 6)
        return fixed, [F], {}
    if gf and not ag:
        if fem_desc: fixed[gf] = Fr(1, 6)
        return fixed, [gf], {}
    if gf:
        return fixed, ("GF", gf), {}

    # full and paternal siblings, no grandfather
    if has(FB):
        return fixed, [x for x in (FB, FZ) if has(x)], {}
    if has(FZ) and fem_desc:
        return fixed, [FZ], {}
    if has(FZ):
        fixed[FZ] = Fr(1, 2) if c[FZ] == 1 else Fr(2, 3)
    if has(PB):
        return fixed, [x for x in (PB, PZ) if has(x)], {}
    if has(PZ):
        if fem_desc: return fixed, [PZ], {}
        if not has(FZ): fixed[PZ] = Fr(1, 2) if c[PZ] == 1 else Fr(2, 3)
        elif c[FZ] == 1: fixed[PZ] = Fr(1, 6)
    for x in FAR:
        if has(x): return fixed, [x], {}
    return fixed, [], {}


def weight(x):
    return 2 if x in MALE else 1


def weights(xs):
    """Two shares per man and one per woman when both are present, otherwise equal shares."""
    mixed = len({x in MALE | {F} for x in xs}) > 1
    return {x: (weight(x) if mixed else 1) for x in xs}


def solve(c):
    """Work a case out in full. Every step is kept, so it can be written down as a reasoning trace."""
    fixed, res, _ = shares(c)
    out = dict(heirs=dict(c))
    if isinstance(res, tuple):                       # grandfather together with full or paternal siblings
        fixed, res = grandfather(c, dict(fixed), res[1], out)
    left = 1 - sum(fixed.values(), Fr(0))
    out["fixed"], out["residue"], out["left"] = dict(fixed), list(res), left

    # a father or grandfather who takes a sixth plus what is left holds one combined share
    calc, ending = dict(fixed), list(res)
    if len(res) == 1 and res[0] in (F, FF, FFF) and res[0] in fixed:
        if left > 0: calc[res[0]] = fixed[res[0]] + left
        ending = []
    base = lcm(*[f.denominator for f in calc.values()]) if calc else 1
    held = {k: int(f * base) for k, f in calc.items()}
    out["kind"] = "adil"
    if left < 0:                                     # awl: the shares add up to more than the base
        out["kind"], out["before"] = "awl", base
        base = sum(held.values())
    elif left > 0 and not res:                       # radd: what is left goes back to the heirs, except a spouse
        out["kind"], out["before"] = "radd", base
        sp = next((x for x in (H, W) if x in calc), None)
        rest = {k: v for k, v in held.items() if k != sp}
        if not rest: raise Unsupported("a spouse alone")
        t = sum(rest.values())
        if sp:
            out["radd_parts"], out["radd_total"], out["radd_rest"] = rest, t, 1 - calc[sp]
            fr = {k: (1 - calc[sp]) * Fr(v, t) for k, v in rest.items()}; fr[sp] = calc[sp]
            base = lcm(*[f.denominator for f in fr.values()])
            held = {k: int(fr[k] * base) for k in held}
        elif len(rest) == 1:
            base, held = 1, {k: 1 for k in rest}
        else:
            base = t
    groups = []                                      # (members, shares held together, weights, heads)
    for k, v in held.items():
        mem = list(k) if isinstance(k, tuple) else [k]
        groups.append((mem, v, {x: 1 for x in mem}, sum(c[x] for x in mem)))
    if ending:
        w = weights(ending)
        heads = sum(w[x] * c[x] for x in ending)
        if not calc and len(ending) == 1:
            base = heads
        groups.append((ending, base - sum(held.values()) if left > 0 else 0, w, heads))
    if out["kind"] == "radd" and len(groups) == 1:
        base = groups[0][3]; groups[0] = (groups[0][0], base, *groups[0][2:])
    needs = [h // gcd(h, v) if v else 1 for _, v, _, h in groups]
    mult = lcm(*needs) if needs else 1
    person = {x: int(Fr(v * mult * w[x], h)) for mem, v, w, h in groups for x in mem}
    out.update(base=base, mult=mult, needs=needs, final=base * mult, person=person, groups=groups,
               held={tuple(mem): v for mem, v, _, _ in groups}, blocked=[x for x in c if x not in person])
    return out


def grandfather(c, fixed, gf, out):
    """Grandfather with full or paternal siblings: the best of sharing, a third of what is left, or a sixth."""
    n = lambda *k: sum(c.get(x, 0) for x in k)
    left = 1 - sum(fixed.values(), Fr(0))
    counted = [x for x in (FB, FZ, PB, PZ) if n(x)]
    w = weights([gf] + counted)
    heads = w[gf] + sum(w[x] * c[x] for x in counted)
    out["jadd"] = opts = dict(share=left * Fr(w[gf], heads), third=left / 3, sixth=Fr(1, 6))
    best = max(opts.values())
    pick = "sixth" if best == opts["sixth"] else "third" if best == opts["third"] else "share"
    out["jadd_pick"] = pick
    if n(FB):
        sib = [x for x in (FB, FZ) if n(x)]
    elif n(FZ) and n(PB, PZ):
        sib = [x for x in (PB, PZ) if n(x)]
    else:
        sib = counted
    if pick == "share" and len(sib) == len(counted):
        return fixed, [gf] + sib
    fixed[gf] = best
    if n(FZ) and FZ not in sib:                      # full sisters first complete their own share
        fixed[FZ] = min(left - best, Fr(1, 2) if c[FZ] == 1 else Fr(2, 3))
    return fixed, sib
