"""Read the QIAS 2025 questions, match answer options against the solver, and build prompts."""
import csv, os, re
from faraid import *
from workings import trace, FRAC

FILES = dict(train_calc="Task1_MCQs_Train_batch2.csv", train_fatwa="Task1_MCQs_Train_batch1.csv",
             dev="Task1_MCQs_Dev.csv", test="Task1_MCQ_Test_gold_labels.csv")
LETTERS = "ABCDEF"
SYSTEM = "أنت خبير في علم المواريث (الفرائض). تقرأ المسألة وتختر الإجابة الصحيحة الوحيدة من الخيارات الستة."
ASK_DIRECT = "أجب بحرف الخيار الصحيح فقط."
ASK_STEPS = "حل المسألة خطوة بخطوة، ثم اختم بسطر: الجواب: الحرف"

DIAC = re.compile("[\u064b-\u0652\u0670]")
PROOF = re.compile(r"،?\s*والدليل\s*:?.*$", re.S)


def clean(s):
    return re.sub(r"\s+", " ", (s or "").replace("ـ", "")).strip()


def load(folder, split):
    """Rows with a clean question, six options and the gold letter. A proof text repeated in all options is cut."""
    out = []
    with open(os.path.join(folder, FILES[split]), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            opts = [re.sub(r"^[A-F]\)\s*", "", clean(r[f"option{i}"])) for i in range(1, 7)]
            tails = {(m.group(0) if (m := PROOF.search(o)) else "") for o in opts}
            if len(tails) == 1 and tails != {""}:
                opts = [PROOF.sub("", o).strip() for o in opts]
            out.append(dict(id=r["id_question"], question=clean(r["question"]), options=opts,
                            label=r["label"].strip(), level=r["level"]))
    return out


def case_id(rid):
    return rid.rsplit("_", 1)[0]


# ---------------------------------------------------------------- numbers and shares inside options
ONES = dict(واحد=1, واحدة=1, اثنان=2, اثنين=2, اثنتان=2, اثنتين=2, ثلاث=3, ثلاثة=3, أربع=4, أربعة=4, خمس=5, خمسة=5, ست=6, ستة=6,
            سبع=7, سبعة=7, ثمان=8, ثماني=8, ثمانية=8, تسع=9, تسعة=9, عشر=10, عشرة=10)
TENS = dict(عشرون=20, عشرين=20, ثلاثون=30, ثلاثين=30, أربعون=40, أربعين=40, خمسون=50, خمسين=50, ستون=60, ستين=60,
            سبعون=70, سبعين=70, ثمانون=80, ثمانين=80, تسعون=90, تسعين=90, مائة=100, مئة=100)
WORDS = {v: k for k, v in FRAC.items()}
WORDS["الثلثين"] = Fr(2, 3)


def number(s):
    s = DIAC.sub("", clean(s))
    s = re.sub(r"\s*(?:من ال)?(?:أسهم|سهما|سهم|السهام|سهام|اسهم)\b\.?", "", s).strip(" .")
    if s in ("سهمان", "سهمين", "سهما"): return 2
    if "لا شيء" in s: return 0
    if re.fullmatch(r"\d+", s): return int(s)
    tot = 0
    for w in re.split(r"\s+و?(?!احد)|\s+", s):
        if not w: continue
        if w in ONES: tot += ONES[w]
        elif w in TENS: tot += TENS[w]
        elif w in ("اثنا", "اثني", "اثنتا"): tot += 2
        elif w in ("أحد", "إحدى"): tot += 1
        else: return None
    return tot or None


def names(s):
    return tuple(re.sub(r"\s*\(\d+\)", "", p).replace("لكل ", "").strip() for p in s.split(" و "))


def items(o):
    out = {}
    for p in o.split("،"):
        if ":" not in p: return None
        k, v = p.rsplit(":", 1); out[names(k.strip())] = v.strip()
    return out


def share_of(r, x):
    for k, f in r["fixed"].items():
        if x == k or (isinstance(k, tuple) and x in k):
            return Fr(1, 3) if r.get("jadd_pick") == "third" and k in (FF, FFF) else f or "none"
    if x in r["residue"]: return "rest" if r["left"] > 0 else "none"
    return "blocked"


def says(r, x, s):
    """Does the option text s give heir x the share the solver found?"""
    f, s = share_of(r, x), s.strip(" .")
    if s in WORDS: return f == WORDS[s]
    if f == "blocked": return s == "محجوب"
    if f == "none": return "لا شيء" in s or "باقى" in s
    if f == "rest": return "الجد" in s or ("باقى" in s if r["fixed"] else "كل الترك" in s)
    return False


def held(r, xs):
    for k, v in r["held"].items():
        if set(k) == set(xs): return v
    return 0 if all(x in r["blocked"] for x in xs) else None


# ---------------------------------------------------------------- calculator questions (fixed wording)
def read_calc(q):
    """Return (heirs, kind, asked heirs, trace depth) or None."""
    m = re.match(r"مات(?:ت)? وترك(?:ت)?\s*:\s*(.*?)(?:،)? كم (.*)$", q)
    if not m: return None
    c, a = parse_heirs(m.group(1)), m.group(2).replace("؟", "").strip()
    if c is None: return None
    if "وما الدليل" in a:
        return c, "one_share", names(re.search(r"ل ?(.*?) من التركة", a[a.index("الأصلي") + 6:]).group(1).strip()), 1
    if "لكل صنف من الورثة من التركة" in a: return c, "all_shares", None, 1
    if "النهائي الذي تقسم" in a: return c, "final", None, 4
    if "الذي تقسم عليه التركة قبل" in a: return c, "base", None, 2
    if "كل صنف من الورثة قبل" in a: return c, "all_held", None, 3
    if "كل فرد وارث بعد" in a: return c, "all_person", None, 5
    if "بعد التصحيح التي" in a: return c, "one_person", names(re.search(r"حصل عليها (.*)$", a).group(1)), 5
    if "قبل تصحيح" in a: return c, "one_held", names(re.search(r"حصل عليها (.*?) قبل", a).group(1)), 3
    return None


def fits(r, kind, xs, o):
    if kind == "final": return number(o) == r["final"]
    if kind == "base": return number(o) == r["base"]
    if kind == "one_held": return number(o) is not None and number(o) == held(r, xs)
    if kind == "one_person": return all(number(o) == r["person"].get(x, 0) for x in xs)
    if kind == "one_share":
        m = re.search(r"هو (.*)$", o)
        return bool(m) and all(says(r, x, m.group(1)) for x in xs)
    it = items(o)
    if it is None: return False
    if kind == "all_shares": return all(x in r["heirs"] and says(r, x, v) for k, v in it.items() for x in k)
    got = {x for k in it for x in k}
    if not {x for x, v in r["person"].items() if v} <= got <= set(r["person"]): return False
    if kind == "all_held": return all(number(v) == held(r, k) for k, v in it.items())
    return all(number(v) == r["person"][x] for k, v in it.items() for x in k)


# ---------------------------------------------------------------- fatwa questions (free wording, read only when unambiguous)
_SIB = [(r"(?:الشقيق|شقيق|أشقاء|شقيقا|شقيقين|شقيقان|شقيقة|شقيقات|شقيقتين|شقيقتان)", "شقيق"),
        (r"(?:لأب|من الأب|من أب|للأب|لاب)", "لأب"), (r"(?:لأم|من الأم|من أم|للأم)", "لأم")]


def heir_name(t):
    """'ثلاث أخوات من الأب' -> ('أخت لأب', 3). None when the wording is not certain."""
    t = DIAC.sub("", clean(t)).strip(" .:؛")
    n = None
    m = re.search(r"\(?\s*(?:العدد|عدد)?\s*\(?(\d+)\)?\s*\)?$", t)
    if m: n, t = int(m.group(1)), t[:m.start()].strip(" (")
    m = re.match(r"(\d+)\s+(.*)$", t)
    if m and n is None: n, t = int(m.group(1)), m.group(2)
    m = re.match(r"(\S+)\s+(.*)$", t)
    if m and m.group(1) in ONES and n is None: n, t = ONES[m.group(1)], m.group(2)
    t = re.sub(r"\s+", " ", t.replace("(", " ").replace(")", " ")).strip()
    t = re.sub(r"\b(?:واحدة|واحد|فقط|ذكور|ذكرا|إناث)\b", "", t).strip() if n is None or n > 0 else t
    t = re.sub(r"\s+", " ", t).strip()
    dual = plural = False
    exact = {"زوج": H, "زوجا": H, "زوجها": H, "زوجة": W, "زوجته": W, "أم": M, "أما": M, "أمه": M, "أمها": M, "والدة": M, "والدته": M, "والدتها": M,
             "أب": F, "أبا": F, "والد": F, "أباه": F, "والده": F, "الأب": F, "الأم": M, "الزوجة": W, "الزوج": H,
             "ابن": S, "ابنا": S, "ولد": S, "ولدا": S, "بنت": D, "بنتا": D, "ابنة": D, "ابن ابن": SS, "بنت ابن": SD, "بنت ابن ابن": SSD,
             "ابن ابن ابن": SSS, "ابن ابن الابن": SSS, "ابن الابن": SS, "بنت الابن": SD,
             "جد أب الأب": FF, "جد لأب": FF, "أب الأب": FF, "جدة أم الأم": MM, "جدة لأم": MM, "جدة من الأم": MM, "أم الأم": MM,
             "جدة أم الأب": MF, "جدة لأب": MF, "جدة من الأب": MF, "أم الأب": MF, "شقيق": FB, "شقيقة": FZ, "شقيقا": FB}
    if t in exact: return exact[t], n or 1
    dualp = {"زوجتين": W, "زوجتان": W, "ابنين": S, "ابنان": S, "ولدين": S, "ولدان": S, "بنتين": D, "بنتان": D, "ابنتين": D, "ابنتان": D,
             "شقيقين": FB, "شقيقان": FB, "شقيقتين": FZ, "شقيقتان": FZ, "ابني ابن": SS, "ابنا ابن": SS, "بنتي ابن": SD, "بنتا ابن": SD}
    if t in dualp and n in (None, 2): return dualp[t], 2
    plur = {"زوجات": W, "أبناء": S, "بنات": D, "أبناء ابن": SS, "بنات ابن": SD, "شقيقات": FZ, "أشقاء": FB}
    if t in plur: return (plur[t], n) if n else None
    side = [s for p, s in _SIB if re.search(r"(?:^| )" + p + r"(?: |$)", t)]
    if len(side) != 1: return None
    head = t
    for p, _ in _SIB: head = re.sub(r"(?:^| )" + p + r"(?=$| )", " ", head)
    head = re.sub(r"\s+", " ", head).strip()
    single = {"أخ": "أخ", "أخا": "أخ", "أخت": "أخت", "أختا": "أخت", "ابن أخ": "ابن أخ", "ابن ابن أخ": "ابن ابن أخ", "عم": "عم", "عما": "عم",
              "ابن عم": "ابن عم", "ابن ابن عم": "ابن ابن عم"}
    two = {"أخوين": "أخ", "أخوان": "أخ", "أختين": "أخت", "أختان": "أخت", "ابني أخ": "ابن أخ", "ابنا أخ": "ابن أخ", "عمان": "عم", "عمين": "عم",
           "ابني عم": "ابن عم", "ابنا عم": "ابن عم"}
    many = {"إخوة": "أخ", "أخوة": "أخ", "اخوة": "أخ", "أخوات": "أخت", "أبناء أخ": "ابن أخ", "أبناء عم": "ابن عم", "أعمام": "عم",
            "أبناء ابن أخ": "ابن ابن أخ", "أبناء ابن عم": "ابن ابن عم"}
    if head in single: k, n = single[head], n or 1
    elif head in two and n in (None, 2): k, n = two[head], 2
    elif head in many and n: k = many[head]
    else: return None
    s = side[0]
    name = f"{k} شقيقة" if (k == "أخت" and s == "شقيق") else f"{k} {s}"
    return (name, n) if name in KNOWN else None


def read_heirs(text):
    c = {}
    text = DIAC.sub("", clean(text)).strip(" .:")
    text = re.sub(r"\b(?:رحمه الله|رحمها الله)\b", "", text)
    for t in re.split(r"\s*[،,؛]\s*(?:و\s?)?|\s+و\s?(?!احد|لد|الد)", " " + text):
        t = t.strip(" .")
        if not t: continue
        r = heir_name(t)
        if r is None or r[0] in c or r[1] < 1: return None
        c[r[0]] = r[1]
    return c or None


DEF = {"الزوجة": W, "الزوجات": W, "الزوج": H, "الأم": M, "الأب": F, "الابن": S, "الأبناء": S, "البنت": D, "البنات": D, "البنتين": D, "الابنين": S,
       "الأخت الشقيقة": FZ, "الأخوات الشقيقات": FZ, "الأخ الشقيق": FB, "الإخوة الأشقاء": FB, "الأخت من الأب": PZ, "الأخ من الأب": PB,
       "الأخت لأب": PZ, "الأخ لأب": PB, "الأخ من الأم": UB, "الأخت من الأم": UZ, "الأخ لأم": UB, "الأخت لأم": UZ, "بنت الابن": SD, "ابن الابن": SS,
       "الجد": FF, "الشقيقات": FZ, "ابن الأخ الشقيق": FAR[0], "العم الشقيق": "عم شقيق"}
EACH = {"زوجة": W, "بنت": D, "ابن": S, "أخت شقيقة": FZ, "أخ شقيق": FB, "أخت لأب": PZ, "أخ لأب": PB, "أخت من الأب": PZ, "أخ من الأب": PB, "أخت": FZ,
        "أخ": FB, "شقيقة": FZ, "شقيق": FB}


def read_fatwa(q):
    m = re.match(r"توفي(?:ت)? (?:عن|وترك|وتركت)\s*:?\s*(.*?)(?:[.؟?]|\s(?=كم |ما |على كم ))\s*(.*)$", DIAC.sub("", q))
    if not m: return None
    c, a = read_heirs(m.group(1)), re.sub(r"\s+", " ", m.group(2)).strip(" .؟?")
    if c is None or not a: return None
    a = re.sub(r" (?:من التركة|من مجموع الأسهم|في التركة|بعد التصحيح|في هذه الحالة|من مجموع أسهم التركة|من السهام)$", "", a)
    a = re.sub(r" (?:من التركة|من مجموع الأسهم)$", "", a)
    if re.fullmatch(r"(?:على كم سهما تقسم التركة|كم عدد (?:الأسهم|السهام) التي (?:تقسم|قسمت) عليها التركة|كم سهما تقسم التركة|كم عدد أسهم التركة(?: التي تقسم عليها)?)", a):
        return c, "final", None, 4
    m = re.fullmatch(r"ما (?:هو )?نصيب (.*?)(?: فرضا| بالفرض| بالكسر)?", a)
    if m and m.group(1) in DEF: return c, "word_share", (DEF[m.group(1)],), 1
    a = re.sub(r" (?:جماعة|مجتمعات|مجتمعين|معا)$", "", a)
    m = re.fullmatch(r"(?:كم عدد أسهم|كم عدد سهام|كم سهما ل|كم عدد الأسهم التي (?:ت|ي)حصل عليها) ?كل (.*?)(?: واحدة| واحد)?", a)
    if m and m.group(1) in EACH: return c, "one_person", (EACH[m.group(1)],), 5
    m = re.fullmatch(r"كم عدد (?:أسهم|الأسهم التي (?:ت|ي)حصل عليها) (.*?)", a)
    if m and m.group(1) in DEF: return c, "class_total", (DEF[m.group(1)],), 5
    return None


def fits_fatwa(r, kind, xs, o):
    x = xs[0] if xs else None
    if x is not None and x not in r["heirs"]: return False
    if kind == "class_total": return number(o) == r["person"].get(x, 0) * r["heirs"][x]
    if kind != "word_share": return fits(r, kind, xs, o)
    f, s = share_of(r, x), DIAC.sub("", o).strip(" .")
    if x in (F, FF) and f == Fr(1, 6) and r["left"] > 0: return "السدس" in s and "باقي" in s.replace("الباقى", "الباقي")
    if s in WORDS: return f == WORDS[s]
    if f == "blocked": return bool(re.search("محجوب|لا شيء|لا يرث|لا ترث", s))
    if f == "rest": return "باقي" in s
    return False


def reason(row):
    """A verified reasoning text for this row, or None. Verified: the solver backs the gold option and no other."""
    got = read_calc(row["question"]); test = fits
    if got is None: got, test = read_fatwa(row["question"]), fits_fatwa
    if got is None: return None, "not read"
    c, kind, xs, depth = got
    if c.get(H) and c.get(W) or c.get(F, 1) > 1 or c.get(M, 1) > 1 or c.get(H, 1) > 1 or c.get(W, 1) > 4: return None, "not read"
    try:
        r = solve(c)
        hit = [l for l, o in zip(LETTERS, row["options"]) if test(r, kind, xs, o)]
    except Exception as e:
        return None, f"error {type(e).__name__}"
    if hit != [row["label"]]: return None, "disagrees" if row["label"] not in hit else "ambiguous"
    return "\n".join(trace(c, r, depth)), kind


# ---------------------------------------------------------------- prompts
def user_text(row, steps):
    opts = "\n".join(f"{l}) {o}" for l, o in zip(LETTERS, row["options"]))
    return f"{row['question']}\n\n{opts}\n\n{ASK_STEPS if steps else ASK_DIRECT}"


def read_answer(text):
    """The final letter. Untuned models word the last line in many ways, so any clear final letter counts."""
    m = re.findall(r"الجواب[^A-F\n]{0,40}\b([A-F])\b", text) or re.findall(r"boxed\{\s*(?:\\text\{)?\s*([A-F])\b", text)
    m = m or re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", text[-200:])
    return m[-1] if m else None
